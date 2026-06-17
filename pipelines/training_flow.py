"""Prefect flow wrapping the full training pipeline."""

import sys
from datetime import datetime

sys.path.insert(0, "src")
import os
os.environ.setdefault("MLFLOW_TRACKING_URI", "mlruns")

from prefect import flow, task

from data_pipeline import (
    build_features,
    load_data,
    preprocess,
    save_reference_snapshot,
    save_vectorizer,
    split_data,
)
from train import promote_best_model, train_all_models


@task
def load_and_preprocess():
    """Load CSV and preprocess headlines; return cleaned DataFrame."""
    print("[task] load_and_preprocess starting ...")
    df = load_data("data/all-data.csv")
    df = preprocess(df)
    return df


@task
def prepare_features(df):
    """Split data, build TF-IDF features, save vectorizer and reference snapshot."""
    print("[task] prepare_features starting ...")
    train_df, test_df = split_data(df)
    X_train, y_train, vectorizer = build_features(train_df, fit=True)
    X_test, y_test, _ = build_features(test_df, vectorizer=vectorizer, fit=False)
    save_vectorizer(vectorizer)
    save_reference_snapshot(train_df)
    return train_df, test_df, X_train, y_train, X_test, y_test, vectorizer


@task
def run_training(train_df, X_train, y_train, X_test, y_test, vectorizer):
    """Train all 3 models, log to MLflow, and promote the best one."""
    print("[task] run_training starting ...")
    results = train_all_models(X_train, y_train, X_test, y_test, train_df, vectorizer)
    best_name, best_f1 = promote_best_model(results)
    return best_name, best_f1


@task
def log_completion(best_model_name, f1):
    """Print completion summary with timestamp."""
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"\n[task] log_completion at {ts}")
    print(f"[task] Training complete. Best model: {best_model_name}, F1={f1}")


@flow(name="news-sentiment-training-flow")
def training_pipeline():
    """Orchestrate the full training pipeline from load to model promotion."""
    df = load_and_preprocess()
    train_df, test_df, X_train, y_train, X_test, y_test, vectorizer = prepare_features(df)
    best_model_name, f1 = run_training(train_df, X_train, y_train, X_test, y_test, vectorizer)
    log_completion(best_model_name, f1)
    return best_model_name, f1


if __name__ == "__main__":
    result = training_pipeline()
    print(f"\n[flow] Returned: {result}")
