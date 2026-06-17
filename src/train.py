"""Train and compare 3 models with MLflow tracking, register best model."""

import pickle

import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.naive_bayes import MultinomialNB

from data_pipeline import (
    build_features,
    load_data,
    load_vectorizer,
    preprocess,
    save_reference_snapshot,
    save_vectorizer,
    split_data,
)

TRACKING_URI = "mlruns"
EXPERIMENT_NAME = "news-sentiment-drift-monitor"

MODELS = {
    "logistic-regression": LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced"),
    "multinomial-nb": MultinomialNB(alpha=0.1),
    "random-forest": RandomForestClassifier(
        n_estimators=100, class_weight="balanced", random_state=42
    ),
}


def train_all_models(X_train, y_train, X_test, y_test, train_df, vectorizer):
    """Train all 3 models, log to MLflow, return best model name and F1."""
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    results = {}

    for model_name, model in MODELS.items():
        print(f"\n[train] Training {model_name} ...")
        with mlflow.start_run(run_name=model_name):
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

            f1 = round(f1_score(y_test, y_pred, average="weighted"), 4)
            acc = round(accuracy_score(y_test, y_pred), 4)

            mlflow.log_param("model_type", model_name)
            mlflow.log_param("tfidf_features", 5000)
            mlflow.log_param("train_size", X_train.shape[0])
            mlflow.log_metric("f1_weighted", f1)
            mlflow.log_metric("accuracy", acc)

            report = classification_report(
                y_test, y_pred, target_names=["negative", "neutral", "positive"]
            )
            report_path = f"data/{model_name}_classification_report.txt"
            with open(report_path, "w") as fp:
                fp.write(report)
            mlflow.log_artifact(report_path)
            mlflow.log_artifact("data/vectorizer.pkl")

            mlflow.sklearn.log_model(
                model,
                artifact_path="model",
                registered_model_name=f"sentiment-{model_name}",
            )

            print(f"[train] {model_name} — F1: {f1}, Accuracy: {acc}")
            results[model_name] = {"f1": f1, "accuracy": acc}

    return results


def promote_best_model(results):
    """Tag the best model's registered version with stage=production."""
    best_name = max(results, key=lambda k: results[k]["f1"])
    best_f1 = results[best_name]["f1"]

    client = MlflowClient(tracking_uri=TRACKING_URI)
    registered_name = f"sentiment-{best_name}"

    versions = client.search_model_versions(f"name='{registered_name}'")
    if versions:
        latest = sorted(versions, key=lambda v: int(v.version), reverse=True)[0]
        client.set_model_version_tag(registered_name, latest.version, "stage", "production")
        print(f"\n[promote] Best model: {best_name} (F1={best_f1}) → tagged stage=production")
    else:
        print(f"[promote] No versions found for {registered_name}")

    return best_name, best_f1


if __name__ == "__main__":
    print("[main] Loading and preprocessing data ...")
    df = load_data("data/all-data.csv")
    df = preprocess(df)
    train_df, test_df = split_data(df)

    X_train, y_train, vectorizer = build_features(train_df, fit=True)
    X_test, y_test, _ = build_features(test_df, vectorizer=vectorizer, fit=False)
    save_vectorizer(vectorizer)
    save_reference_snapshot(train_df)

    results = train_all_models(X_train, y_train, X_test, y_test, train_df, vectorizer)
    best_name, best_f1 = promote_best_model(results)
    print(f"\n[main] Done. Winner: {best_name} with F1={best_f1}")

    best_model = MODELS[best_name]
    with open("data/best_model.pkl", "wb") as f:
        pickle.dump(best_model, f)
    print("[main] Best model saved to data/best_model.pkl (Docker fallback).")
