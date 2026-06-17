"""Data pipeline for News Sentiment Drift Monitor."""

import pickle
import re
import string

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split


def load_data(path):
    """Load CSV with latin-1 encoding and print class distribution."""
    df = pd.read_csv(path, header=None, names=["sentiment", "headline"], encoding="latin-1")
    print(f"[load_data] Loaded {len(df)} rows.")
    print("[load_data] Class distribution:")
    print(df["sentiment"].value_counts())
    return df


def clean_text(text):
    """Lowercase, remove URLs and punctuation, strip whitespace."""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = text.strip()
    return text


def preprocess(df):
    """Apply clean_text, drop nulls and short rows, return df with clean_headline column."""
    df = df.copy()
    df["clean_headline"] = df["headline"].apply(clean_text)
    df = df.dropna(subset=["clean_headline", "sentiment"])
    df = df[df["clean_headline"].str.len() >= 5]
    df = df.reset_index(drop=True)
    print(f"[preprocess] After cleaning: {len(df)} rows.")
    return df


def build_features(df, vectorizer=None, fit=True):
    """Build TF-IDF features and encode labels; fit or transform based on fit flag."""
    label_map = {"positive": 2, "neutral": 1, "negative": 0}
    y = df["sentiment"].map(label_map).values

    if fit:
        vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=2)
        X = vectorizer.fit_transform(df["clean_headline"])
        print(f"[build_features] Fitted vectorizer. X shape: {X.shape}")
    else:
        X = vectorizer.transform(df["clean_headline"])
        print(f"[build_features] Transformed with existing vectorizer. X shape: {X.shape}")

    return X, y, vectorizer


def split_data(df):
    """80/20 stratified train/test split by sentiment, random_state=42."""
    train_df, test_df = train_test_split(
        df, test_size=0.2, stratify=df["sentiment"], random_state=42
    )
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)
    print(f"[split_data] Train: {len(train_df)} rows, Test: {len(test_df)} rows.")
    return train_df, test_df


def save_reference_snapshot(df, path="data/reference.parquet"):
    """Sample 500 rows and save clean_headline + sentiment as parquet."""
    sample = df[["clean_headline", "sentiment"]].sample(
        n=min(500, len(df)), random_state=42
    ).reset_index(drop=True)
    sample.to_parquet(path, index=False)
    print(f"[save_reference_snapshot] Saved {len(sample)} rows to {path}.")


def save_vectorizer(vectorizer, path="data/vectorizer.pkl"):
    """Pickle dump the vectorizer to the given path."""
    with open(path, "wb") as f:
        pickle.dump(vectorizer, f)
    print(f"[save_vectorizer] Vectorizer saved to {path}.")


def load_vectorizer(path="data/vectorizer.pkl"):
    """Pickle load the vectorizer from the given path."""
    with open(path, "rb") as f:
        vectorizer = pickle.load(f)
    print(f"[load_vectorizer] Vectorizer loaded from {path}.")
    return vectorizer


if __name__ == "__main__":
    df = load_data("data/all-data.csv")
    df = preprocess(df)
    train_df, test_df = split_data(df)
    X_train, y_train, vectorizer = build_features(train_df, fit=True)
    X_test, y_test, _ = build_features(test_df, vectorizer=vectorizer, fit=False)
    save_vectorizer(vectorizer)
    save_reference_snapshot(train_df)
    print(f"\n[main] X_train: {X_train.shape}, y_train: {y_train.shape}")
    print(f"[main] X_test:  {X_test.shape},  y_test:  {y_test.shape}")
