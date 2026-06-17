"""Standalone inference script for testing the sentiment model."""

import pickle
import sys
from datetime import datetime

sys.path.insert(0, "src")

from data_pipeline import clean_text, load_vectorizer

LABEL_MAP = {0: "negative", 1: "neutral", 2: "positive"}

SAMPLE_HEADLINES = [
    "Apple reports record quarterly earnings beating all analyst expectations",
    "Bank collapse triggers market panic as stocks plummet across sectors",
    "Federal Reserve holds interest rates steady amid economic uncertainty",
    "Tesla shares surge 15 percent after surprise profit announcement",
    "Inflation data shows prices rising faster than expected this month",
]


def load_model_and_vectorizer():
    """Load vectorizer from pickle and best model from MLflow registry."""
    vectorizer = load_vectorizer("data/vectorizer.pkl")

    try:
        import mlflow.sklearn
        mlflow.set_tracking_uri("mlruns")
        model = mlflow.sklearn.load_model("models:/sentiment-logistic-regression/latest")
        print("[load] Model loaded from MLflow registry.")
    except Exception as e:
        print(f"[load] MLflow unavailable ({e}), falling back to data/best_model.pkl ...")
        with open("data/best_model.pkl", "rb") as f:
            model = pickle.load(f)
        print("[load] Fallback model loaded from pickle.")

    return model, vectorizer


def predict_single(headline, model, vectorizer):
    """Return prediction dict for a single headline."""
    cleaned = clean_text(headline)
    X = vectorizer.transform([cleaned])
    pred_int = model.predict(X)[0]
    proba = model.predict_proba(X)[0]
    confidence = round(float(max(proba)), 4)
    return {
        "headline": headline,
        "clean_headline": cleaned,
        "sentiment": LABEL_MAP[int(pred_int)],
        "confidence": confidence,
        "timestamp": datetime.utcnow().isoformat(),
    }


def predict_batch(headlines, model, vectorizer):
    """Return list of prediction dicts for a list of headlines."""
    return [predict_single(h, model, vectorizer) for h in headlines]


def main():
    """Load model and print predictions for 5 sample financial headlines."""
    print("=" * 70)
    print("News Sentiment — Standalone Inference")
    print("=" * 70)

    model, vectorizer = load_model_and_vectorizer()
    results = predict_batch(SAMPLE_HEADLINES, model, vectorizer)

    print(f"\n{'#':<4} {'Sentiment':<10} {'Conf':<6}  Headline")
    print("-" * 70)
    for i, r in enumerate(results, 1):
        headline_short = r["headline"][:50] + ("..." if len(r["headline"]) > 50 else "")
        print(f"{i:<4} {r['sentiment']:<10} {r['confidence']:<6}  {headline_short}")

    print("\nDone.")


if __name__ == "__main__":
    main()
