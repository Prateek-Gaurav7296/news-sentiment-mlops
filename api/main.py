"""FastAPI application serving sentiment predictions with Prometheus metrics."""

import pickle
import sys
import time
import warnings
from datetime import datetime

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from starlette.responses import Response

sys.path.insert(0, "src")

from api.metrics import (
    active_requests,
    model_confidence,
    prediction_counter,
    request_latency,
)
from api.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    HealthResponse,
    PredictRequest,
    PredictResponse,
)
from data_pipeline import clean_text, load_vectorizer
from logger import get_prediction_count, init_db, log_prediction

LABEL_MAP = {0: "negative", 1: "neutral", 2: "positive"}
MODEL_VERSION = "logistic-regression-v1"

app = FastAPI(title="News Sentiment API", version="2.0.0")

# Initialize state defaults so attributes exist before startup completes
app.state.model = None
app.state.vectorizer = None
app.state.model_version = "none"

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _load_from_mlflow():
    """Attempt to load the best model from the MLflow model registry."""
    import mlflow.sklearn

    mlflow.set_tracking_uri("mlruns")
    model_uri = "models:/sentiment-logistic-regression/latest"
    print(f"[startup] Loading model from MLflow: {model_uri}")
    model = mlflow.sklearn.load_model(model_uri)
    print("[startup] MLflow model loaded successfully.")
    return model


def _load_from_pickle():
    """Fallback: load best model from data/best_model.pkl."""
    print("[startup] Falling back to data/best_model.pkl ...")
    with open("data/best_model.pkl", "rb") as f:
        model = pickle.load(f)
    print("[startup] Fallback model loaded from pickle.")
    return model


@app.on_event("startup")
def load_model():
    """Load vectorizer and model on API startup."""
    init_db()
    print("[startup] Initializing database ...")

    try:
        app.state.vectorizer = load_vectorizer("data/vectorizer.pkl")
    except Exception as e:
        print(f"[startup] ERROR loading vectorizer: {e}")
        app.state.vectorizer = None

    try:
        app.state.model = _load_from_mlflow()
        app.state.model_version = MODEL_VERSION
    except Exception as mlflow_err:
        warnings.warn(f"[startup] MLflow load failed: {mlflow_err}")
        try:
            app.state.model = _load_from_pickle()
            app.state.model_version = "logistic-regression-pickle-fallback"
        except Exception as pkl_err:
            warnings.warn(f"[startup] Pickle fallback also failed: {pkl_err}")
            app.state.model = None
            app.state.model_version = "none"

    if app.state.model:
        print("[startup] Model loaded successfully.")
    else:
        print("[startup] WARNING: No model loaded. Predictions will fail.")


def _run_prediction(headline: str, source: str) -> PredictResponse:
    """Run a single prediction and log it; raises HTTPException on failure."""
    if app.state.model is None or app.state.vectorizer is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")

    cleaned = clean_text(headline)
    if len(cleaned) < 5:
        raise HTTPException(status_code=422, detail="Headline too short after cleaning.")

    try:
        X = app.state.vectorizer.transform([cleaned])
        pred_int = app.state.model.predict(X)[0]
        proba = app.state.model.predict_proba(X)[0]
        confidence = round(float(max(proba)), 4)
        sentiment = LABEL_MAP[int(pred_int)]
        timestamp = datetime.utcnow().isoformat()

        log_prediction(headline, cleaned, sentiment, confidence)
        prediction_counter.labels(sentiment=sentiment, source=source).inc()
        model_confidence.observe(confidence)

        return PredictResponse(
            headline=headline,
            clean_headline=cleaned,
            sentiment=sentiment,
            confidence=confidence,
            model_version=app.state.model_version,
            timestamp=timestamp,
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {e}")


@app.get("/health", response_model=HealthResponse)
def health():
    """Return API health status, model state, and prediction count."""
    return HealthResponse(
        status="ok",
        model_loaded=app.state.model is not None,
        total_predictions=get_prediction_count(),
        model_version=getattr(app.state, "model_version", "none"),
    )


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    """Predict sentiment for a single headline."""
    active_requests.inc()
    start = time.time()
    try:
        result = _run_prediction(request.headline, request.source)
        return result
    finally:
        request_latency.observe(time.time() - start)
        active_requests.dec()


@app.post("/predict/batch", response_model=BatchPredictResponse)
def predict_batch(request: BatchPredictRequest):
    """Predict sentiment for a batch of headlines (max 50)."""
    start = time.time()
    results = []
    for item in request.headlines:
        results.append(_run_prediction(item.headline, item.source))
    elapsed_ms = round((time.time() - start) * 1000, 2)
    return BatchPredictResponse(results=results, total=len(results), processing_time_ms=elapsed_ms)


@app.get("/metrics")
def metrics():
    """Expose Prometheus metrics."""
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
