"""Prometheus metrics definitions for the sentiment API."""

from prometheus_client import Counter, Gauge, Histogram

prediction_counter = Counter(
    "predictions_total",
    "Total number of predictions made",
    ["sentiment", "source"],
)

request_latency = Histogram(
    "request_latency_seconds",
    "Request latency in seconds",
    buckets=[0.01, 0.05, 0.1, 0.5, 1.0],
)

model_confidence = Histogram(
    "model_confidence_score",
    "Distribution of model confidence scores",
    buckets=[0.1, 0.2, 0.3, 0.5, 0.7, 0.9],
)

active_requests = Gauge(
    "active_requests_total",
    "Number of requests currently being processed",
)

drift_score = Gauge(
    "drift_score_current",
    "Current data drift score from monitoring",
)
