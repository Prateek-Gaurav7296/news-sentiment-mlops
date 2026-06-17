"""Basic API tests using FastAPI TestClient."""

import sys

import pytest

sys.path.insert(0, "src")

import pytest
from fastapi.testclient import TestClient

from api.main import app


@pytest.fixture(scope="module")
def client():
    """Start the app with lifespan (triggers startup) for all tests."""
    with TestClient(app) as c:
        yield c


def test_health_endpoint(client):
    """GET /health returns 200 and status ok."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"


def test_predict_positive(client):
    """POST /predict with a financial headline returns a valid sentiment."""
    response = client.post(
        "/predict",
        json={"headline": "Apple reports record quarterly earnings beating all analyst expectations"},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["sentiment"] in ["positive", "negative", "neutral"]
    assert 0.0 <= data["confidence"] <= 1.0


def test_predict_empty_headline(client):
    """POST /predict with too-short headline returns 422."""
    response = client.post("/predict", json={"headline": "hi"})
    assert response.status_code == 422


def test_predict_batch(client):
    """POST /predict/batch with 3 headlines returns 3 results."""
    response = client.post(
        "/predict/batch",
        json={
            "headlines": [
                {"headline": "Apple reports record quarterly earnings this year"},
                {"headline": "Bank collapse triggers market panic as stocks plummet"},
                {"headline": "Federal Reserve holds interest rates steady amid uncertainty"},
            ]
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert data["total"] == 3
    assert len(data["results"]) == 3


def test_metrics_endpoint(client):
    """GET /metrics returns 200 with Prometheus text format."""
    response = client.get("/metrics")
    assert response.status_code == 200
