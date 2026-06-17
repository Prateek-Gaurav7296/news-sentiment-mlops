"""Pydantic request and response schemas for the sentiment API."""

from typing import List

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    """Single headline prediction request."""

    headline: str = Field(..., min_length=5, max_length=500)
    source: str = Field(default="manual")


class PredictResponse(BaseModel):
    """Single headline prediction response."""

    headline: str
    clean_headline: str
    sentiment: str
    confidence: float
    model_version: str
    timestamp: str


class HealthResponse(BaseModel):
    """API health check response."""

    status: str
    model_loaded: bool
    total_predictions: int
    model_version: str


class BatchPredictRequest(BaseModel):
    """Batch prediction request for up to 50 headlines."""

    headlines: List[PredictRequest] = Field(..., min_length=1, max_length=50)


class BatchPredictResponse(BaseModel):
    """Batch prediction response with timing info."""

    results: List[PredictResponse]
    total: int
    processing_time_ms: float
