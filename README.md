# News Sentiment Drift Monitor

End-to-end MLOps pipeline that classifies financial news headlines and monitors for distribution drift with auto-retraining.

---

## Setup

```bash
# 1. Create and activate virtual environment with uv
uv venv
source .venv/bin/activate

# 2. Install dependencies
uv pip install -r requirements.txt

# 3. Download dataset
#    Go to: https://www.kaggle.com/datasets/ankurzing/sentiment-analysis-for-financial-news
#    Place the CSV at: data/all-data.csv
```

---

## How to Run (Week 1)

**Step 1 — Start MLflow tracking server** (separate terminal):
```bash
mlflow ui --port 5000
# Open http://localhost:5000 to see experiments
```

**Step 2 — Run the data pipeline:**
```bash
python src/data_pipeline.py
# Outputs: data/vectorizer.pkl, data/reference.parquet
# Prints class distribution and feature shapes
```

**Step 3 — Train models and register best:**
```bash
python src/train.py
# Trains LogisticRegression, MultinomialNB, RandomForest
# Logs all runs to MLflow, promotes best model with stage=production tag
```

**Step 4 — Run the Prefect orchestration flow:**
```bash
python pipelines/training_flow.py
# Runs the full pipeline as a Prefect flow with task-level observability
```

---

## What Week 1 Builds

| File | Purpose |
|------|---------|
| `src/data_pipeline.py` | Load, clean, TF-IDF vectorize, save reference snapshot |
| `src/train.py` | MLflow experiment tracking, 3-model comparison, model registry |
| `pipelines/training_flow.py` | Prefect flow orchestrating the full training pipeline |
| `src/logger.py` | SQLite prediction logger for future drift detection |
| `data/reference.parquet` | 500-row training snapshot for Evidently baseline |
| `data/vectorizer.pkl` | Saved TF-IDF vectorizer for inference and retraining |

---

## Week 2 — FastAPI Serving, Docker, AWS CI/CD

### Architecture

```
┌─────────────────────────────────────────────────────┐
│                   GitHub Actions                     │
│  push to main → test → build → ECR → App Runner     │
└────────────────────┬────────────────────────────────┘
                     │
         ┌───────────▼───────────┐
         │   Docker Compose      │
         │  ┌─────────────────┐  │
         │  │  FastAPI :8000  │◄─┼── POST /predict
         │  └────────┬────────┘  │
         │           │           │
         │  ┌────────▼────────┐  │
         │  │  MLflow :5000   │  │
         │  └─────────────────┘  │
         │  ┌─────────────────┐  │
         │  │ Prometheus:9090 │  │
         │  └────────┬────────┘  │
         │  ┌────────▼────────┐  │
         │  │  Grafana :3000  │  │
         │  └─────────────────┘  │
         └───────────────────────┘
```

### Run locally with Docker

```bash
docker-compose up --build
# API:        http://localhost:8000
# MLflow:     http://localhost:5000
# Prometheus: http://localhost:9090
# Grafana:    http://localhost:3000  (admin / mlops123)
```

### API endpoints

```bash
# Health check
curl http://localhost:8000/health

# Single prediction
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"headline": "Apple reports record profits this quarter"}'

# Batch prediction
curl -X POST http://localhost:8000/predict/batch \
  -H "Content-Type: application/json" \
  -d '{
    "headlines": [
      {"headline": "Apple reports record profits this quarter"},
      {"headline": "Bank collapse triggers market panic"},
      {"headline": "Fed holds rates steady amid uncertainty"}
    ]
  }'

# Prometheus metrics
curl http://localhost:8000/metrics
```

### Run standalone inference (no server needed)

```bash
python src/predict.py
```

### Deploy to AWS

**One-time setup:**

```bash
# 1. Create ECR repository
aws ecr create-repository \
  --repository-name news-sentiment-mlops \
  --region ap-south-1

# 2. Create IAM role for App Runner to pull from ECR
#    Role name: AppRunnerECRAccessRole
#    Attach policy: AmazonEC2ContainerRegistryReadOnly

# 3. Add GitHub Actions secrets in repo Settings → Secrets:
#    AWS_ACCESS_KEY_ID     = your IAM key
#    AWS_SECRET_ACCESS_KEY = your IAM secret
```

**Deploy (automatic on push):**

```bash
git add .
git commit -m "Week 2 — FastAPI serving, Docker, AWS ECR, GitHub Actions CI/CD"
git push origin main
# GitHub Actions triggers: test → build+push ECR → deploy App Runner
```

### What Week 2 Builds

| File | Purpose |
|------|---------|
| `api/schemas.py` | Pydantic request/response models |
| `api/metrics.py` | Prometheus counters, histograms, gauges |
| `api/main.py` | FastAPI app with /predict, /health, /metrics |
| `src/predict.py` | Standalone inference script |
| `Dockerfile` | Multi-stage build for linux/amd64 |
| `docker-compose.yml` | Full local stack (API + MLflow + Prometheus + Grafana) |
| `monitoring/prometheus.yml` | Prometheus scrape config |
| `.github/workflows/retrain_deploy.yml` | CI/CD: test → ECR → App Runner |
| `tests/test_api.py` | pytest API tests |

---

## Week 3 — Coming Soon

- **Evidently AI** drift detection comparing live predictions vs `data/reference.parquet`
- **Automated retraining trigger** when drift score exceeds threshold
- **Prefect scheduled deployment** running drift checks on a cron schedule
