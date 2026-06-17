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

## Week 2 — Coming Soon

- **Drift detection** with Evidently AI (comparing live predictions vs `reference.parquet`)
- **FastAPI inference server** serving the best registered MLflow model
- **Automated retraining trigger** when drift score exceeds threshold
- **Prefect scheduled deployment** running drift checks on a cron schedule
