"""SQLite-backed prediction logger for drift detection."""

import sqlite3
from datetime import datetime

import pandas as pd

DB_PATH = "data/predictions.db"


def init_db(db_path=DB_PATH):
    """Create the predictions table if it doesn't exist."""
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            headline TEXT,
            clean_headline TEXT,
            predicted_label TEXT,
            confidence REAL,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    conn.commit()
    conn.close()
    print(f"[init_db] Database ready at {db_path}.")


def log_prediction(headline, clean_headline, predicted_label, confidence, db_path=DB_PATH):
    """Insert a single prediction row into the predictions table."""
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        INSERT INTO predictions (headline, clean_headline, predicted_label, confidence, timestamp)
        VALUES (?, ?, ?, ?, ?)
        """,
        (headline, clean_headline, predicted_label, confidence, datetime.utcnow()),
    )
    conn.commit()
    conn.close()


def get_recent_predictions(n=500, db_path=DB_PATH):
    """Return the last n prediction rows as a pandas DataFrame."""
    conn = sqlite3.connect(db_path)
    df = pd.read_sql_query(
        f"SELECT * FROM predictions ORDER BY id DESC LIMIT {n}", conn
    )
    conn.close()
    return df


def get_prediction_count(db_path=DB_PATH):
    """Return total count of logged predictions."""
    conn = sqlite3.connect(db_path)
    count = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
    conn.close()
    return count


if __name__ == "__main__":
    init_db()
    log_prediction(
        headline="Apple shares surge after record earnings",
        clean_headline="apple shares surge after record earnings",
        predicted_label="positive",
        confidence=0.92,
    )
    print(f"[main] Total predictions: {get_prediction_count()}")
    print(get_recent_predictions(n=5))
