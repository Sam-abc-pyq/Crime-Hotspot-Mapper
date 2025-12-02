# train_model.py
#
# Robust trainer for CrimeHotspot AI
# - Uses KMeans for spatial clusters
# - Marks top 30% busiest clusters as "high risk" (target=1)
# - Trains RandomForestClassifier
# - Handles case where only one class appears gracefully

import os
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
import joblib

CURRENT_DATA = "data/current_upload.csv"
DEFAULT_DATA = "data/sample_crime.csv"
MODEL_PATH = "models/crime_model.pkl"


def load_data():
    """Load data from current_upload if present, else from sample_crime."""
    if os.path.exists(CURRENT_DATA):
        path = CURRENT_DATA
    else:
        path = DEFAULT_DATA

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"No data file found at {path}. "
            "Upload/transform a CSV or create data/sample_crime.csv."
        )

    df = pd.read_csv(path)
    if "date" not in df.columns:
        raise ValueError("CSV must contain a 'date' column.")
    df["date"] = pd.to_datetime(df["date"])
    return df


def feature_engineering(df: pd.DataFrame, n_clusters: int = 20):
    """
    Create features:
      - time features: hour, dayofweek, month
      - spatial clusters via KMeans
      - target: 1 for top 30% busiest clusters, else 0
    """
    df = df.dropna(subset=["latitude", "longitude", "date"]).copy()

    # Time features
    df["hour"] = df["date"].dt.hour
    df["dayofweek"] = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month

    # Spatial clusters
    coords = df[["latitude", "longitude"]].to_numpy()
    # Ensure at least 2 clusters, not more than number of points
    if len(coords) < 2:
        raise ValueError("Not enough rows with valid lat/long to train a model.")

    n_clusters = min(n_clusters, max(2, len(coords) // 50))
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    df["cluster"] = kmeans.fit_predict(coords)

    # Cluster-level counts
    cluster_counts = (
        df.groupby("cluster")
        .size()
        .reset_index(name="count")
        .sort_values("count")
    )

    # Mark top 30% clusters as high risk
    k = max(1, int(round(0.3 * len(cluster_counts))))
    high_clusters = set(cluster_counts.tail(k)["cluster"].tolist())

    df["target"] = df["cluster"].apply(lambda c: 1 if c in high_clusters else 0)

    X = df[["cluster", "hour", "dayofweek", "month"]].copy()
    y = df["target"].astype(int)

    return X, y, kmeans


def train_model():
    print("Loading data...")
    df = load_data()

    print("Engineering features...")
    X, y, kmeans = feature_engineering(df)

    print("Splitting train/test...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print("Training RandomForestClassifier...")
    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        random_state=42,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)

    print("Evaluating model...")
    proba = clf.predict_proba(X_test)

    # Handle both normal (2-class) and degenerate (1-class) cases
    if proba.shape[1] == 1:
        print(
            "WARNING: Only one class detected in training labels; "
            "ROC-AUC is not defined."
        )
        print(f"Classes: {clf.classes_}")
    else:
        auc = roc_auc_score(y_test, proba[:, 1])
        preds = (proba[:, 1] > 0.5).astype(int)
        print(f"ROC-AUC: {auc:.4f}")
        print(classification_report(y_test, preds))

    os.makedirs("models", exist_ok=True)
    joblib.dump({"model": clf, "kmeans": kmeans}, MODEL_PATH)
    print(f"Saved model & kmeans to {MODEL_PATH}")


if __name__ == "__main__":
    train_model()
