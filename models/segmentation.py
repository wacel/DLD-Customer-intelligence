import json
import os

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import joblib

from evaluation.metrics import evaluate_clustering


def _select_numeric_features(features_df: pd.DataFrame, cols_to_drop=None) -> pd.DataFrame:
    """
    Utility to drop identifier columns and keep only numeric columns
    for clustering robustness.
    """
    if cols_to_drop is None:
        cols_to_drop = []

    df = features_df.drop(columns=[c for c in cols_to_drop if c in features_df.columns])
    numeric_df = df.select_dtypes(include=["number"]).copy()

    if numeric_df.empty:
        raise ValueError("No numeric features available for clustering after preprocessing.")

    # Drop columns with zero variance to avoid degenerate features
    nunique = numeric_df.nunique()
    constant_cols = nunique[nunique <= 1].index.tolist()
    if constant_cols:
        numeric_df = numeric_df.drop(columns=constant_cols)

    if numeric_df.empty:
        raise ValueError("All numeric features are constant; cannot perform clustering.")

    return numeric_df


def _auto_select_k(X_scaled_df: pd.DataFrame, candidate_ks=None):
    """
    Uses silhouette score over a small grid of k values to select
    an optimal number of clusters.
    """
    if candidate_ks is None:
        candidate_ks = [3, 4, 5, 6, 7, 8]

    best_k = None
    best_score = -1.0
    best_model = None
    best_labels = None

    for k in candidate_ks:
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = model.fit_predict(X_scaled_df)
        score = evaluate_clustering(X_scaled_df, labels)
        if score > best_score:
            best_score = score
            best_k = k
            best_model = model
            best_labels = labels

    return best_model, best_labels, best_k, best_score


def train_segmentation_model(features_df, n_clusters="auto", model_path='models/kmeans_model.pkl'):
    """
    Trains a K-Means clustering model on the extracted features.
    Ensures only numeric, non-constant features are used.

    If n_clusters == \"auto\", selects k in a small grid using
    silhouette score.
    """
    # Drop identifier columns before clustering and restrict to numeric
    X = _select_numeric_features(features_df, cols_to_drop=['transaction_id'])

    # K-Means requires scaled data
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled_df = pd.DataFrame(X_scaled)

    if n_clusters == "auto":
        kmeans, labels, best_k, sil_score = _auto_select_k(X_scaled_df)
        n_clusters = best_k
    else:
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X_scaled_df)
        sil_score = evaluate_clustering(X_scaled_df, labels)

    features_df['segment'] = labels

    # Save model, scaler, and basic clustering metrics
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(
        {
            'model': kmeans,
            'scaler': scaler,
            'feature_columns': list(X.columns),
            'n_clusters': n_clusters,
        },
        model_path,
    )

    # Persist evaluation metrics for downstream consumption
    os.makedirs('evaluation', exist_ok=True)
    metrics_path = os.path.join('evaluation', 'segmentation_metrics.json')
    with open(metrics_path, 'w', encoding='utf-8') as f:
        json.dump(
            {
                'silhouette_score': float(sil_score),
                'n_clusters': int(n_clusters),
            },
            f,
            indent=2,
        )

    return features_df, kmeans

if __name__ == '__main__':
    import sys
    sys.path.append('.')  # Ensure path for local imports
    from data_pipeline.preprocessing import load_and_preprocess
    from features.engineering import extract_features

    print("Loading data...")
    df = load_and_preprocess('Transactions.csv', sample_size=1000)
    print("Extracting features...")
    feats = extract_features(df)

    print("Training clustering model...")
    feats_with_segments, model = train_segmentation_model(feats, n_clusters="auto")
    print(f"Segment counts:\n{feats_with_segments['segment'].value_counts()}")
