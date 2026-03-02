import json
import os

import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import joblib

from evaluation.metrics import evaluate_classification


def train_churn_model(
    features_df,
    model_path='models/churn_model.pkl',
    reference_year=2021,
    metrics_path='evaluation/churn_metrics.json',
):
    """
    Trains an XGBoost model to predict churn risk.
    Proxy target: transactions before reference_year are considered churned (1).
    Uses only numeric features aligned with the rest of the pipeline.
    """
    if 'year' not in features_df.columns:
        raise ValueError("Feature 'year' is required for churn target.")
    max_year = int(features_df['year'].max())
    # Clamp reference_year to be at most max_year
    ref_year = min(reference_year, max_year)
    y = (features_df['year'] < ref_year).astype(int)

    # Drop ID and time-derived fields from features to avoid trivial leakage
    cols_to_drop = [
        'transaction_id',
        'segment',
        'year',
        'month',
        'quarter',
        'days_since_transaction',
    ]
    X = features_df.drop(columns=[c for c in cols_to_drop if c in features_df.columns])
    X = X.select_dtypes(include=['number'])
    if X.empty:
        raise ValueError("No numeric features available for churn model.")

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    xgb = XGBClassifier(n_estimators=100, random_state=42, eval_metric='logloss')
    xgb.fit(X_train, y_train)

    preds = xgb.predict(X_test)
    y_prob = xgb.predict_proba(X_test)
    metrics = evaluate_classification(y_test, preds, y_prob=y_prob)
    metrics['reference_year'] = reference_year

    # Simple lift analysis: top 10% highest-risk vs baseline churn rate
    pos_prob = y_prob[:, 1]
    baseline_rate = float(y_test.mean())
    n_top = max(1, int(0.10 * len(y_test)))
    top_idx = np.argsort(-pos_prob)[:n_top]
    top_rate = float(y_test.iloc[top_idx].mean())
    metrics['baseline_churn_rate'] = baseline_rate
    metrics['top_decile_churn_rate'] = top_rate
    metrics['lift_top_decile'] = float(top_rate / baseline_rate) if baseline_rate > 0 else None

    report = classification_report(y_test, preds, output_dict=True, zero_division=0)

    def _to_native(obj):
        if hasattr(obj, 'item'):
            return obj.item()
        if isinstance(obj, dict):
            return {k: _to_native(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_to_native(x) for x in obj]
        return obj
    metrics['classification_report'] = _to_native(report)
    metrics = _to_native(metrics)

    print(f"Churn Model Accuracy: {metrics['accuracy']:.4f}")

    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(
        {
            'model': xgb,
            'feature_columns': list(X.columns),
        },
        model_path,
    )

    os.makedirs(os.path.dirname(metrics_path), exist_ok=True)
    with open(metrics_path, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2)

    return xgb, metrics['accuracy']

if __name__ == '__main__':
    import sys
    sys.path.append('.') # Ensure path for local imports
    from data_pipeline.preprocessing import load_and_preprocess
    from features.engineering import extract_features
    
    print("Loading data...")
    df = load_and_preprocess('Transactions.csv', sample_size=1000)
    feats = extract_features(df)
    
    print("Training churn model...")
    model, accuracy = train_churn_model(feats)
