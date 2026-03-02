import json
import os

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

from evaluation.metrics import evaluate_classification

try:
    from xgboost import XGBClassifier
    _XGB_AVAILABLE = True
except ImportError:
    _XGB_AVAILABLE = False


def _get_X_y(features_with_segments_df):
    """Build numeric feature matrix and segment labels; validate segment column."""
    if 'segment' not in features_with_segments_df.columns:
        raise ValueError("Column 'segment' is required for classification.")
    y = features_with_segments_df['segment'].astype(int)
    if y.isna().any():
        raise ValueError("Segment labels contain missing values.")
    cols_to_drop = ['transaction_id', 'segment']
    X = features_with_segments_df.drop(columns=[c for c in cols_to_drop if c in features_with_segments_df.columns])
    X = X.select_dtypes(include=['number'])
    if X.empty:
        raise ValueError("No numeric features available for classification.")
    return X, y


def train_classification_model(
    features_with_segments_df,
    model_path='models/rf_classifier.pkl',
    classifier='rf',
    metrics_path='evaluation/classification_metrics.json',
):
    """
    Trains a classifier to predict the segment of a new transaction.
    classifier: 'rf' (Random Forest) or 'xgb' (XGBoost, if available).
    """
    X, y = _get_X_y(features_with_segments_df)
    # Time-aware split: train on older years, test on most recent year if available
    if "year" in features_with_segments_df.columns:
        years = features_with_segments_df["year"]
        max_year = years.max()
        train_mask = years < max_year
        test_mask = years == max_year
        # Fallback to random split if masks are degenerate
        if train_mask.sum() > 0 and test_mask.sum() > 0:
            X_train, X_test = X[train_mask], X[test_mask]
            y_train, y_test = y[train_mask], y[test_mask]
        else:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

    if classifier == 'xgb' and _XGB_AVAILABLE:
        model = XGBClassifier(
            n_estimators=120,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            eval_metric='mlogloss',
        )
    else:
        model = RandomForestClassifier(
            n_estimators=150,
            max_depth=10,
            min_samples_leaf=10,
            random_state=42,
            n_jobs=-1,
        )

    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    y_prob = model.predict_proba(X_test) if hasattr(model, 'predict_proba') else None

    metrics = evaluate_classification(y_test, preds, y_prob=y_prob)
    metrics['classifier'] = classifier
    report = classification_report(y_test, preds, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_test, preds).tolist()
    classes = sorted(y.unique().tolist())

    # Convert numpy types for JSON
    def _to_native(obj):
        if hasattr(obj, 'item'):
            return obj.item()
        if isinstance(obj, dict):
            return {k: _to_native(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_to_native(x) for x in obj]
        return obj

    metrics['classification_report'] = _to_native(report)
    metrics['confusion_matrix'] = cm
    metrics['classes'] = classes
    metrics = _to_native(metrics)

    print(f"Classification Accuracy: {metrics['accuracy']:.4f}")
    print(classification_report(y_test, preds, zero_division=0))

    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(
        {
            'model': model,
            'feature_columns': list(X.columns),
        },
        model_path,
    )

    os.makedirs(os.path.dirname(metrics_path), exist_ok=True)
    with open(metrics_path, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2)

    return model, metrics['accuracy']

if __name__ == '__main__':
    import sys
    sys.path.append('.') # Ensure path for local imports
    from data_pipeline.preprocessing import load_and_preprocess
    from features.engineering import extract_features
    from models.segmentation import train_segmentation_model

    print("Loading data and preparing segments...")
    df = load_and_preprocess('Transactions.csv', sample_size=1000)
    feats = extract_features(df)
    feats_with_segments, _ = train_segmentation_model(feats)

    print("Training classification model...")
    model, accuracy = train_classification_model(feats_with_segments)
