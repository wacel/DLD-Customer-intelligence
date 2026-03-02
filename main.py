import argparse
import os
import json

from data_pipeline.preprocessing import load_and_preprocess
from features.engineering import extract_features
from models.segmentation import train_segmentation_model
from models.classification import train_classification_model
from models.churn import train_churn_model
from evaluation.explainability import generate_shap_explanations, profile_clusters
import pandas as pd
import numpy as np


def pipeline(data_path, sample_size=None, n_clusters="auto", churn_reference_year=2021):
    os.makedirs('models', exist_ok=True)
    os.makedirs('evaluation/plots', exist_ok=True)

    print("=== DLD Customer Intelligence Pipeline ===")

    print(f"1. Loading and preprocessing data from {data_path}...")
    df = load_and_preprocess(data_path, sample_size=sample_size)
    # Basic data quality report for key columns
    os.makedirs('evaluation', exist_ok=True)
    dq_cols = [
        'transaction_id',
        'instance_date',
        'actual_worth',
        'meter_sale_price',
        'area_name_en',
        'area_name_ar',
        'property_usage_en',
        'property_type_en',
        'reg_type_en',
    ]
    data_quality = {}
    n_rows = len(df)
    for col in dq_cols:
        if col not in df.columns:
            continue
        s = df[col]
        info = {
            'dtype': str(s.dtype),
            'missing_pct': float(s.isna().mean()),
            'distinct': int(s.nunique(dropna=True)),
        }
        if pd.api.types.is_numeric_dtype(s):
            info['min'] = float(s.min())
            info['max'] = float(s.max())
        data_quality[col] = info
    with open('evaluation/data_quality.json', 'w', encoding='utf-8') as f:
        json.dump(
            {
                'n_rows': int(n_rows),
                'columns': data_quality,
            },
            f,
            indent=2,
        )
    print("2. Extracting features...")
    feats = extract_features(df)

    # Area-level aggregates (English) for geographic dashboard views
    area_agg = df.groupby('area_name_en').agg(
        volume=('transaction_id', 'count'),
        median_worth=('actual_worth', 'median'),
    ).reset_index()
    os.makedirs('evaluation', exist_ok=True)
    area_agg.to_csv('evaluation/area_aggregates.csv', index=False)

    # Area lifecycle cohorts (first active year vs activity year)
    if 'instance_date' in df.columns:
        df_year = df.copy()
        df_year['year'] = df_year['instance_date'].dt.year
        area_first_year = df_year.groupby('area_name_en')['year'].transform('min')
        df_year['area_cohort_year'] = area_first_year
        cohort = (
            df_year
            .groupby(['area_cohort_year', 'year'])
            .size()
            .reset_index(name='transactions')
        )
        cohort.to_csv('evaluation/area_cohort_lifecycle.csv', index=False)

    print("3. Training segmentation model...")
    feats_with_segments, kmeans_model = train_segmentation_model(feats, n_clusters=n_clusters)

    # Arabic x segment aggregates for richer Arabic intelligence views
    if 'area_name_ar' in df.columns:
        df_with_segments = df.join(feats_with_segments['segment'])
        seg_ar = (
            df_with_segments
            .dropna(subset=['area_name_ar'])
            .groupby(['segment', 'area_name_ar'])
            .agg(
                transactions=('transaction_id', 'count'),
                median_worth=('actual_worth', 'median'),
            )
            .reset_index()
        )
        seg_ar.to_csv('evaluation/segment_arabic_areas.csv', index=False)

    print("4. Generating cluster profiles...")
    profile_clusters(feats_with_segments, output_path='evaluation/cluster_profiles.csv')

    print("5. Training classifier...")
    rf_model, rf_acc = train_classification_model(feats_with_segments)

    print("6. Training churn prediction model...")
    xgb_model, xgb_acc = train_churn_model(feats, reference_year=churn_reference_year)

    # Segment-year trends for investor behavior over time
    if 'instance_date' in df.columns and 'segment' in feats_with_segments.columns:
        df_trend = df.join(feats_with_segments['segment'])
        df_trend['year'] = df_trend['instance_date'].dt.year
        seg_trends = (
            df_trend
            .groupby(['segment', 'year'])
            .agg(
                transactions=('transaction_id', 'count'),
                median_worth=('actual_worth', 'median'),
            )
            .reset_index()
            .sort_values(['segment', 'year'])
        )
        seg_trends.to_csv('evaluation/segment_year_trends.csv', index=False)

    # Churn predictions for risk buckets and segment-level risk
    try:
        cols_to_drop = ['transaction_id', 'segment']
        X_all = feats.drop(columns=[c for c in cols_to_drop if c in feats.columns])
        X_all = X_all.select_dtypes(include=['number'])
        if hasattr(xgb_model, 'predict_proba') and not X_all.empty:
            churn_probs = xgb_model.predict_proba(X_all)[:, 1]
            churn_df = pd.DataFrame(
                {
                    'transaction_id': feats['transaction_id'].values if 'transaction_id' in feats.columns else np.arange(len(feats)),
                    'year': feats['year'].values if 'year' in feats.columns else pd.NaT,
                    'churn_prob': churn_probs,
                },
                index=feats.index,
            )
            if 'segment' in feats_with_segments.columns:
                churn_df['segment'] = feats_with_segments['segment']
            churn_df.to_csv('evaluation/churn_predictions.csv', index=False)
    except Exception:
        # Best-effort; dashboard will degrade gracefully if this fails
        pass

    print("7. Generating SHAP explainability plots (this may take a moment)...")
    cols_to_drop = ['transaction_id', 'segment']
    X_explain = feats_with_segments.drop(columns=[c for c in cols_to_drop if c in feats_with_segments.columns])
    X_explain = X_explain.select_dtypes(include=['number'])
    if not X_explain.empty:
        print("   -> SHAP for Classifier (RF)")
        generate_shap_explanations(rf_model, X_explain, model_type='rf')
        print("   -> SHAP for Churn (XGB)")
        generate_shap_explanations(xgb_model, X_explain, model_type='xgb')

    print("=== Pipeline Complete ===")
    print(f"Classification Accuracy: {rf_acc:.4f}")
    print(f"Churn Model Accuracy: {xgb_acc:.4f}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Run DLD Data Pipeline and Training")
    parser.add_argument('--data', type=str, default='Transactions.csv', help='Path to Transactions.csv')
    parser.add_argument('--sample_size', type=int, default=10000, help='Number of rows to process (for memory/testing)')
    parser.add_argument('--n_clusters', default='auto', help='Number of segments or "auto" for silhouette-based selection')
    parser.add_argument('--churn_reference_year', type=int, default=2021, help='Transactions before this year are churned')
    args = parser.parse_args()
    n_clusters = int(args.n_clusters) if str(args.n_clusters).isdigit() else args.n_clusters
    pipeline(args.data, args.sample_size, n_clusters=n_clusters, churn_reference_year=args.churn_reference_year)
