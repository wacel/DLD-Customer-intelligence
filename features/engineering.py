import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

from features.text_encoding import encode_arabic_location_features


def extract_features(df):
    """
    Extracts numerical and categorical features from preprocessed transactions.
    Since we lack persistent customer IDs, we treat each transaction as the unit of analysis (investment event).
    """
    features = pd.DataFrame(index=df.index)
    features['transaction_id'] = df['transaction_id']

    # 1. Financial Signals
    features['log_actual_worth'] = np.log1p(df['actual_worth'])
    features['log_meter_sale_price'] = np.log1p(df['meter_sale_price'])

    # 2. Location Intelligence (English)
    # Target encoding by median area value (computed on the whole dataset)
    area_median_value = df.groupby('area_name_en')['actual_worth'].transform('median')
    features['area_price_index'] = np.log1p(area_median_value)

    # One-hot encode top 10 areas, group others into 'Other'
    top_areas = df['area_name_en'].value_counts().nlargest(10).index
    df_area = df['area_name_en'].apply(lambda x: x if x in top_areas else 'Other')
    area_dummies = pd.get_dummies(df_area, prefix='area')
    features = pd.concat([features, area_dummies], axis=1)

    # 2b. Location Intelligence (Arabic embeddings / encodings)
    arabic_loc_features = encode_arabic_location_features(
        df,
        text_cols=[
            'area_name_ar',
            'project_name_ar',
            'building_name_ar',
            'nearest_landmark_ar',
            'nearest_metro_ar',
            'nearest_mall_ar',
        ],
    )
    if not arabic_loc_features.empty:
        features = pd.concat([features, arabic_loc_features], axis=1)

    # 3. Behavioral / Property characteristics
    usage_dummies = pd.get_dummies(df['property_usage_en'], prefix='usage')
    type_dummies = pd.get_dummies(df['property_type_en'], prefix='type')
    reg_dummies = pd.get_dummies(df['reg_type_en'], prefix='reg_type')
    features = pd.concat([features, usage_dummies, type_dummies, reg_dummies], axis=1)

    # Number of buyers/sellers
    features['no_of_buyers'] = df['no_of_parties_role_2']
    features['no_of_sellers'] = df['no_of_parties_role_1']

    # 4. Temporal Patterns & RFM-style proxies
    features['year'] = df['instance_date'].dt.year
    features['month'] = df['instance_date'].dt.month
    features['quarter'] = df['instance_date'].dt.quarter

    # Recency proxy: days since transaction relative to latest date in the data
    max_date = df['instance_date'].max()
    features['days_since_transaction'] = (max_date - df['instance_date']).dt.days

    # Price-per-sqm percentile by area and year
    year_series = df['instance_date'].dt.year
    price_pct = df.groupby(['area_name_en', year_series])['meter_sale_price'].rank(pct=True)
    features['price_per_sqm_percentile'] = price_pct

    # Area-level value growth (YoY median actual_worth change)
    area_year = df.copy()
    area_year['year'] = year_series
    area_stats = (
        area_year
        .groupby(['area_name_en', 'year'])['actual_worth']
        .median()
        .reset_index()
    )
    area_stats['prev_year'] = area_stats['year'] - 1
    prev_stats = area_stats[['area_name_en', 'year', 'actual_worth']].rename(
        columns={'year': 'prev_year', 'actual_worth': 'prev_median_worth'},
    )
    merged = area_stats.merge(
        prev_stats,
        on=['area_name_en', 'prev_year'],
        how='left',
    )
    merged['value_growth'] = (
        (merged['actual_worth'] - merged['prev_median_worth'])
        / merged['prev_median_worth'].replace({0: np.nan})
    )
    merged = merged[['area_name_en', 'year', 'value_growth']]
    area_year = area_year.merge(
        merged,
        on=['area_name_en', 'year'],
        how='left',
    )
    features['area_value_growth'] = area_year['value_growth'].fillna(0.0)

    # Fill NAs if any remain
    features = features.fillna(0)

    # Ensure boolean columns are converted to int for XGBoost/KMeans
    for col in features.columns:
        if features[col].dtype == bool:
            features[col] = features[col].astype(int)

    return features

if __name__ == '__main__':
    import sys
    from data_pipeline.preprocessing import load_and_preprocess
    filepath = sys.argv[1] if len(sys.argv) > 1 else 'Transactions.csv'
    print("Loading data...")
    df = load_and_preprocess(filepath, sample_size=1000)
    print("Extracting features...")
    feats = extract_features(df)
    print(f"Created {feats.shape[1]} features.")
    print(feats.head())
