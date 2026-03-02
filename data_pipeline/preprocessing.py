import pandas as pd
import numpy as np

def load_and_preprocess(filepath, sample_size=None):
    """
    Loads DLD transactions data and performs initial preprocessing.
    """
    # Limit rows for development if sample_size is provided
    if sample_size:
        df = pd.read_csv(filepath, nrows=sample_size)
    else:
        df = pd.read_csv(filepath)

    # 1. Preserve Arabic columns and standardize missing values
    arabic_cols = [c for c in df.columns if c.endswith('_ar')]
    for col in arabic_cols:
        df[col] = df[col].fillna('Unknown_ar')

    # 2. Parse dates
    df['instance_date'] = pd.to_datetime(df['instance_date'], format='%d-%m-%Y', errors='coerce')

    # 3. Handle Missing Values
    # High missing value numericals (>95% null usually)
    df = df.drop(columns=['rent_value', 'meter_rent_price'], errors='ignore')

    # Categorical fields with missing values
    cat_cols_to_fill = [
        'property_sub_type_en', 'building_name_en', 'project_name_en', 
        'master_project_en', 'nearest_landmark_en', 'nearest_mall_en', 
        'rooms_en'
    ]
    for col in cat_cols_to_fill:
        if col in df.columns:
            df[col] = df[col].fillna('Unknown')
            
    # Project number can be treated as a string categorical
    if 'project_number' in df.columns:
        df['project_number'] = df['project_number'].fillna('Unknown').astype(str)

    # Fill numerical with median where appropriate
    if 'actual_worth' in df.columns:
        df['actual_worth'] = df['actual_worth'].fillna(df['actual_worth'].median())
    if 'meter_sale_price' in df.columns:
        df['meter_sale_price'] = df['meter_sale_price'].fillna(df['meter_sale_price'].median())
        
    # Drop rows with missing critical information if any
    critical_cols = ['transaction_id', 'actual_worth', 'instance_date']
    df = df.dropna(subset=critical_cols)

    return df

if __name__ == "__main__":
    import sys
    filepath = sys.argv[1] if len(sys.argv) > 1 else 'Transactions.csv'
    print(f"Loading and preprocessing {filepath}...")
    df_clean = load_and_preprocess(filepath, sample_size=1000)
    print(f"Cleaned dataset shape: {df_clean.shape}")
    print(df_clean.info())
