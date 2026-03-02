# DLD Real Estate Customer Intelligence Platform

End-to-end pipeline for segmenting DLD transaction data, classifying investor segments, predicting churn risk, and surfacing insights via a Streamlit dashboard. Arabic location fields are preserved, encoded, and used in features and in an Arabic-focused dashboard view.

## Architecture

- **Data pipeline** (`data_pipeline/preprocessing.py`): Loads `Transactions.csv`, parses dates, handles missing values, and **keeps Arabic `*_ar` columns** (filled with `Unknown_ar` when missing).
- **Feature engineering** (`features/engineering.py`): Financial signals (log worth, price percentiles, area value growth), location (English area dummies, area price index), **Arabic location encodings** (from `features/text_encoding.py`: embeddings or frequency-based), behavioral/temporal (year, month, quarter, days since transaction, buyers/sellers counts).
- **Arabic text encoding** (`features/text_encoding.py`): Converts Arabic text columns (e.g. `area_name_ar`, `project_name_ar`) into numeric features. Uses **sentence-transformers** (multilingual MiniLM) if installed; otherwise **frequency-based encoding**. Results can be cached in `data/arabic_embeddings.parquet`.
- **Segmentation** (`models/segmentation.py`): K-Means on numeric features only; **optional auto K** via silhouette score (`n_clusters="auto"`). Writes `models/kmeans_model.pkl` and `evaluation/segmentation_metrics.json`.
- **Classification** (`models/classification.py`): Predicts segment (RF or optional XGBoost). Writes `models/rf_classifier.pkl` and `evaluation/classification_metrics.json`.
- **Churn** (`models/churn.py`): XGBoost with proxy target (transactions before a **configurable reference year** = churned). Writes `models/churn_model.pkl` and `evaluation/churn_metrics.json`.
- **Evaluation** (`evaluation/`): Silhouette for clustering; accuracy, F1, ROC-AUC for classification/churn; **cluster profiles** saved to `evaluation/cluster_profiles.csv`; SHAP summary plots in `evaluation/plots/`.
- **Dashboard** (`dashboard/app.py`): Streamlit app with tabs: **Segments Overview** (real cluster profiles and metrics), **Geographic Patterns** (area aggregates), **Churn Risk Monitor** (model metrics and segment-level view), **Market Trends / Explainability** (SHAP images), **Arabic Location Intelligence** (Arabic area names and counts/median worth).

## How to run

> **Important**: The dataset is **not included** in this repository.  
> Download the DLD transactions dataset separately and save it as **`Transactions.csv` in the project root** (`c:\Users\...\PycharmProjects\test\Transactions.csv`), next to `main.py`.

1. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```
   For rich Arabic embeddings (optional): `pip install sentence-transformers`

2. **Run the pipeline**
   ```bash
   python main.py --data Transactions.csv [--sample_size N] [--n_clusters 4|auto] [--churn_reference_year 2021]
   ```
   - `--data`: Path to `Transactions.csv`.
   - `--sample_size`: Limit rows (default 10000); omit for full data.
   - `--n_clusters`: Number of segments or `auto` for silhouette-based choice.
   - `--churn_reference_year`: Transactions before this year are labeled churned.

3. **Launch the dashboard**
   ```bash
   streamlit run dashboard/app.py
   ```
   Ensure you run from the project root so paths like `models/`, `evaluation/` and `Transactions.csv` resolve.

## Outputs

| Path | Description |
|------|-------------|
| `models/kmeans_model.pkl` | K-Means model, scaler, feature list, n_clusters |
| `models/rf_classifier.pkl` | Segment classifier |
| `models/churn_model.pkl` | Churn (XGBoost) model |
| `evaluation/segmentation_metrics.json` | Silhouette score, n_clusters |
| `evaluation/classification_metrics.json` | Accuracy, F1, ROC-AUC, classification report |
| `evaluation/churn_metrics.json` | Accuracy, ROC-AUC, reference year, report |
| `evaluation/cluster_profiles.csv` | Per-segment mean of numeric features |
| `evaluation/area_aggregates.csv` | Per-area transaction count and median worth |
| `evaluation/plots/shap_summary_rf.png` | SHAP summary for classifier |
| `evaluation/plots/shap_summary_xgb.png` | SHAP summary for churn model |
| `data/arabic_embeddings.parquet` | Cached Arabic encodings (if generated, optional) |

## Arabic fields

Arabic columns (`*_ar`) are **no longer dropped**. They are filled with `Unknown_ar` when missing. Selected fields (`area_name_ar`, `project_name_ar`, `building_name_ar`, `nearest_landmark_ar`, `nearest_metro_ar`, `nearest_mall_ar`) are passed to `encode_arabic_location_features()` and used as numeric features in segmentation, classification, and churn. The dashboard tab **Arabic Location Intelligence** shows transaction counts and median worth by Arabic area name when `Transactions.csv` is available.

## Interpreting the dashboard (for analysts)

- **Segments Overview**: Investor segments with their average ticket size and key feature profiles, plus segment evolution over time (transactions and median worth per year).
- **Geographic Patterns**: Where capital is deployed (volume and median worth by area) and how overall market volume/prices evolve by year.
- **Churn Risk Monitor**: How well the churn model performs (accuracy, ROC-AUC, lift in top 10% highest-risk) and how predicted churn risk changes over time (by year and optionally by segment).
- **Market Trends / Explainability**: Global feature importance for the segment classifier and churn model (SHAP), plus detailed per-class performance tables.
- **Arabic Location Intelligence**: Arabic area names and their volumes/median worth overall and per segment, for Dubai-specific, Arabic-aware analysis.
- **Lifecycle / Cohorts**: Area “vintages” (first active year) and how their transaction activity evolves over time.
- **Scenario Simulator**: Type a hypothetical transaction (including Arabic fields) and see its predicted segment and churn risk, with a comparison against the chosen segment’s mean profile.
