import json
import os
import sys
from pathlib import Path

import pandas as pd
import numpy as np
import plotly.express as px
import streamlit as st
from PIL import Image

# Ensure project root is on sys.path so `features` and other modules can be imported
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from features.engineering import extract_features

st.set_page_config(page_title="DLD Customer Intelligence", layout="wide")
st.title("DLD Real Estate Customer Intelligence Platform")

st.markdown("""
Use this dashboard to explore **who invests**, **where they invest**, and **who is at risk of churning** in Dubai real estate.

**How to use this app:**
- Run the training pipeline first: `python main.py --data Transactions.csv [--sample_size N]`
- Then start the app: `streamlit run dashboard/app.py`
""")


@st.cache_data
def load_models():
    out = {"kmeans": None, "rf": None, "churn": None}
    if os.path.exists("models/kmeans_model.pkl"):
        import joblib
        data = joblib.load("models/kmeans_model.pkl")
        # Segmentation is stored as a dict with model, scaler, feature_columns, n_clusters
        if isinstance(data, dict):
            out["kmeans"] = data
        else:
            out["kmeans"] = {"model": data, "scaler": None, "feature_columns": None, "n_clusters": None}
    if os.path.exists("models/rf_classifier.pkl"):
        import joblib
        data = joblib.load("models/rf_classifier.pkl")
        if isinstance(data, dict):
            out["rf"] = data
        else:
            out["rf"] = {"model": data, "feature_columns": None}
    if os.path.exists("models/churn_model.pkl"):
        import joblib
        data = joblib.load("models/churn_model.pkl")
        if isinstance(data, dict):
            out["churn"] = data
        else:
            out["churn"] = {"model": data, "feature_columns": None}
    return out


@st.cache_data
def load_segment_distribution():
    if os.path.exists("evaluation/cluster_profiles.csv"):
        df = pd.read_csv("evaluation/cluster_profiles.csv")
        if "segment" in df.columns or df.index.name == "segment":
            counts = df  # profile has one row per segment
            return df, counts
        return df, None
    return None, None


@st.cache_data
def load_metrics():
    metrics = {}
    if os.path.exists("evaluation/segmentation_metrics.json"):
        with open("evaluation/segmentation_metrics.json", encoding="utf-8") as f:
            metrics["segmentation"] = json.load(f)
    if os.path.exists("evaluation/classification_metrics.json"):
        with open("evaluation/classification_metrics.json", encoding="utf-8") as f:
            metrics["classification"] = json.load(f)
    if os.path.exists("evaluation/churn_metrics.json"):
        with open("evaluation/churn_metrics.json", encoding="utf-8") as f:
            metrics["churn"] = json.load(f)
    return metrics


@st.cache_data
def load_training_reports():
    """
    Returns structured DataFrames for classification and churn reports, if available.
    """
    cls_df = None
    churn_df = None
    if os.path.exists("evaluation/classification_metrics.json"):
        with open("evaluation/classification_metrics.json", encoding="utf-8") as f:
            cls_metrics = json.load(f)
        report = cls_metrics.get("classification_report")
        if isinstance(report, dict):
            cls_df = pd.DataFrame(report).T
    if os.path.exists("evaluation/churn_metrics.json"):
        with open("evaluation/churn_metrics.json", encoding="utf-8") as f:
            churn_metrics = json.load(f)
        report = churn_metrics.get("classification_report")
        if isinstance(report, dict):
            churn_df = pd.DataFrame(report).T
    return cls_df, churn_df


@st.cache_data
def load_area_aggregates():
    if os.path.exists("evaluation/area_aggregates.csv"):
        return pd.read_csv("evaluation/area_aggregates.csv")
    return None


@st.cache_data
def load_data_quality():
    if os.path.exists("evaluation/data_quality.json"):
        with open("evaluation/data_quality.json", encoding="utf-8") as f:
            return json.load(f)
    return None


@st.cache_data
def load_year_trends(data_path="Transactions.csv"):
    """
    Simple yearly trends: transaction volume and median worth per year.
    """
    if not os.path.exists(data_path):
        return None
    try:
        df = pd.read_csv(data_path)
        df["instance_date"] = pd.to_datetime(df["instance_date"], format="%d-%m-%Y", errors="coerce")
        df = df.dropna(subset=["instance_date", "actual_worth"])
        df["year"] = df["instance_date"].dt.year
        trends = (
            df.groupby("year")
            .agg(
                transactions=("transaction_id", "count"),
                median_worth=("actual_worth", "median"),
            )
            .reset_index()
            .sort_values("year")
        )
        return trends
    except Exception:
        return None


@st.cache_data
def load_area_cohort():
    if os.path.exists("evaluation/area_cohort_lifecycle.csv"):
        return pd.read_csv("evaluation/area_cohort_lifecycle.csv")
    return None


def _forecast_linear(trends_df: pd.DataFrame, target_col: str, horizon_year: int):
    """
    Simple linear forecast for a target column up to horizon_year.
    Returns a DataFrame with 'year' and target_col for forecast years only.
    """
    if trends_df is None or len(trends_df) < 2:
        return None
    df = trends_df.dropna(subset=["year", target_col]).copy()
    if df.empty:
        return None
    x = df["year"].values.astype(float)
    y = df[target_col].values.astype(float)
    if len(np.unique(x)) < 2:
        return None
    m, b = np.polyfit(x, y, deg=1)
    last_year = int(df["year"].max())
    years_future = np.arange(last_year + 1, horizon_year + 1, dtype=int)
    if len(years_future) == 0:
        return None
    y_future = m * years_future + b
    return pd.DataFrame({"year": years_future, target_col: y_future})


@st.cache_data
def load_segment_arabic_areas():
    if os.path.exists("evaluation/segment_arabic_areas.csv"):
        return pd.read_csv("evaluation/segment_arabic_areas.csv")
    return None


@st.cache_data
def load_segment_year_trends():
    if os.path.exists("evaluation/segment_year_trends.csv"):
        return pd.read_csv("evaluation/segment_year_trends.csv")
    return None


@st.cache_data
def load_churn_predictions():
    if os.path.exists("evaluation/churn_predictions.csv"):
        return pd.read_csv("evaluation/churn_predictions.csv")
    return None


@st.cache_data
def load_arabic_areas(data_path="Transactions.csv", sample_size=50000):
    """Load area_name_ar and area_name_en with worth for Arabic-focused view."""
    try:
        df = pd.read_csv(
            data_path,
            nrows=sample_size,
            usecols=["area_name_ar", "area_name_en", "actual_worth"],
            encoding="utf-8",
        )
        df = df.dropna(subset=["area_name_ar", "actual_worth"])
        return df
    except Exception:
        return None


models = load_models()
cluster_profiles, _ = load_segment_distribution()
metrics = load_metrics()
area_agg = load_area_aggregates()
area_cohort = load_area_cohort()
segment_arabic_areas = load_segment_arabic_areas()
segment_year_trends = load_segment_year_trends()
churn_predictions = load_churn_predictions()
data_quality = load_data_quality()


# Segment playbooks to turn segments into actionable personas
SEGMENT_PLAYBOOKS = {
    0: {
        "title": "Institutional / High-volume investors",
        "summary": "Large, frequent deals; focus on portfolio products, bulk transactions, and long-term relationships.",
    },
    1: {
        "title": "Prime / Luxury yield seekers",
        "summary": "High-ticket assets in prime areas; emphasize quality, stability, and access to premium stock.",
    },
    2: {
        "title": "Retail investors",
        "summary": "Smaller tickets, more price-sensitive; recommend education, loyalty programs, and risk-managed products.",
    },
    3: {
        "title": "Emerging market speculators",
        "summary": "Opportunistic in new or fast-developing areas; highlight upside and pipeline, but manage churn risk.",
    },
    4: {
        "title": "Long-term holders",
        "summary": "Stable holdings and low turnover; focus on asset management, refinancing, and cross-sell opportunities.",
    },
    5: {
        "title": "Mixed-use / diversified investors",
        "summary": "Exposure across usage types and areas; offer portfolio analytics and diversification strategies.",
    },
    6: {
        "title": "High-churn opportunists",
        "summary": "In-and-out behavior; target with retention and reactivation offers around key renewal windows.",
    },
    7: {
        "title": "Niche segment",
        "summary": "Smaller, specialized group; investigate in more detail to define a tailored playbook.",
    },
}


def get_segment_playbook(seg_label: int):
    return SEGMENT_PLAYBOOKS.get(
        int(seg_label),
        {
            "title": f"Segment {seg_label}",
            "summary": "Custom playbook to be defined based on segment characteristics.",
        },
    )

tab0, tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
    "Analyst Overview",
    "Investor Segments Overview",
    "Geographic Investment Patterns",
    "Churn Risk Monitor",
    "Market Trends / Explainability",
    "Arabic Location Intelligence",
    "Lifecycle / Cohorts",
    "Scenario Simulator",
])

with tab0:
    st.header("Analyst Overview")
    st.write("High-level snapshot of investors, markets, and churn risk.")

    # Top KPIs
    col_kpi1, col_kpi2, col_kpi3, col_kpi4 = st.columns(4)

    # Total transactions and areas (using Transactions.csv directly)
    trends = load_year_trends()
    if trends is not None and len(trends) > 0:
        total_tx = int(trends["transactions"].sum())
        with col_kpi1:
            st.metric("Total transactions (sample)", f"{total_tx:,}")
    else:
        with col_kpi1:
            st.metric("Total transactions (sample)", "N/A")

    if area_agg is not None and len(area_agg) > 0:
        n_areas = area_agg["area_name_en"].nunique()
        with col_kpi2:
            st.metric("Distinct areas", str(n_areas))
    else:
        with col_kpi2:
            st.metric("Distinct areas", "N/A")

    if cluster_profiles is not None:
        n_segments = len(cluster_profiles)
        with col_kpi3:
            st.metric("Investor segments", str(n_segments))
    else:
        with col_kpi3:
            st.metric("Investor segments", "N/A")

    if metrics.get("churn"):
        churn_m = metrics["churn"]
        lift = churn_m.get("lift_top_decile")
        lift_str = f"{lift:.2f}x" if lift is not None else "N/A"
        with col_kpi4:
            st.metric("Top 10% churn lift", lift_str)
    else:
        with col_kpi4:
            st.metric("Top 10% churn lift", "N/A")

    # Data health snapshot
    st.markdown("### Data health (key fields)")
    if data_quality is not None:
        dq_cols = data_quality.get("columns", {})
        rows = []
        for col_name, info in dq_cols.items():
            rows.append(
                {
                    "column": col_name,
                    "dtype": info.get("dtype", ""),
                    "missing %": round(info.get("missing_pct", 0.0) * 100, 2),
                    "#distinct": info.get("distinct", 0),
                }
            )
        dq_df = pd.DataFrame(rows)
        dq_df = dq_df.sort_values("missing %", ascending=False)
        st.dataframe(dq_df, use_container_width=True)
    else:
        st.info("No data quality report found. Run `python main.py` to generate evaluation/data_quality.json.")

    # Key charts
    st.markdown("### Volume and price over time")
    if trends is not None and len(trends) > 0:
        c1, c2 = st.columns(2)
        with c1:
            horizon = int(trends["year"].max()) + 3
            fc_tx = _forecast_linear(trends, "transactions", horizon)
            if fc_tx is not None:
                df_tx = trends[["year", "transactions"]].copy()
                df_tx["series"] = "Actual"
                fc_tx_plot = fc_tx.copy()
                fc_tx_plot["series"] = "Forecast"
                comb_tx = pd.concat([df_tx, fc_tx_plot], ignore_index=True)
                fig_vol = px.line(
                    comb_tx,
                    x="year",
                    y="transactions",
                    color="series",
                    line_dash="series",
                    markers=True,
                    title="Transactions per year (actual & forecast)",
                )
            else:
                fig_vol = px.line(trends, x="year", y="transactions", markers=True, title="Transactions per year")
            st.plotly_chart(fig_vol, use_container_width=True, key="overview_trend_transactions")
        with c2:
            fc_w = _forecast_linear(trends, "median_worth", horizon)
            if fc_w is not None:
                df_w = trends[["year", "median_worth"]].copy()
                df_w["series"] = "Actual"
                fc_w_plot = fc_w.copy()
                fc_w_plot["series"] = "Forecast"
                comb_w = pd.concat([df_w, fc_w_plot], ignore_index=True)
                fig_worth = px.line(
                    comb_w,
                    x="year",
                    y="median_worth",
                    color="series",
                    line_dash="series",
                    markers=True,
                    title="Median worth per year (AED, actual & forecast)",
                )
            else:
                fig_worth = px.line(trends, x="year", y="median_worth", markers=True, title="Median worth per year (AED)")
            st.plotly_chart(fig_worth, use_container_width=True, key="overview_trend_worth")
    else:
        st.info("Yearly trends unavailable. Ensure `Transactions.csv` is present and run `python main.py`.")

    st.markdown("### Churn risk trend")
    if churn_predictions is not None and len(churn_predictions) > 0 and "year" in churn_predictions.columns:
        cp = churn_predictions.dropna(subset=["year"]).copy()
        cp["year"] = cp["year"].astype(int)
        trend_churn = (
            cp.groupby("year")["churn_prob"]
            .mean()
            .reset_index()
            .sort_values("year")
        )
        fig_churn = px.line(
            trend_churn,
            x="year",
            y="churn_prob",
            markers=True,
            title="Average predicted churn probability per year",
            labels={"churn_prob": "Avg churn probability"},
        )
        st.plotly_chart(fig_churn, use_container_width=True, key="overview_trend_churn")
    else:
        st.info("Churn predictions unavailable. Run `python main.py` to generate evaluation/churn_predictions.csv.")

    st.caption(
        "Use the tabs above for more detail: segments and profiles, geography and time trends, churn risk, "
        "model explainability, Arabic insights, lifecycle cohorts, and a scenario simulator."
    )

with tab1:
    st.header("Investor Segments Overview")
    if not models["kmeans"] and cluster_profiles is None:
        st.warning("No model or cluster data found. Run the training pipeline first: `python main.py`")
    else:
        if cluster_profiles is not None:
            n_segments = len(cluster_profiles)
            st.write(f"Based on transactional analysis, we identify **{n_segments}** segments.")
            if "log_actual_worth" in cluster_profiles.columns:
                vol_df = pd.DataFrame({
                    "Segment": [str(i) for i in range(len(cluster_profiles))],
                    "Avg log worth": cluster_profiles["log_actual_worth"].values,
                })
                fig = px.bar(vol_df, x="Segment", y="Avg log worth", title="Average log(worth) by Segment", color="Segment")
            else:
                vol_df = pd.DataFrame({"Segment": [str(i) for i in range(n_segments)], "Count": [1] * n_segments})
                fig = px.bar(vol_df, x="Segment", y="Count", title="Segments", color="Segment")
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(cluster_profiles, use_container_width=True)
        if metrics.get("segmentation"):
            st.metric("Silhouette Score", f"{metrics['segmentation'].get('silhouette_score', 0):.4f}")
            st.json(metrics["segmentation"])
        if metrics.get("classification"):
            st.metric("Classification Accuracy", f"{metrics['classification'].get('accuracy', 0):.4f}")

        # Segment evolution over time
        if segment_year_trends is not None and len(segment_year_trends) > 0:
            st.markdown("### Segment evolution over time")
            seg_ids = sorted(segment_year_trends["segment"].unique())
            chosen_seg = st.selectbox("Select segment for trend view", seg_ids, key="seg_trend_select")
            # Show a simple persona/playbook for this segment
            playbook = get_segment_playbook(chosen_seg)
            st.markdown(f"**Segment {chosen_seg}: {playbook['title']}**")
            st.caption(playbook["summary"])
            seg_slice = segment_year_trends[segment_year_trends["segment"] == chosen_seg]
            col_s1, col_s2 = st.columns(2)
            with col_s1:
                fig_t = px.line(
                    seg_slice,
                    x="year",
                    y="transactions",
                    markers=True,
                    title=f"Transactions per year – segment {chosen_seg}",
                )
                st.plotly_chart(fig_t, use_container_width=True)
            with col_s2:
                fig_w = px.line(
                    seg_slice,
                    x="year",
                    y="median_worth",
                    markers=True,
                    title=f"Median worth per year – segment {chosen_seg}",
                )
                st.plotly_chart(fig_w, use_container_width=True)
        else:
            st.info("No segment/year trend data found. Run `python main.py` to generate evaluation/segment_year_trends.csv.")

with tab2:
    st.header("Geographic Investment Patterns")
    trends = load_year_trends()
    if area_agg is not None and len(area_agg) > 0:
        st.write("Volume and median worth by area (English).")
        fig = px.bar(area_agg.head(20), x="area_name_en", y="volume", title="Transaction volume by area", color="median_worth")
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(area_agg.head(30), use_container_width=True)
    else:
        st.info("No area aggregates found. Run `python main.py` to generate evaluation/area_aggregates.csv.")

    st.markdown("### Time trends (portfolio-level)")
    if trends is not None and len(trends) > 0:
        col_t1, col_t2 = st.columns(2)
        with col_t1:
            horizon = int(trends["year"].max()) + 3
            fc_tx = _forecast_linear(trends, "transactions", horizon)
            if fc_tx is not None:
                df_tx = trends[["year", "transactions"]].copy()
                df_tx["series"] = "Actual"
                fc_tx_plot = fc_tx.copy()
                fc_tx_plot["series"] = "Forecast"
                comb_tx = pd.concat([df_tx, fc_tx_plot], ignore_index=True)
                fig_vol = px.line(
                    comb_tx,
                    x="year",
                    y="transactions",
                    color="series",
                    line_dash="series",
                    markers=True,
                    title="Transactions per year (actual & forecast)",
                )
            else:
                fig_vol = px.line(trends, x="year", y="transactions", markers=True, title="Transactions per year")
            st.plotly_chart(fig_vol, use_container_width=True, key="geo_trend_transactions")
        with col_t2:
            fc_w = _forecast_linear(trends, "median_worth", horizon)
            if fc_w is not None:
                df_w = trends[["year", "median_worth"]].copy()
                df_w["series"] = "Actual"
                fc_w_plot = fc_w.copy()
                fc_w_plot["series"] = "Forecast"
                comb_w = pd.concat([df_w, fc_w_plot], ignore_index=True)
                fig_worth = px.line(
                    comb_w,
                    x="year",
                    y="median_worth",
                    color="series",
                    line_dash="series",
                    markers=True,
                    title="Median worth per year (AED, actual & forecast)",
                )
            else:
                fig_worth = px.line(trends, x="year", y="median_worth", markers=True, title="Median worth per year (AED)")
            st.plotly_chart(fig_worth, use_container_width=True, key="geo_trend_worth")
        st.dataframe(trends, use_container_width=True)
    else:
        st.info("Could not compute yearly trends. Ensure Transactions.csv is available and correctly formatted.")

    st.caption("For full choropleth mapping, add latitude/longitude or area boundaries to the data pipeline.")

with tab3:
    st.header("Churn Risk Monitor")
    if models["churn"]:
        st.write("Churn model uses a proxy target: transactions before the reference year are considered churned.")
        if metrics.get("churn"):
            churn_metrics = metrics["churn"]
            st.metric("Churn model accuracy", f"{churn_metrics.get('accuracy', 0):.4f}", help="Accuracy on held-out test set")
            if "roc_auc" in churn_metrics:
                st.metric("ROC-AUC", f"{churn_metrics['roc_auc']:.4f}")
            if "lift_top_decile" in churn_metrics:
                st.metric(
                    "Top 10% risk lift",
                    f"{churn_metrics['lift_top_decile']:.2f}x",
                    help="Churn rate in top 10% highest-risk vs baseline cohort",
                )
        if cluster_profiles is not None and "year" in cluster_profiles.columns:
            fig = px.bar(
                x=[str(i) for i in range(len(cluster_profiles))],
                y=cluster_profiles["year"],
                title="Average year by segment (higher = more recent activity)",
                labels={"x": "Segment", "y": "Avg year"},
            )
            st.plotly_chart(fig, use_container_width=True)

        # Churn risk trends over time
        if churn_predictions is not None and len(churn_predictions) > 0:
            st.markdown("### Predicted churn risk over time")
            cp = churn_predictions.copy()
            if "year" in cp.columns:
                cp = cp.dropna(subset=["year"])
                cp["year"] = cp["year"].astype(int)
                seg_options = sorted(cp["segment"].dropna().unique()) if "segment" in cp.columns else []
                seg_label = st.selectbox(
                    "Filter by segment (optional)",
                    options=["All"] + [str(s) for s in seg_options],
                    key="churn_seg_select",
                )
                if seg_label != "All" and "segment" in cp.columns:
                    cp = cp[cp["segment"] == int(seg_label)]
                trend = (
                    cp.groupby("year")["churn_prob"]
                    .mean()
                    .reset_index()
                    .sort_values("year")
                )
                fig_trend = px.line(
                    trend,
                    x="year",
                    y="churn_prob",
                    markers=True,
                    title="Average predicted churn probability per year",
                    labels={"churn_prob": "Avg churn probability"},
                )
                st.plotly_chart(fig_trend, use_container_width=True)
            else:
                st.info("Churn predictions are missing 'year' information.")
    else:
        st.warning("Churn model not found. Run `python main.py` first.")

with tab4:
    st.header("Model Explainability & Training Stats")
    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("Classifier SHAP")
        if os.path.exists("evaluation/plots/shap_summary_rf.png"):
            img = Image.open("evaluation/plots/shap_summary_rf.png")
            st.image(img, caption="Classifier feature importance (SHAP)", use_column_width=True)
        else:
            st.info("SHAP plot for the classifier not generated yet. Run the full pipeline.")
    with col_right:
        st.subheader("Churn SHAP")
        if os.path.exists("evaluation/plots/shap_summary_xgb.png"):
            img = Image.open("evaluation/plots/shap_summary_xgb.png")
            st.image(img, caption="Churn model feature importance (SHAP)", use_column_width=True)
        else:
            st.info("SHAP plot for the churn model not generated yet.")

    cls_report_df, churn_report_df = load_training_reports()
    st.subheader("Training reports (per-class metrics)")
    tab_rep1, tab_rep2 = st.tabs(["Classification report", "Churn report"])
    with tab_rep1:
        if cls_report_df is not None:
            st.dataframe(cls_report_df, use_container_width=True)
            if "f1-score" in cls_report_df.columns:
                f1_df = cls_report_df[cls_report_df.index.notnull()].reset_index().rename(columns={"index": "label"})
                fig = px.bar(f1_df, x="label", y="f1-score", title="F1-score per class (classifier)")
                st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No classification report found. Run `python main.py` to generate it.")
    with tab_rep2:
        if churn_report_df is not None:
            st.dataframe(churn_report_df, use_container_width=True)
            if "f1-score" in churn_report_df.columns:
                f1_df_c = churn_report_df[churn_report_df.index.notnull()].reset_index().rename(columns={"index": "label"})
                fig = px.bar(f1_df_c, x="label", y="f1-score", title="F1-score per class (churn)")
                st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No churn report found. Run `python main.py` to generate it.")

with tab5:
    st.header("Arabic Location Intelligence")
    st.write("Arabic area names provide rich location context. They are encoded and used in segmentation, classification, and churn modelling.")
    arabic_df = load_arabic_areas()
    if arabic_df is not None and len(arabic_df) > 0:
        ar_agg = arabic_df.groupby("area_name_ar").agg(
            count=("actual_worth", "count"),
            median_worth=("actual_worth", "median"),
        ).reset_index()
        ar_agg = ar_agg.sort_values("count", ascending=False).head(25)
        fig = px.bar(ar_agg, x="area_name_ar", y="count", title="Transaction count by Arabic area name", color="median_worth")
        fig.update_xaxes(tickangle=-45)
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(ar_agg, use_container_width=True)

    if segment_arabic_areas is not None and len(segment_arabic_areas) > 0:
        st.subheader("Arabic areas by investor segment")
        seg_ids = sorted(segment_arabic_areas["segment"].unique())
        chosen_seg = st.selectbox("Select segment", [str(s) for s in seg_ids])
        seg_int = int(chosen_seg)
        seg_slice = (
            segment_arabic_areas[segment_arabic_areas["segment"] == seg_int]
            .sort_values("transactions", ascending=False)
            .head(25)
        )
        if len(seg_slice) > 0:
            fig2 = px.bar(
                seg_slice,
                x="area_name_ar",
                y="transactions",
                color="median_worth",
                title=f"Top Arabic areas for segment {seg_int}",
            )
            fig2.update_xaxes(tickangle=-45)
            st.plotly_chart(fig2, use_container_width=True)
            st.dataframe(seg_slice, use_container_width=True)
    else:
        st.info("Load Transactions.csv in the project root to see Arabic area aggregates here (optional).")

with tab6:
    st.header("Lifecycle / Cohorts")
    st.write("Cohort-style view of how transaction activity evolves by the year an area first became active.")
    if area_cohort is not None and len(area_cohort) > 0:
        pivot = (
            area_cohort
            .pivot(index="area_cohort_year", columns="year", values="transactions")
            .fillna(0)
            .sort_index()
        )
        fig = px.imshow(
            pivot,
            aspect="auto",
            labels=dict(x="Activity year", y="Area cohort (first active year)", color="Transactions"),
            title="Area transaction lifecycle by cohort year",
            color_continuous_scale="Blues",
        )
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(
            area_cohort.sort_values(["area_cohort_year", "year"]),
            use_container_width=True,
        )
    else:
        st.info("No cohort data found. Run `python main.py` to generate evaluation/area_cohort_lifecycle.csv.")

with tab7:
    st.header("Scenario Simulator")
    st.write(
        "Simulate a hypothetical transaction and see its predicted investor segment and churn risk. "
        "Run `python main.py` first so models and features are available."
    )

    if not (models["kmeans"] and models["rf"] and models["churn"]):
        st.warning("Models not found. Please run `python main.py` before using the simulator.")
    else:
        with st.form("scenario_form"):
            col1, col2 = st.columns(2)
            with col1:
                area_en = st.text_input("Area (English)", value="Downtown Dubai")
                area_ar = st.text_input("Area (Arabic)", value="وسط مدينة دبي")
                project_ar = st.text_input("Project name (Arabic)", value="")
                building_ar = st.text_input("Building name (Arabic)", value="")
            with col2:
                worth = st.number_input("Actual worth (AED)", min_value=0.0, value=2_000_000.0, step=50_000.0)
                meter_price = st.number_input("Meter sale price (AED/sqm)", min_value=0.0, value=20_000.0, step=500.0)
                buyers = st.number_input("Number of buyers", min_value=1, value=1, step=1)
                sellers = st.number_input("Number of sellers", min_value=1, value=1, step=1)

            col3, col4 = st.columns(2)
            with col3:
                usage_en = st.text_input("Property usage (English)", value="Residential")
                ptype_en = st.text_input("Property type (English)", value="Apartment")
                reg_type_en = st.text_input("Registration type (English)", value="Freehold")
            with col4:
                date_str = st.text_input("Transaction date (DD-MM-YYYY)", value="15-06-2024")
                landmark_ar = st.text_input("Nearest landmark (Arabic)", value="")
                metro_ar = st.text_input("Nearest metro (Arabic)", value="")
                mall_ar = st.text_input("Nearest mall (Arabic)", value="")

            submitted = st.form_submit_button("Simulate")

        if submitted:
            try:
                import pandas as pd

                try:
                    instance_dt = pd.to_datetime(date_str, format="%d-%m-%Y", errors="coerce")
                except Exception:
                    instance_dt = pd.to_datetime(date_str, errors="coerce")

                scenario_df = pd.DataFrame(
                    {
                        "transaction_id": [1],
                        "actual_worth": [worth],
                        "meter_sale_price": [meter_price],
                        "area_name_en": [area_en],
                        "property_usage_en": [usage_en],
                        "property_type_en": [ptype_en],
                        "reg_type_en": [reg_type_en],
                        "no_of_parties_role_1": [sellers],
                        "no_of_parties_role_2": [buyers],
                        "instance_date": [instance_dt],
                        "area_name_ar": [area_ar],
                        "project_name_ar": [project_ar],
                        "building_name_ar": [building_ar],
                        "nearest_landmark_ar": [landmark_ar],
                        "nearest_metro_ar": [metro_ar],
                        "nearest_mall_ar": [mall_ar],
                    }
                )

                # Build engineered features for this single transaction
                feats_scenario = extract_features(scenario_df)

                # 1) Segmentation (K-Means)
                seg_meta = models["kmeans"]
                seg_model = seg_meta.get("model")
                seg_scaler = seg_meta.get("scaler")
                seg_features = seg_meta.get("feature_columns")

                if seg_model is not None and seg_scaler is not None and seg_features is not None:
                    X_seg = feats_scenario.reindex(columns=seg_features, fill_value=0.0)
                    X_seg_scaled = seg_scaler.transform(X_seg.values)
                    seg_label = int(seg_model.predict(X_seg_scaled)[0])
                else:
                    seg_label = None

                # 2) Segment classifier
                rf_meta = models["rf"]
                rf_model = rf_meta.get("model")
                rf_features = rf_meta.get("feature_columns")
                rf_segment = None
                rf_prob = None
                if rf_model is not None and rf_features is not None:
                    X_rf = pd.DataFrame(columns=rf_features, index=[0])
                    X_rf.iloc[0] = 0.0
                    for col in feats_scenario.columns:
                        if col in rf_features:
                            X_rf[col] = feats_scenario[col].iloc[0]
                    rf_segment = int(rf_model.predict(X_rf)[0])
                    if hasattr(rf_model, "predict_proba"):
                        rf_prob = rf_model.predict_proba(X_rf)[0].tolist()

                # 3) Churn prediction
                churn_meta = models["churn"]
                churn_model = churn_meta.get("model")
                churn_features = churn_meta.get("feature_columns")
                churn_prob = None
                if churn_model is not None and churn_features is not None:
                    X_churn = pd.DataFrame(columns=churn_features, index=[0])
                    X_churn.iloc[0] = 0.0
                    for col in feats_scenario.columns:
                        if col in churn_features:
                            X_churn[col] = feats_scenario[col].iloc[0]
                    # Ensure all features are numeric for XGBoost
                    X_churn = X_churn.apply(pd.to_numeric, errors="coerce").fillna(0.0)
                    if hasattr(churn_model, "predict_proba"):
                        churn_prob = float(churn_model.predict_proba(X_churn)[0][1])

                # Display results
                st.subheader("Simulation results")
                col_a, col_b, col_c = st.columns(3)
                with col_a:
                    if seg_label is not None:
                        st.metric("K-Means segment", str(seg_label))
                    else:
                        st.write("K-Means segment: N/A (metadata missing)")
                with col_b:
                    if rf_segment is not None:
                        st.metric("Classifier segment", str(rf_segment))
                    else:
                        st.write("Classifier segment: N/A")
                with col_c:
                    if churn_prob is not None:
                        st.metric("Churn risk (proxy)", f"{churn_prob:.2%}")
                    else:
                        st.write("Churn risk: N/A")

                if rf_prob is not None:
                    st.write("Classifier segment probabilities:", rf_prob)

                # Optional: show how scenario compares to its segment profile
                if seg_label is not None and cluster_profiles is not None:
                    st.subheader("Segment profile comparison")
                    try:
                        prof = cluster_profiles.copy()
                        if "segment" in prof.columns:
                            prof = prof.set_index("segment")
                        if seg_label in prof.index:
                            seg_profile = prof.loc[seg_label]
                            st.write(f"Mean profile for segment {seg_label}:")
                            st.dataframe(seg_profile.to_frame("mean_value"))
                        else:
                            st.info("Segment profile not found in cluster_profiles.csv.")
                    except Exception:
                        st.info("Could not load segment profile for comparison.")

                # Segment playbook for this scenario
                if seg_label is not None:
                    st.subheader("Suggested playbook for this scenario")
                    pb = get_segment_playbook(seg_label)
                    st.markdown(f"**{pb['title']}**")
                    st.write(pb["summary"])

            except Exception as e:
                st.error(f"Could not run simulation: {e}")
