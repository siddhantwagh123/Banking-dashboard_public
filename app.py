import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

# Resolve data directory relative to app.py so the dashboard runs anywhere
DATA_DIR = Path(__file__).resolve().parent / "data"

st.set_page_config(
    page_title="Bank Customer Segmentation & Deposit Propensity",
    layout="wide",
)


@st.cache_data
def load_csv(filename: str) -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / filename)


@st.cache_data
def load_recommendations() -> dict:
    with open(DATA_DIR / "recommendations.json", "r", encoding="utf-8") as f:
        return json.load(f)


# Load all dashboard datasets once
segment_summary = load_csv("segment_summary.csv")
target_list_path = DATA_DIR / "target_list.csv"
target_list = load_csv("target_list.csv") if target_list_path.exists() else None
model_comparison = load_csv("model_comparison.csv")
gains_table = load_csv("gains_table.csv")
ablation = load_csv("ablation.csv")
recommendations = load_recommendations()
feature_importance_path = DATA_DIR / "feature_importance.png"

# Sidebar navigation
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Go to",
    [
        "Overview",
        "Segments",
        "Recommendations",
        "Model results",
        "Target list",
    ],
)
st.sidebar.markdown("---")
st.sidebar.caption(
    "Santander Product Recommendation | January 2015 snapshot | "
    "293,423 customers | Real bank products only"
)

# ---------------------------------------------------------------------------
# Page 1: Overview
# ---------------------------------------------------------------------------
if page == "Overview":
    st.title("Bank Customer Segmentation & Deposit Propensity")
    st.markdown(
        "**Project goal:** Group retail banking customers into clear behavioral segments, "
        "identify which real bank products each segment tends to hold, rank customers most "
        "likely to look like current term-deposit holders, and propose practical, evidence-backed "
        "scheme recommendations per segment."
    )
    st.markdown(
        "**Data source:** Santander Product Recommendation dataset (Kaggle), one month "
        "(**January 2015** snapshot), using a cleaned unbiased random sample of **293,423 customers** "
        "(split 80/20 into 234,738 train and 58,685 held-out test customers for modelling)."
    )

    total_customers = int(segment_summary["customers"].sum())
    weighted_deposit_rate = (
        (segment_summary["customers"] * segment_summary["deposit_rate_all_pct"]).sum()
        / total_customers
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Customers", f"{total_customers:,}")
    c2.metric("Customer Segments", f"{len(segment_summary)}")
    c3.metric("Deposit Rate (All)", f"{weighted_deposit_rate:.2f}%")
    look_alike_count = (
        len(target_list)
        if target_list is not None
        else int(segment_summary["look_alike_prospects"].sum())
    )
    c4.metric("Look-Alike Prospects (Test)", f"{look_alike_count:,}")

    st.info(
        "**Product scope note:** Gold loan, IPO, and insurance are **not** in the dataset "
        "and are **not** part of any finding, segment, model, or recommendation shown here."
    )

    st.warning(
        "**Honest limits**\n"
        "- **One month only:** All analysis uses a single January 2015 snapshot, so it captures "
        "product holdings at one point in time rather than future conversions.\n"
        "- **Scores are rankings, not probabilities:** Models use class-imbalance reweighting, so "
        "LightGBM scores order customers well but should not be read as calibrated conversion chances.\n"
        "- **Look-alikes are prospects, not promises:** Non-depositors scoring in the top 10% "
        "resemble current depositors statistically, which helps prioritize outreach but does not "
        "guarantee uptake.\n"
        "- **Segments are partly built from deposit flags:** The deposit-family indicator was "
        "used in customer clustering for profiling; however, all segment labels and all target "
        "deposit columns were strictly excluded from the propensity models."
    )

# ---------------------------------------------------------------------------
# Page 2: Segments
# ---------------------------------------------------------------------------
elif page == "Segments":
    st.title("Customer Segments (k = 6)")
    st.markdown(
        "Six balanced customer segments built with KMeans using real demographic, tenure, "
        "income, product-count, and product-family features."
    )

    display_summary = segment_summary.rename(
        columns={
            "segment_v2": "ID",
            "segment_v2_name": "Segment",
            "customers": "Customers",
            "share_pct": "Share (%)",
            "avg_age": "Avg Age",
            "share_65_plus_pct": "Aged 65+ (%)",
            "median_income": "Median Income",
            "avg_tenure_months": "Avg Tenure (mo)",
            "avg_products": "Avg Products",
            "deposit_rate_all_pct": "Deposit Rate All (%)",
            "test_customers": "Test Customers",
            "test_deposit_rate_pct": "Test Deposit Rate (%)",
            "top10_count": "In Top 10%",
            "share_of_seg_test_in_top10_pct": "Seg Test in Top 10% (%)",
            "look_alike_prospects": "Look-Alike Prospects",
            "top_3_products_by_lift": "Top 3 Products by Lift",
        }
    )
    st.dataframe(display_summary, hide_index=True)

    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Segment Sizes (All Customers)")
        plot_df = segment_summary.sort_values("customers", ascending=True)
        fig, ax = plt.subplots(figsize=(7, 4.2))
        bars = ax.barh(plot_df["segment_v2_name"], plot_df["customers"], color="#1f4e78")
        ax.set_xlabel("Number of Customers")
        ax.set_xlim(0, plot_df["customers"].max() * 1.24)
        for bar, cnt, pct in zip(bars, plot_df["customers"], plot_df["share_pct"]):
            ax.text(
                bar.get_width() + plot_df["customers"].max() * 0.015,
                bar.get_y() + bar.get_height() / 2,
                f"{cnt:,} ({pct:.1f}%)",
                va="center",
                fontsize=8.5,
            )
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col_right:
        st.subheader("Deposit Rate by Segment (All Customers)")
        plot_df = segment_summary.sort_values("deposit_rate_all_pct", ascending=True)
        fig, ax = plt.subplots(figsize=(7, 4.2))
        bars = ax.barh(
            plot_df["segment_v2_name"],
            plot_df["deposit_rate_all_pct"],
            color="#d97706",
        )
        ax.set_xlabel("Deposit Rate (%)")
        ax.set_xlim(0, plot_df["deposit_rate_all_pct"].max() * 1.22)
        for bar, rate in zip(bars, plot_df["deposit_rate_all_pct"]):
            ax.text(
                bar.get_width() + plot_df["deposit_rate_all_pct"].max() * 0.015,
                bar.get_y() + bar.get_height() / 2,
                f"{rate:.2f}%",
                va="center",
                fontsize=8.5,
            )
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

# ---------------------------------------------------------------------------
# Page 3: Recommendations
# ---------------------------------------------------------------------------
elif page == "Recommendations":
    st.title("Segment Scheme Recommendations")
    segment_names = segment_summary.sort_values(
        "look_alike_prospects", ascending=False
    )["segment_v2_name"].tolist()
    selected_seg = st.selectbox("Choose a customer segment", segment_names)

    seg_row = segment_summary[segment_summary["segment_v2_name"] == selected_seg].iloc[0]
    rec = recommendations[selected_seg]

    c1, c2, c3 = st.columns(3)
    c1.metric("Customers", f"{int(seg_row['customers']):,}")
    c2.metric("Deposit Rate (All Customers)", f"{seg_row['deposit_rate_all_pct']:.2f}%")
    c3.metric("Look-Alike Prospects (Test)", f"{int(seg_row['look_alike_prospects']):,}")

    st.markdown("### Recommended Scheme")
    st.success(rec["scheme"])

    st.markdown("### Supporting Evidence")
    st.write(rec["evidence"])

    st.markdown("### Caveat")
    st.warning(rec["caveat"])

# ---------------------------------------------------------------------------
# Page 4: Model results
# ---------------------------------------------------------------------------
elif page == "Model results":
    st.title("Deposit Propensity Model Results")
    st.markdown(
        "Evaluated on the held-out test set (**58,685 customers**, 6.28% deposit rate) "
        "using 31 leakage-free features (no target deposit columns, no segment labels, "
        "no customer IDs)."
    )

    st.subheader("1. Model Comparison")
    model_display = model_comparison.rename(
        columns={
            "model": "Model",
            "roc_auc": "ROC AUC",
            "pr_auc": "PR AUC",
            "precision_05": "Precision (0.5)",
            "recall_05": "Recall (0.5)",
            "f1_05": "F1 (0.5)",
            "top_decile_lift": "Top-Decile Lift (x)",
        }
    )
    st.dataframe(model_display, hide_index=True)
    st.caption(
        "LightGBM beats both Logistic Regression and Random Forest across ranking metrics "
        "(ROC AUC 0.9251, PR AUC 0.5464, and 6.29x top-decile lift)."
    )

    st.subheader("2. Cumulative Gains Chart (LightGBM)")
    x_pts = [0] + gains_table["top_pct"].tolist() + [100]
    y_pts = [0] + gains_table["share_captured_pct"].tolist() + [100]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.plot(x_pts, y_pts, marker="o", linewidth=2.2, color="#1f4e78", label="LightGBM")
    ax.plot([0, 100], [0, 100], linestyle="--", color="gray", label="Random selection")
    for _, row in gains_table.iterrows():
        ax.annotate(
            f"{row['share_captured_pct']:.1f}% ({row['lift']:.2f}x)",
            (row["top_pct"], row["share_captured_pct"]),
            textcoords="offset points",
            xytext=(6, -12),
            fontsize=8,
        )
    ax.set_xlabel("Top % of Customers Contacted (Ranked by Score)")
    ax.set_ylabel("Cumulative % of All Depositors Captured")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 105)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.caption(
        "Contacting just the top 10% of customers by LightGBM score captures 62.9% of all "
        "depositors, and the top 20% captures 82.4% — over four times better than random targeting."
    )

    st.subheader("3. Feature Ablation (LightGBM)")
    abl_display = ablation.rename(
        columns={
            "variant": "Model Variant",
            "dropped_feature": "Dropped Feature",
            "roc_auc": "ROC AUC",
            "pr_auc": "PR AUC",
            "top_decile_lift": "Top-Decile Lift (x)",
            "d_roc_auc": "ROC AUC Change",
            "d_pr_auc": "PR AUC Change",
            "d_lift": "Lift Change (x)",
        }
    )
    st.dataframe(abl_display, hide_index=True)
    st.caption(
        "Customer tier (segmento) carries the largest unique signal — removing it drops ROC AUC "
        "to 0.8994 — while tiprel_1mes is mostly substitutable and canal_entrada adds almost nothing."
    )

    st.subheader("4. Feature Importance (LightGBM Split Gain)")
    st.image(str(feature_importance_path), caption="LightGBM split-gain feature importance")
    st.caption(
        "Split gain puts tiprel_1mes, canal_entrada, and segmento at the top, showing which "
        "features the trees split on most often even when other features can substitute for them."
    )

# ---------------------------------------------------------------------------
# Page 5: Target list
# ---------------------------------------------------------------------------
elif page == "Target list":
    st.title("Look-Alike Prospect Target List")
    if target_list is None:
        st.info(
            "The customer-level target list is not published because it comes from "
            "competition data and can be regenerated from the notebook."
        )
    else:
        st.info(
            "This list covers **held-out test customers only** (non-depositors inside the global "
            "top 10% by LightGBM score). **Rank 1 means the highest predicted score.**"
        )

        all_segments = sorted(target_list["segment_v2_name"].unique().tolist())
        min_possible = float(target_list["score_lgb"].min())
        max_possible = float(target_list["score_lgb"].max())

        f1, f2 = st.columns([2, 1])
        with f1:
            chosen_segments = st.multiselect(
                "Filter by segment",
                options=all_segments,
                default=all_segments,
            )
        with f2:
            min_score = st.slider(
                "Minimum LightGBM score",
                min_value=round(min_possible, 4),
                max_value=round(max_possible, 4),
                value=round(min_possible, 4),
                step=0.005,
                format="%.4f",
            )

        filtered = target_list[
            target_list["segment_v2_name"].isin(chosen_segments)
            & (target_list["score_lgb"] >= min_score)
        ].sort_values("rank", ascending=True)

        st.metric("Matching Prospects", f"{len(filtered):,} of {len(target_list):,}")
        st.dataframe(filtered, hide_index=True)

        csv_bytes = filtered.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download filtered target list (CSV)",
            data=csv_bytes,
            file_name="filtered_target_list.csv",
            mime="text/csv",
        )
