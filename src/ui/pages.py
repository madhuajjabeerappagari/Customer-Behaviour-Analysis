"""Modular Streamlit dashboard pages (Modules 1–9 integrated cleanly)."""

from typing import Dict, Optional

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.analysis import (
    compute_country_revenue,
    compute_customer_behaviour_summary,
    compute_kpis,
    compute_loyalty_metrics,
    compute_monthly_trends,
    compute_order_day_hour_heatmap,
    compute_purchase_frequency_distribution,
    compute_repeat_vs_onetime,
    compute_rfm,
    compute_rfm_segment_summary,
    compute_top_customers,
    compute_top_products,
)
from src.config import (
    CLEANED_PARQUET_PATH,
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    DB_PATH,
    KMEANS_MODEL_PATH,
    MODELS_DIR,
    OUTPUTS_DIR,
    PROJECT_TITLE,
    THEME_COLORS,
    UCI_DATASET_INFO,
)
from src.database import DatabaseManager
from src.logger import get_logger
from src.models import SegmentationResult, run_kmeans_segmentation
from src.preprocessing import (
    CANONICAL_COLUMNS,
    REQUIRED_COLUMNS,
    auto_map_columns,
    clean_transactions,
    load_dataset_from_bytes,
    load_uci_online_retail,
    save_cleaned_dataset,
    validate_mapped_dataframe,
)
from src.recommendations import (
    MarketBasketResult,
    build_item_cf_model,
    get_cross_sell_opportunities,
    get_frequently_purchased_products,
    get_hybrid_recommendations,
    get_personalized_recommendations,
    get_product_recommendations,
    get_similar_products,
    run_market_basket_analysis,
)
from src.reports import (
    dataframe_to_csv_bytes,
    dataframes_to_excel_bytes,
    generate_pdf_report_bytes,
)
from src.ui.charts import (
    plot_association_rules_scatter,
    plot_clusters_3d,
    plot_clusters_pca,
    plot_elbow_curve,
    plot_monthly_revenue_and_orders,
    plot_order_heatmap_matplotlib,
    plot_product_network,
    plot_purchase_frequency,
    plot_repeat_donut,
    plot_rfm_distributions,
    plot_rfm_segments,
    plot_silhouette_curve,
    plot_top_horizontal_bar,
    plot_top_rules_lift,
    plot_yearly_monthly_comparison,
)
from src.ui.styles import (
    render_hero,
    render_kpi_card,
    render_recommendation_card,
)

logger = get_logger("cba.ui")


def _require_active_data(df: Optional[pd.DataFrame]) -> bool:
    """Guard analytical pages when no real dataset is loaded yet."""
    if df is None or df.empty:
        st.info(
            "No validated transaction dataset is currently loaded. "
            "Open **Dataset Management** from the sidebar to upload your CSV/Excel/Parquet file "
            "or load the genuine **UCI Online Retail** dataset."
        )
        return False
    return True


def _clear_analysis_caches() -> None:
    """Reset computed results in session state when the active dataset changes."""
    for key in ["rfm_df", "seg_result", "mba_result", "active_dataset_label"]:
        st.session_state.pop(key, None)


def render_overview_page(
    df: Optional[pd.DataFrame],
    db: DatabaseManager,
    currency: str,
) -> None:
    """Executive overview page with real KPIs, trends, and module readiness."""
    render_hero(
        title=PROJECT_TITLE,
        subtitle=(
            "End-to-end customer analytics, RFM loyalty scoring, K-Means segmentation, "
            "market basket rule mining, and explainable AI-driven product recommendations "
            "powered strictly by genuine transaction records and SQLite storage."
        ),
        badge="Executive Intelligence Platform",
    )

    if df is None or df.empty:
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            render_kpi_card("Active Dataset", "None", "Upload or load UCI data", "navy")
        with c2:
            render_kpi_card("SQLite Records", "0", f"DB: {DB_PATH.name}", "purple")
        with c3:
            render_kpi_card("ML Models Saved", str(len(list(MODELS_DIR.glob("*.joblib")))), "models/", "navy")
        with c4:
            render_kpi_card("Output Reports", str(len(list(OUTPUTS_DIR.glob("*.pdf")))), "outputs/", "purple")

        st.info(
            "Navigate to **Dataset Management** to upload a CSV, Excel, or Parquet file, "
            "or load the genuine **UCI Online Retail Dataset (CC BY 4.0)** with one click."
        )
        with st.expander("Genuine Public Dataset Attribution"):
            st.markdown(f"**{UCI_DATASET_INFO['name']}**")
            st.write(UCI_DATASET_INFO["description"])
            st.caption(f"Citation: {UCI_DATASET_INFO['citation']} | License: {UCI_DATASET_INFO['license']}")
        return

    kpis = compute_kpis(df)
    history = db.get_import_history()
    dataset_label = (
        str(history.iloc[0]["dataset_name"]) if not history.empty else "Loaded Session Dataset"
    )
    st.caption(
        f"Active Dataset: **{dataset_label}** · Date Range: **{kpis['date_min']}** to **{kpis['date_max']}** · "
        f"Line Items: **{kpis['total_line_items']:,}**"
    )

    monthly_df = compute_monthly_trends(df)
    # Real MoM growth indicators (comparing last two complete/observed months)
    rev_growth_str = "Single month"
    cust_growth_str = "Single month"
    if len(monthly_df) >= 2:
        prev_rev = float(monthly_df.iloc[-2]["revenue"])
        last_rev = float(monthly_df.iloc[-1]["revenue"])
        prev_cust = float(monthly_df.iloc[-2]["customers"])
        last_cust = float(monthly_df.iloc[-1]["customers"])
        if prev_rev > 0:
            rev_growth_str = f"MoM: {(last_rev - prev_rev) / prev_rev * 100:+.1f}% vs {monthly_df.iloc[-2]['year_month']}"
        if prev_cust > 0:
            cust_growth_str = f"MoM: {(last_cust - prev_cust) / prev_cust * 100:+.1f}% active custs"

    # Top KPI Grid
    r1 = st.columns(4)
    with r1[0]:
        render_kpi_card("Total Customers", f"{kpis['total_customers']:,}", cust_growth_str, "navy")
    with r1[1]:
        render_kpi_card("Total Transactions", f"{kpis['total_transactions']:,}", "Completed invoices", "purple")
    with r1[2]:
        render_kpi_card("Total Revenue", f"{currency}{kpis['total_revenue']:,.0f}", rev_growth_str, "navy")
    with r1[3]:
        render_kpi_card(
            "Average Order Value",
            f"{currency}{kpis['avg_order_value']:,.2f}",
            f"Freq: {kpis['purchase_frequency']:.2f} orders/cust",
            "purple",
        )

    col_left, col_right = st.columns([1.6, 1], gap="medium")
    with col_left:
        st.plotly_chart(
            plot_monthly_revenue_and_orders(monthly_df, currency=currency),
            width="stretch",
        )
    with col_right:
        repeat_df = compute_repeat_vs_onetime(df)
        st.plotly_chart(
            plot_repeat_donut(repeat_df, "revenue", "Revenue Share: Repeat vs One-Time"),
            width="stretch",
        )

    st.plotly_chart(plot_yearly_monthly_comparison(df, currency=currency), width="stretch")

    # Module Readiness Row
    st.markdown('<div class="section-heading">Analysis Modules Snapshot</div>', unsafe_allow_html=True)
    m_cols = st.columns(4)
    rfm_ready = "rfm_df" in st.session_state and st.session_state["rfm_df"] is not None
    seg_ready = "seg_result" in st.session_state and st.session_state["seg_result"] is not None
    mba_ready = "mba_result" in st.session_state and st.session_state["mba_result"] is not None

    with m_cols[0]:
        render_kpi_card("SQLite Storage", f"{db.get_table_counts().get('transactions', 0):,}", "Validated rows", "navy")
    with m_cols[1]:
        render_kpi_card(
            "RFM Analysis",
            "Ready" if rfm_ready else "Compute",
            f"{st.session_state['rfm_df']['rfm_segment'].nunique()} segments" if rfm_ready else "Open RFM page",
            "purple",
        )
    with m_cols[2]:
        render_kpi_card(
            "K-Means Model",
            f"k = {st.session_state['seg_result'].selected_k}" if seg_ready else "Run",
            f"Silhouette: {st.session_state['seg_result'].silhouette:.3f}" if seg_ready else "Open Segmentation",
            "navy",
        )
    with m_cols[3]:
        render_kpi_card(
            "Basket Rules",
            str(len(st.session_state["mba_result"].rules)) if mba_ready else "Mine",
            "Apriori / FP-Growth" if not mba_ready else f"algo: {st.session_state['mba_result'].algorithm}",
            "purple",
        )


def render_dataset_management_page(db: DatabaseManager, currency: str) -> None:
    """Module 1 & 8: Upload/load genuine datasets, map columns, clean, validate, and persist to SQLite."""
    st.title("🗂️ Dataset Management & SQLite Storage")
    st.caption(
        "Upload CSV, Excel (.xlsx/.xls), or Parquet datasets — or load the genuine UCI Online Retail dataset."
    )

    tab_uci, tab_upload, tab_db = st.tabs(
        ["Genuine Sample Dataset (UCI)", "Upload Your Dataset", "SQLite Database & Audit"]
    )

    with tab_uci:
        st.markdown(
            f"""
            <div class="info-card">
                <h4 style="margin:0 0 0.4rem 0; color:#1E3A8A;">{UCI_DATASET_INFO['name']}</h4>
                <p style="margin:0 0 0.4rem 0; font-size:0.9rem; color:#334155;">
                    {UCI_DATASET_INFO['description']}
                </p>
                <p style="margin:0; font-size:0.82rem; color:#64748B;">
                    <strong>Author:</strong> {UCI_DATASET_INFO['author']} |
                    <strong>License:</strong> {UCI_DATASET_INFO['license']} |
                    <strong>DOI:</strong> <a href="{UCI_DATASET_INFO['doi']}" target="_blank">{UCI_DATASET_INFO['doi']}</a>
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        col_opt1, col_opt2, col_opt3 = st.columns(3)
        remove_dups = col_opt1.checkbox("Remove exact duplicates", value=True, key="uci_dups")
        remove_fees = col_opt2.checkbox("Exclude non-product fee codes (POST, DOT, M, etc.)", value=True, key="uci_fees")
        replace_db = col_opt3.checkbox("Replace existing SQLite dataset", value=False, key="uci_replace")

        local_excel = DATA_RAW_DIR / UCI_DATASET_INFO["local_filename"]
        local_cache = DATA_RAW_DIR / UCI_DATASET_INFO["cached_parquet"]
        if local_cache.exists() or local_excel.exists():
            st.success(
                f"Genuine local dataset detected in `data/raw/` "
                f"(`{local_cache.name if local_cache.exists() else local_excel.name}`)."
            )

        if st.button("Load, Clean & Import Genuine UCI Dataset", type="primary"):
            try:
                with st.spinner("Loading genuine UCI Online Retail dataset (this may take ~15s on first Excel read)..."):
                    raw_df = load_uci_online_retail(download_if_missing=True)
                    mapping = auto_map_columns(list(raw_df.columns))
                    cleaned_df, report = clean_transactions(
                        raw_df,
                        column_mapping=mapping,
                        dataset_name=UCI_DATASET_INFO["name"],
                        remove_non_product_codes=remove_fees,
                        remove_duplicates=remove_dups,
                    )
                    save_cleaned_dataset(cleaned_df)
                    import_result = db.save_transactions(
                        cleaned_df,
                        dataset_name=UCI_DATASET_INFO["name"],
                        source_attribution=UCI_DATASET_INFO["citation"],
                        replace_existing=replace_db,
                    )
                _clear_analysis_caches()
                st.session_state["active_df"] = cleaned_df
                st.session_state["last_cleaning_report"] = report.to_dict()

                if import_result["status"] == "duplicate_skipped":
                    st.warning(import_result["message"])
                else:
                    st.success(import_result["message"])
                st.rerun()
            except Exception as exc:
                logger.exception("UCI dataset load failed")
                st.error(f"Failed to load UCI dataset: {exc}")

    with tab_upload:
        uploaded = st.file_uploader(
            "Choose a transaction dataset file",
            type=["csv", "xlsx", "xls", "parquet"],
            help="Required fields: Invoice/Order ID, Product Description, Quantity, Date, Unit Price, Customer ID.",
        )

        if uploaded is not None:
            try:
                file_bytes = uploaded.getvalue()
                raw_df = load_dataset_from_bytes(file_bytes, uploaded.name)
                st.success(f"Loaded **{uploaded.name}** ({len(raw_df):,} rows × {raw_df.shape[1]} columns).")

                with st.expander("Preview raw data & column types", expanded=False):
                    st.dataframe(raw_df.head(20), width="stretch")
                    dtype_df = pd.DataFrame(
                        {
                            "column": raw_df.columns,
                            "dtype": [str(t) for t in raw_df.dtypes],
                            "missing": [int(raw_df[c].isna().sum()) for c in raw_df.columns],
                            "unique": [int(raw_df[c].nunique()) for c in raw_df.columns],
                        }
                    )
                    st.dataframe(dtype_df, width="stretch")

                st.markdown("#### Column Mapping")
                suggested = auto_map_columns(list(raw_df.columns))
                none_option = "— Not mapped —"
                source_choices = [none_option] + list(raw_df.columns)
                user_mapping: Dict[str, Optional[str]] = {}

                map_cols = st.columns(4)
                for idx, canonical in enumerate(CANONICAL_COLUMNS):
                    label = f"{canonical} *" if canonical in REQUIRED_COLUMNS else canonical
                    default_src = suggested.get(canonical)
                    default_idx = source_choices.index(default_src) if default_src in source_choices else 0
                    chosen = map_cols[idx % 4].selectbox(label, source_choices, index=default_idx, key=f"map_{canonical}")
                    user_mapping[canonical] = None if chosen == none_option else chosen

                c_opt1, c_opt2, c_opt3 = st.columns(3)
                up_dups = c_opt1.checkbox("Remove exact duplicates", value=True, key="up_dups")
                up_fees = c_opt2.checkbox("Exclude non-product fee codes", value=True, key="up_fees")
                up_replace = c_opt3.checkbox("Replace existing SQLite dataset", value=False, key="up_replace")
                attribution = st.text_input("Optional source attribution", value=f"User upload: {uploaded.name}")

                validation_errors = validate_mapped_dataframe(raw_df, user_mapping)
                if validation_errors:
                    for err in validation_errors:
                        st.error(err)
                elif st.button("Validate, Clean & Import to SQLite", type="primary"):
                    with st.spinner("Cleaning transactions and saving to SQLite..."):
                        cleaned_df, report = clean_transactions(
                            raw_df,
                            column_mapping=user_mapping,
                            dataset_name=uploaded.name,
                            remove_non_product_codes=up_fees,
                            remove_duplicates=up_dups,
                        )
                        save_cleaned_dataset(cleaned_df)
                        import_result = db.save_transactions(
                            cleaned_df,
                            dataset_name=uploaded.name,
                            source_attribution=attribution,
                            replace_existing=up_replace,
                        )
                    _clear_analysis_caches()
                    st.session_state["active_df"] = cleaned_df
                    st.session_state["last_cleaning_report"] = report.to_dict()
                    if import_result["status"] == "duplicate_skipped":
                        st.warning(import_result["message"])
                    else:
                        st.success(import_result["message"])
                    st.rerun()
            except Exception as exc:
                logger.exception("Upload processing failed")
                st.error(f"Could not process uploaded file: {exc}")

    # Display cleaning audit trail if available
    rep = st.session_state.get("last_cleaning_report")
    if rep:
        st.divider()
        st.subheader("Last Data Cleaning Audit Report")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Raw Rows", f"{rep['raw_rows']:,}")
        k2.metric("Cleaned Rows", f"{rep['cleaned_rows']:,}")
        k3.metric("Retention Rate", f"{rep['retention_rate']:.1f}%")
        k4.metric("Cleaned Revenue", f"{currency}{rep['total_revenue']:,.2f}")

        audit_df = pd.DataFrame(
            [
                ("Exact duplicates removed", rep["duplicates_removed"]),
                ("Missing customer IDs removed", rep["missing_customer_id_removed"]),
                ("Cancelled invoices removed", rep["cancelled_invoices_removed"]),
                ("Invalid dates removed", rep["invalid_dates_removed"]),
                ("Invalid / non-positive quantities removed", rep["invalid_quantity_removed"]),
                ("Invalid / non-positive unit prices removed", rep["invalid_price_removed"]),
                ("Missing product descriptions removed", rep["missing_description_removed"]),
                ("Non-product fee codes removed", rep["non_product_codes_removed"]),
            ],
            columns=["Cleaning Rule", "Rows Removed"],
        )
        st.dataframe(audit_df, width="stretch", hide_index=True)

    with tab_db:
        counts = db.get_table_counts()
        dc1, dc2, dc3, dc4 = st.columns(4)
        dc1.metric("Dataset Imports", f"{counts.get('dataset_imports', 0):,}")
        dc2.metric("Customers", f"{counts.get('customers', 0):,}")
        dc3.metric("Transactions", f"{counts.get('transactions', 0):,}")
        dc4.metric("Saved Segments", f"{counts.get('customer_segments', 0):,}")
        st.caption(f"SQLite Path: `{DB_PATH}`")

        history = db.get_import_history()
        if not history.empty:
            st.markdown("#### Import History (Duplicate Protection Enabled)")
            st.dataframe(history, width="stretch", hide_index=True)
        else:
            st.info("No dataset imports recorded in SQLite yet.")

        if st.session_state.get("active_df") is not None and not st.session_state["active_df"].empty:
            st.download_button(
                "Download Cleaned Dataset (CSV)",
                data=dataframe_to_csv_bytes(st.session_state["active_df"]),
                file_name="cleaned_transactions.csv",
                mime="text/csv",
            )


def render_customer_analytics_page(df: Optional[pd.DataFrame], currency: str) -> None:
    """Module 2: Deep customer analytics, trends, frequency, product & geographic insights."""
    st.title("📈 Customer Analytics")
    st.caption("Exploratory purchasing behaviour analysis computed directly from validated transactions.")
    if not _require_active_data(df):
        return

    # Optional country filter
    countries = ["All Countries"] + sorted(df["country"].dropna().astype(str).unique().tolist())
    selected_country = st.selectbox("Filter by Country", countries, index=0)
    view_df = df if selected_country == "All Countries" else df.loc[df["country"] == selected_country]

    if view_df.empty:
        st.warning("No transactions match the selected filter.")
        return

    kpis = compute_kpis(view_df)
    r1 = st.columns(4)
    with r1[0]:
        render_kpi_card("Customers", f"{kpis['total_customers']:,}", f"Period: {kpis['date_min']}–{kpis['date_max']}", "navy")
    with r1[1]:
        render_kpi_card("Transactions", f"{kpis['total_transactions']:,}", f"Avg basket: {kpis['avg_basket_size']:.1f} units", "purple")
    with r1[2]:
        render_kpi_card("Total Revenue", f"{currency}{kpis['total_revenue']:,.2f}", f"Rev/Cust: {currency}{kpis['revenue_per_customer']:,.2f}", "navy")
    with r1[3]:
        render_kpi_card("Average Order Value", f"{currency}{kpis['avg_order_value']:,.2f}", f"Median: {currency}{kpis['median_order_value']:,.2f}", "purple")

    monthly_df = compute_monthly_trends(view_df)
    st.plotly_chart(plot_monthly_revenue_and_orders(monthly_df, currency=currency), width="stretch")

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        freq_df = compute_purchase_frequency_distribution(view_df)
        st.plotly_chart(plot_purchase_frequency(freq_df), width="stretch")
    with c2:
        repeat_df = compute_repeat_vs_onetime(view_df)
        st.plotly_chart(plot_repeat_donut(repeat_df, "customers", "Customer Split: Repeat vs One-Time"), width="stretch")

    c3, c4 = st.columns(2, gap="medium")
    with c3:
        top_prod = compute_top_products(view_df, top_n=10)
        st.plotly_chart(
            plot_top_horizontal_bar(top_prod, "description", "revenue", f"Top 10 Products by Revenue ({currency})", THEME_COLORS["purple"]),
            width="stretch",
        )
    with c4:
        country_df = compute_country_revenue(view_df, top_n=10)
        st.plotly_chart(
            plot_top_horizontal_bar(country_df, "country", "revenue", f"Top 10 Countries by Revenue ({currency})", THEME_COLORS["royal_navy"]),
            width="stretch",
        )

    st.markdown("#### Temporal Purchasing Activity")
    pivot_df = compute_order_day_hour_heatmap(view_df)
    hm_fig = plot_order_heatmap_matplotlib(pivot_df)
    st.pyplot(hm_fig, width="stretch")
    plt.close(hm_fig)

    with st.expander("Top 15 Customers by Spend & Behavioural Summary"):
        top_cust = compute_top_customers(view_df, top_n=15)
        st.dataframe(top_cust, width="stretch", hide_index=True)
        behav_df = compute_customer_behaviour_summary(view_df)
        st.download_button(
            "Download Customer Behaviour Summary (CSV)",
            data=dataframe_to_csv_bytes(behav_df),
            file_name="customer_behaviour_summary.csv",
            mime="text/csv",
        )


def render_rfm_page(df: Optional[pd.DataFrame], db: DatabaseManager, currency: str) -> None:
    """Module 3: RFM scoring, loyalty analysis, and rule-based RFM segmentation."""
    st.title("🧮 RFM Analysis & Customer Loyalty")
    st.caption("Recency, Frequency, and Monetary behavioural scoring computed from actual invoice dates.")
    if not _require_active_data(df):
        return

    with st.expander("RFM Parameters", expanded=False):
        n_bins = st.slider("Quantile scoring bins", min_value=3, max_value=5, value=5)
        recompute = st.button("Recompute RFM Scores")

    if recompute or "rfm_df" not in st.session_state or st.session_state["rfm_df"] is None:
        with st.spinner("Computing RFM metrics and loyalty segments..."):
            rfm_df = compute_rfm(df, n_bins=n_bins)
            st.session_state["rfm_df"] = rfm_df
            try:
                db.save_customer_segments(rfm_df)
            except Exception as exc:
                logger.warning("Could not persist RFM segments to SQLite: %s", exc)
    else:
        rfm_df = st.session_state["rfm_df"]

    loyalty = compute_loyalty_metrics(rfm_df)
    seg_summary = compute_rfm_segment_summary(rfm_df)

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Median Recency", f"{rfm_df['recency'].median():.0f} days", f"Mean: {rfm_df['recency'].mean():.1f} days", "navy")
    with k2:
        render_kpi_card("Repeat Buyer Rate", f"{loyalty['repeat_rate_pct']:.1f}%", "Customers with 2+ orders", "purple")
    with k3:
        render_kpi_card("Champions Rev Share", f"{loyalty['champion_rev_pct']:.1f}%", "Top R/F/M cohort", "navy")
    with k4:
        render_kpi_card("Avg Monetary Value", f"{currency}{rfm_df['monetary'].mean():,.2f}", f"Median: {currency}{rfm_df['monetary'].median():,.2f}", "purple")

    st.markdown("#### RFM Metric Distributions")
    dist_fig = plot_rfm_distributions(rfm_df)
    st.pyplot(dist_fig, width="stretch")
    plt.close(dist_fig)

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        st.plotly_chart(plot_rfm_segments(seg_summary, "customers", "Customer Count by RFM Segment"), width="stretch")
    with c2:
        st.plotly_chart(plot_rfm_segments(seg_summary, "total_revenue", f"Total Revenue by RFM Segment ({currency})"), width="stretch")

    st.markdown("#### Loyalty Tier Breakdown (Combined R+F+M Score)")
    st.dataframe(loyalty["tier_summary"], width="stretch", hide_index=True)

    st.markdown("#### RFM Segment Summary Table")
    st.dataframe(seg_summary, width="stretch", hide_index=True)

    st.markdown("#### Explore Customers by Segment")
    seg_options = ["All Segments"] + seg_summary["rfm_segment"].tolist()
    chosen_seg = st.selectbox("Filter RFM Segment", seg_options, index=0)
    filtered = rfm_df if chosen_seg == "All Segments" else rfm_df.loc[rfm_df["rfm_segment"] == chosen_seg]
    st.dataframe(filtered.head(500), width="stretch", hide_index=True)

    st.download_button(
        "Download Full RFM Table (CSV)",
        data=dataframe_to_csv_bytes(rfm_df),
        file_name="rfm_analysis.csv",
        mime="text/csv",
    )


def render_segmentation_page(df: Optional[pd.DataFrame], db: DatabaseManager, currency: str) -> None:
    """Module 4: Scikit-learn K-Means clustering with Elbow, Silhouette, PCA & 3D visuals."""
    st.title("🎯 Customer Segmentation (K-Means Clustering)")
    st.caption("Unsupervised machine learning clustering on standardized RFM features via Scikit-learn.")
    if not _require_active_data(df):
        return

    if "rfm_df" not in st.session_state or st.session_state["rfm_df"] is None:
        st.session_state["rfm_df"] = compute_rfm(df)
    rfm_df = st.session_state["rfm_df"]

    ctrl1, ctrl2, ctrl3, ctrl4 = st.columns([1, 1, 1.2, 1.2])
    k_max = ctrl1.slider("Max k for Elbow/Silhouette", min_value=4, max_value=10, value=8)
    manual_mode = ctrl2.checkbox("Override optimal k", value=False)
    manual_k = ctrl3.slider("Clusters (k)", min_value=2, max_value=k_max, value=4, disabled=not manual_mode)
    log_tx = ctrl4.checkbox("Apply log1p transform", value=True, help="Reduces skewness in Frequency & Monetary values.")

    if st.button("Run K-Means Clustering", type="primary") or "seg_result" not in st.session_state:
        try:
            with st.spinner("Evaluating Elbow inertia, Silhouette scores & fitting K-Means..."):
                seg_res: SegmentationResult = run_kmeans_segmentation(
                    rfm_df=rfm_df,
                    n_clusters=manual_k if manual_mode else None,
                    k_min=2,
                    k_max=k_max,
                    log_transform=log_tx,
                    save_model=True,
                )
                st.session_state["seg_result"] = seg_res
                st.session_state["rfm_df"] = seg_res.clustered_df
                try:
                    db.save_customer_segments(seg_res.clustered_df)
                    db.log_model_run(
                        model_name="Customer Segmentation",
                        model_type="clustering",
                        algorithm="K-Means",
                        metrics={
                            "selected_k": seg_res.selected_k,
                            "optimal_k": seg_res.optimal_k,
                            "silhouette": seg_res.silhouette,
                            "inertia": seg_res.inertia,
                            "pca_var_pct": seg_res.pca_explained_variance_pct,
                        },
                        params={"k_max": k_max, "log_transform": log_tx},
                        data_rows=len(seg_res.clustered_df),
                        artifact_path=str(KMEANS_MODEL_PATH),
                    )
                except Exception as exc:
                    logger.warning("Failed to save cluster assignments to SQLite: %s", exc)
        except Exception as exc:
            logger.exception("K-Means segmentation failed")
            st.error(f"Segmentation failed: {exc}")
            return

    seg_res = st.session_state["seg_result"]

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_kpi_card("Active Clusters (k)", str(seg_res.selected_k), f"Optimal silhouette k={seg_res.optimal_k}", "navy")
    with m2:
        render_kpi_card("Silhouette Score", f"{seg_res.silhouette:.4f}", "Actual fitted metric", "purple")
    with m3:
        render_kpi_card("Inertia (WCSS)", f"{seg_res.inertia:,.1f}", "Lower = tighter clusters", "navy")
    with m4:
        render_kpi_card("PCA Variance", f"{seg_res.pca_explained_variance_pct:.1f}%", f"Saved: {KMEANS_MODEL_PATH.name}", "purple")

    e1, e2 = st.columns(2, gap="medium")
    with e1:
        st.plotly_chart(plot_elbow_curve(seg_res.k_evaluation, seg_res.optimal_k), width="stretch")
    with e2:
        st.plotly_chart(plot_silhouette_curve(seg_res.k_evaluation, seg_res.optimal_k), width="stretch")

    v1, v2 = st.columns(2, gap="medium")
    with v1:
        st.plotly_chart(
            plot_clusters_pca(seg_res.clustered_df, seg_res.pca_explained_variance_pct),
            width="stretch",
        )
    with v2:
        st.plotly_chart(plot_clusters_3d(seg_res.clustered_df), width="stretch")

    st.markdown("#### Cluster Summary & Data-Driven Descriptions")
    st.dataframe(seg_res.cluster_summary, width="stretch", hide_index=True)

    for row in seg_res.cluster_summary.itertuples(index=False):
        cid = int(row.cluster_id)
        desc = seg_res.cluster_descriptions.get(cid, "")
        st.markdown(
            f"""
            <div class="rec-card">
                <p class="rec-title">Cluster {cid}: {row.cluster_label}</p>
                <span class="rec-meta">{int(row.customers):,} customers</span>
                <span class="rec-meta rec-meta-blue">{row.revenue_pct:.1f}% revenue share</span>
                <p class="rec-reason">{desc}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.download_button(
        "Download Clustered Customers (CSV)",
        data=dataframe_to_csv_bytes(seg_res.clustered_df),
        file_name="customer_clusters.csv",
        mime="text/csv",
    )


def render_market_basket_page(df: Optional[pd.DataFrame]) -> None:
    """Module 5: Apriori / FP-Growth Market Basket Analysis and Association Rules."""
    st.title("🛒 Market Basket Analysis (Association Rules)")
    st.caption("Discover genuine product co-purchase patterns using MLxtend Apriori / FP-Growth.")
    if not _require_active_data(df):
        return

    countries = ["All Countries"] + sorted(df["country"].dropna().astype(str).unique().tolist())
    c1, c2, c3, c4 = st.columns(4)
    algo = c1.selectbox("Algorithm", ["apriori", "fpgrowth"], index=0)
    country_filter = c2.selectbox("Basket Scope", countries, index=0)
    min_support = c3.slider("Min Support", min_value=0.005, max_value=0.15, value=0.025, step=0.005, format="%.3f")
    min_conf = c4.slider("Min Confidence", min_value=0.10, max_value=0.90, value=0.30, step=0.05)

    c5, c6, c7 = st.columns(3)
    min_lift = c5.slider("Min Lift", min_value=1.0, max_value=5.0, value=1.2, step=0.1)
    max_products = c6.slider("Top Frequent Products Included", min_value=30, max_value=200, value=100, step=10)
    max_len = c7.slider("Max Itemset Length", min_value=2, max_value=4, value=3)

    if st.button("Run Association Rule Mining", type="primary") or "mba_result" not in st.session_state:
        try:
            with st.spinner(f"Mining frequent itemsets via {algo.upper()}..."):
                mba: MarketBasketResult = run_market_basket_analysis(
                    df=df,
                    algorithm=algo,
                    min_support=min_support,
                    min_confidence=min_conf,
                    min_lift=min_lift,
                    max_products=max_products,
                    country_filter=country_filter,
                    max_len=max_len,
                )
                st.session_state["mba_result"] = mba
        except Exception as exc:
            logger.exception("Market basket mining failed")
            st.error(f"Market basket analysis failed: {exc}")
            return

    mba = st.session_state["mba_result"]
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Baskets Analyzed", f"{mba.n_baskets:,}", f"Multi-item: {mba.n_multi_item_baskets:,}", "navy")
    with k2:
        render_kpi_card("Products Included", f"{mba.n_products_included:,}", f"Algorithm: {mba.algorithm.upper()}", "purple")
    with k3:
        render_kpi_card("Frequent Itemsets", f"{len(mba.frequent_itemsets):,}", f"min_support={mba.min_support:.3f}", "navy")
    with k4:
        render_kpi_card("Association Rules", f"{len(mba.rules):,}", f"conf≥{mba.min_confidence:.2f}, lift≥{mba.min_lift:.1f}", "purple")

    if mba.note:
        st.warning(mba.note)

    if not mba.rules.empty:
        t1, t2 = st.columns(2, gap="medium")
        with t1:
            st.plotly_chart(plot_association_rules_scatter(mba.rules), width="stretch")
        with t2:
            st.plotly_chart(plot_top_rules_lift(mba.rules, top_n=12), width="stretch")

        st.plotly_chart(plot_product_network(mba.rules, max_rules=18), width="stretch")

        st.markdown("#### Association Rules Table")
        display_cols = [
            "antecedents_str",
            "consequents_str",
            "support",
            "confidence",
            "lift",
            "leverage",
            "conviction",
        ]
        st.dataframe(
            mba.rules[[c for c in display_cols if c in mba.rules.columns]],
            width="stretch",
            hide_index=True,
        )
        st.download_button(
            "Download Association Rules (CSV)",
            data=dataframe_to_csv_bytes(mba.rules),
            file_name="association_rules.csv",
            mime="text/csv",
        )

    if not mba.frequent_itemsets.empty:
        with st.expander("View Frequent Itemsets Table"):
            st.dataframe(
                mba.frequent_itemsets.drop(columns=["itemsets"], errors="ignore"),
                width="stretch",
                hide_index=True,
            )


def render_recommendations_page(df: Optional[pd.DataFrame], currency: str) -> None:
    """Module 6: Explainable AI Product Recommendations & Cross-Selling Engine."""
    st.title("✨ AI-Driven Product Recommendations")
    st.caption(
        "Every recommendation is grounded strictly in real transaction history, co-purchase lift, "
        "association rules, and peer-segment adoption — with clear explanations."
    )
    if not _require_active_data(df):
        return

    mba = st.session_state.get("mba_result")
    rules_df = mba.rules if mba is not None else None
    rfm_df = st.session_state.get("rfm_df")

    if rules_df is None or rules_df.empty:
        st.info(
            "Tip: Run **Market Basket Analysis** first to unlock full Apriori association-rule "
            "recommendations. Until then, real invoice co-purchase history is used automatically."
        )

    tab_hybrid, tab_item, tab_cust, tab_cross, tab_pop = st.tabs(
        [
            "Hybrid (Item-CF + Apriori)",
            "Product-Based Rules",
            "Personalized Customer Suggestions",
            "Cross-Selling Opportunities",
            "Frequently Purchased Products",
        ]
    )

    with tab_hybrid:
        if "cf_model" not in st.session_state:
            with st.spinner("Building sparse Item-Based Collaborative Filtering index..."):
                st.session_state["cf_model"] = build_item_cf_model(df, max_products=350, min_buyers=3)
        cf_model = st.session_state["cf_model"]
        st.caption(
            f"Item-CF cosine similarity matrix built over **{cf_model.n_products:,} products × "
            f"{cf_model.n_customers:,} customers** (excludes already-purchased items)."
        )

        h_mode = st.radio(
            "Hybrid Mode",
            ["Similar Products (Item-CF)", "Personalized Hybrid (CF + Apriori)"],
            horizontal=True,
        )
        if h_mode == "Similar Products (Item-CF)":
            sim_item = st.selectbox("Select product for cosine similarity", cf_model.product_names, index=0, key="cf_item")
            sim_n = st.slider("Similar items count", 3, 12, 6, key="cf_sim_n")
            sims = get_similar_products(sim_item, cf_model, top_n=sim_n)
            for s in sims:
                render_recommendation_card(
                    s["product"],
                    s["method"],
                    s["reason"],
                    [f"Similarity: {s['similarity']:.3f}", f"Buyers: {s['buyers']:,}"],
                )
        else:
            hc1, hc2, hc3 = st.columns([1.4, 1, 1])
            cf_custs = (
                df.groupby("customer_id")["invoice_no"]
                .nunique()
                .sort_values(ascending=False)
                .head(300)
                .index.astype(str)
                .tolist()
            )
            sel_c = hc1.selectbox("Select Customer ID", cf_custs, index=0, key="hyb_cust")
            cf_w = hc2.slider("CF Weight", 0.0, 1.0, 0.55, 0.05)
            excl = hc3.checkbox("Exclude already purchased", value=True)
            hyb = get_hybrid_recommendations(
                customer_id=sel_c,
                transactions_df=df,
                cf_model=cf_model,
                rules_df=rules_df,
                top_n=8,
                cf_weight=cf_w,
                rule_weight=round(1.0 - cf_w, 2),
                exclude_purchased=excl,
            )
            if hyb["message"]:
                st.info(hyb["message"])
            for r in hyb["recommendations"]:
                render_recommendation_card(
                    r["product"],
                    r["method"],
                    r["reason"],
                    [f"Hybrid Score: {r['hybrid_score']:.3f}", f"CF Sim: {r['cf_similarity']:.3f}"],
                )

    with tab_item:
        popular_items = (
            df.groupby("description")["invoice_no"]
            .nunique()
            .sort_values(ascending=False)
            .head(200)
            .index.tolist()
        )
        selected_product = st.selectbox("Select a product to find companions", popular_items, index=0)
        top_n = st.slider("Number of recommendations", min_value=3, max_value=12, value=6, key="item_topn")
        recs = get_product_recommendations(selected_product, rules_df=rules_df, transactions_df=df, top_n=top_n)

        if not recs:
            st.warning("No co-purchase relationships found for this item.")
        else:
            for r in recs:
                badges = [
                    f"Confidence: {r['confidence']:.1%}",
                    f"Lift: {r['lift']:.2f}x",
                    f"Support: {r['support']:.2%}",
                ]
                render_recommendation_card(r["product"], r["method"], r["reason"], badges)

    with tab_cust:
        # Offer active customers sorted by order count for convenient real testing.
        top_cust_ids = (
            df.groupby("customer_id")["invoice_no"]
            .nunique()
            .sort_values(ascending=False)
            .head(300)
            .index.astype(str)
            .tolist()
        )
        selected_cust = st.selectbox("Select a real Customer ID", top_cust_ids, index=0)
        cust_topn = st.slider("Recommendations count", min_value=3, max_value=12, value=6, key="cust_topn")

        result = get_personalized_recommendations(
            customer_id=selected_cust,
            transactions_df=df,
            rules_df=rules_df,
            rfm_df=rfm_df,
            top_n=cust_topn,
        )

        hist = result["history_summary"]
        if hist:
            hc1, hc2, hc3, hc4 = st.columns(4)
            hc1.metric("Past Orders", f"{hist['orders']:,}")
            hc2.metric("Unique Products Bought", f"{hist['unique_products']:,}")
            hc3.metric("Total Spend", f"{currency}{hist['total_spend']:,.2f}")
            hc4.metric("Segment", hist["segment"])

        if result["message"]:
            st.warning(result["message"])

        with st.expander("Customer's Top Previously Purchased Products"):
            st.write(", ".join(result["purchased_products"]) or "None")

        for r in result["recommendations"]:
            badges = [f"Score: {r['score']:.2f}"]
            if r.get("confidence") is not None:
                badges.append(f"Rate: {r['confidence']:.1%}")
            if r.get("lift") is not None:
                badges.append(f"Lift: {r['lift']:.2f}x")
            render_recommendation_card(r["product"], r["method"], r["reason"], badges)

    with tab_cross:
        opps = get_cross_sell_opportunities(rules_df, top_n=15)
        if opps.empty:
            st.info("Run **Market Basket Analysis** to generate ranked cross-sell bundle opportunities.")
        else:
            for row in opps.itertuples(index=False):
                render_recommendation_card(
                    product=f"{row.antecedents_str}  →  {row.consequents_str}",
                    method="Cross-Sell Bundle",
                    reason=row.explanation,
                    badges=[
                        f"Bundle Score: {row.bundle_score:.3f}",
                        f"Lift: {row.lift:.2f}x",
                        f"Conf: {row.confidence:.1%}",
                    ],
                )

    with tab_pop:
        freq_prods = get_frequently_purchased_products(df, top_n=15)
        st.plotly_chart(
            plot_top_horizontal_bar(freq_prods.head(10), "description", "orders", "Most Frequently Ordered Products", THEME_COLORS["royal_navy"]),
            width="stretch",
        )
        st.dataframe(freq_prods, width="stretch", hide_index=True)


def render_reports_page(
    df: Optional[pd.DataFrame],
    db: DatabaseManager,
    currency: str,
    on_export=None,
) -> None:
    """Module 9: Export downloadable CSV, Excel, and PDF reports directly from verified outputs."""
    st.title("📄 Reports & Data Exports")
    st.caption("Generate downloadable CSV and PDF reports directly from verified analysis outputs.")
    if not _require_active_data(df):
        return

    kpis = compute_kpis(df)
    monthly_df = compute_monthly_trends(df)
    rfm_df = st.session_state.get("rfm_df")
    rfm_summary = compute_rfm_segment_summary(rfm_df) if rfm_df is not None else None
    seg_res: Optional[SegmentationResult] = st.session_state.get("seg_result")
    mba_res: Optional[MarketBasketResult] = st.session_state.get("mba_result")

    history = db.get_import_history()
    dataset_name = str(history.iloc[0]["dataset_name"]) if not history.empty else "Active Dataset"
    attribution = str(history.iloc[0]["source_attribution"]) if not history.empty else ""

    st.markdown("#### Executive PDF Report")
    include_auto_compute = st.checkbox(
        "Auto-compute missing RFM/K-Means sections before PDF generation",
        value=True,
    )
    save_local_copy = st.checkbox(f"Also save copy to `{OUTPUTS_DIR.name}/` folder", value=True)

    if st.button("Generate Executive PDF Report", type="primary"):
        try:
            with st.spinner("Rendering Matplotlib charts and assembling PDF report..."):
                local_rfm = rfm_df
                local_rfm_sum = rfm_summary
                local_seg = seg_res

                if include_auto_compute and local_rfm is None:
                    local_rfm = compute_rfm(df)
                    local_rfm_sum = compute_rfm_segment_summary(local_rfm)
                    st.session_state["rfm_df"] = local_rfm

                if include_auto_compute and local_seg is None and local_rfm is not None:
                    local_seg = run_kmeans_segmentation(local_rfm, save_model=True)
                    st.session_state["seg_result"] = local_seg

                pdf_bytes = generate_pdf_report_bytes(
                    kpis=kpis,
                    monthly_df=monthly_df,
                    rfm_summary_df=local_rfm_sum,
                    cluster_summary_df=local_seg.cluster_summary if local_seg else None,
                    cluster_descriptions=local_seg.cluster_descriptions if local_seg else None,
                    rules_df=mba_res.rules if mba_res else None,
                    dataset_name=dataset_name,
                    source_attribution=attribution,
                    currency_symbol=currency,
                    save_to_outputs=save_local_copy,
                )
                st.session_state["latest_pdf_bytes"] = pdf_bytes
                if callable(on_export):
                    on_export("PDF", "customer_behaviour_executive_report.pdf")
            st.success(f"PDF report generated ({len(pdf_bytes):,} bytes).")
        except Exception as exc:
            logger.exception("PDF report generation failed")
            st.error(f"PDF generation failed: {exc}")

    if "latest_pdf_bytes" in st.session_state:
        st.download_button(
            "Download Executive PDF Report",
            data=st.session_state["latest_pdf_bytes"],
            file_name="customer_behaviour_executive_report.pdf",
            mime="application/pdf",
        )

    st.divider()
    st.markdown("#### Multi-Sheet Excel Workbook Export (.xlsx)")
    excel_sheets = {
        "KPI_Summary": pd.DataFrame([kpis]),
        "Monthly_Trends": monthly_df,
    }
    if rfm_df is not None:
        excel_sheets["RFM_Segments"] = rfm_df
    if seg_res is not None:
        excel_sheets["KMeans_Summary"] = seg_res.cluster_summary
    if st.session_state.get("clv_result") is not None:
        excel_sheets["CLV_Predictions"] = st.session_state["clv_result"].predictions_df.head(5000)
    if st.session_state.get("churn_result") is not None:
        excel_sheets["Churn_Risk"] = st.session_state["churn_result"].predictions_df.head(5000)
    if mba_res is not None and not mba_res.rules.empty:
        excel_sheets["Association_Rules"] = mba_res.rules
    st.download_button(
        "Download Full Analytics Workbook (Excel .xlsx)",
        data=dataframes_to_excel_bytes(excel_sheets),
        file_name="customer_intelligence_workbook.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        type="primary",
    )

    st.divider()
    st.markdown("#### CSV Data Exports")
    e1, e2, e3 = st.columns(3)
    with e1:
        st.download_button(
            "Cleaned Transactions (CSV)",
            data=dataframe_to_csv_bytes(df),
            file_name="cleaned_transactions.csv",
            mime="text/csv",
            width="stretch",
        )
        st.download_button(
            "Monthly Trends (CSV)",
            data=dataframe_to_csv_bytes(monthly_df),
            file_name="monthly_trends.csv",
            mime="text/csv",
            width="stretch",
        )
    with e2:
        if rfm_df is not None:
            st.download_button(
                "RFM Scores & Segments (CSV)",
                data=dataframe_to_csv_bytes(rfm_df),
                file_name="rfm_segments.csv",
                mime="text/csv",
                width="stretch",
            )
        else:
            st.caption("Compute RFM Analysis to enable RFM CSV export.")
        if seg_res is not None:
            st.download_button(
                "K-Means Cluster Summary (CSV)",
                data=dataframe_to_csv_bytes(seg_res.cluster_summary),
                file_name="kmeans_cluster_summary.csv",
                mime="text/csv",
                width="stretch",
            )
        else:
            st.caption("Run K-Means Segmentation to enable cluster export.")
    with e3:
        if mba_res is not None and not mba_res.rules.empty:
            st.download_button(
                "Association Rules (CSV)",
                data=dataframe_to_csv_bytes(mba_res.rules),
                file_name="association_rules.csv",
                mime="text/csv",
                width="stretch",
            )
            st.download_button(
                "Frequent Itemsets (CSV)",
                data=dataframe_to_csv_bytes(mba_res.frequent_itemsets),
                file_name="frequent_itemsets.csv",
                mime="text/csv",
                width="stretch",
            )
        else:
            st.caption("Run Market Basket Analysis to enable rules CSV export.")

    st.divider()
    with st.expander("Workspace Paths & Dataset Source Attribution"):
        st.write(f"- Raw data: `{DATA_RAW_DIR}`")
        st.write(f"- Processed data: `{DATA_PROCESSED_DIR}` (`{CLEANED_PARQUET_PATH.name}`)")
        st.write(f"- SQLite DB: `{DB_PATH}`")
        st.write(f"- Saved models: `{MODELS_DIR}`")
        st.write(f"- Reports output: `{OUTPUTS_DIR}`")
        st.caption(f"Built-in genuine dataset citation: {UCI_DATASET_INFO['citation']}")
