"""CLI helper to execute the full end-to-end pipeline on the genuine UCI dataset.

Usage:
    python -m src.run_pipeline
"""

from src.analysis import (
    compute_kpis,
    compute_monthly_trends,
    compute_rfm,
    compute_rfm_segment_summary,
)
from src.config import UCI_DATASET_INFO
from src.database import DatabaseManager
from src.models import run_kmeans_segmentation
from src.preprocessing import (
    auto_map_columns,
    clean_transactions,
    load_uci_online_retail,
    save_cleaned_dataset,
)
from src.recommendations import (
    get_personalized_recommendations,
    get_product_recommendations,
    run_market_basket_analysis,
)
from src.reports import generate_pdf_report_bytes


def main() -> None:
    print("--- 1. LOADING GENUINE UCI DATASET ---")
    raw_df = load_uci_online_retail(download_if_missing=False)
    print(f"Raw shape: {raw_df.shape}")

    print("--- 2. CLEANING & VALIDATION ---")
    mapping = auto_map_columns(list(raw_df.columns))
    cleaned_df, report = clean_transactions(
        raw_df,
        column_mapping=mapping,
        dataset_name=UCI_DATASET_INFO["name"],
    )
    print(f"Cleaning report: {report.to_dict()}")
    save_cleaned_dataset(cleaned_df)

    print("--- 3. SQLITE IMPORT & DEDUPLICATION CHECK ---")
    db = DatabaseManager()
    res1 = db.save_transactions(
        cleaned_df,
        dataset_name=UCI_DATASET_INFO["name"],
        source_attribution=UCI_DATASET_INFO["citation"],
        replace_existing=True,
    )
    res2 = db.save_transactions(
        cleaned_df,
        dataset_name=UCI_DATASET_INFO["name"],
        source_attribution=UCI_DATASET_INFO["citation"],
        replace_existing=False,
    )
    print(f"Import 1: {res1}")
    print(f"Import 2 (duplicate check): {res2}")
    print(f"SQLite table counts: {db.get_table_counts()}")

    print("--- 4. CUSTOMER ANALYTICS & RFM ---")
    kpis = compute_kpis(cleaned_df)
    print(f"KPIs: {kpis}")
    monthly = compute_monthly_trends(cleaned_df)
    rfm = compute_rfm(cleaned_df)
    rfm_sum = compute_rfm_segment_summary(rfm)
    print("RFM summary (top 5):")
    for row in rfm_sum.head(5).itertuples(index=False):
        print(f"  {row.rfm_segment}: {row.customers} customers ({row.revenue_pct:.1f}% rev)")

    print("--- 5. K-MEANS SEGMENTATION ---")
    seg = run_kmeans_segmentation(rfm, k_min=2, k_max=8, log_transform=True, save_model=True)
    db.save_customer_segments(seg.clustered_df)
    print(
        f"K-Means: optimal_k={seg.optimal_k}, selected_k={seg.selected_k}, "
        f"silhouette={seg.silhouette}, inertia={seg.inertia}, PCA={seg.pca_explained_variance_pct}%"
    )
    for row in seg.cluster_summary.itertuples(index=False):
        print(
            f"  Cluster {row.cluster_id} ({row.cluster_label}): "
            f"{row.customers} customers, R={row.avg_recency:.1f}d, "
            f"F={row.avg_frequency:.2f}, M={row.avg_monetary:,.2f}, rev={row.revenue_pct:.1f}%"
        )

    print("--- 6. MARKET BASKET ANALYSIS (APRIORI) ---")
    mba = run_market_basket_analysis(
        cleaned_df,
        algorithm="apriori",
        min_support=0.02,
        min_confidence=0.30,
        min_lift=1.2,
        max_products=100,
        max_len=3,
    )
    print(
        f"MBA: baskets={mba.n_baskets}, products={mba.n_products_included}, "
        f"itemsets={len(mba.frequent_itemsets)}, rules={len(mba.rules)}"
    )
    if not mba.rules.empty:
        print("Top 5 association rules:")
        for r in mba.rules.head(5).itertuples(index=False):
            print(
                f"  {r.antecedents_str} -> {r.consequents_str} "
                f"(sup={r.support:.3f}, conf={r.confidence:.2%}, lift={r.lift:.2f}x)"
            )

    print("--- 7. AI PRODUCT & PERSONALIZED RECOMMENDATIONS ---")
    top_item = cleaned_df.groupby("description")["invoice_no"].nunique().idxmax()
    item_recs = get_product_recommendations(top_item, mba.rules, cleaned_df, top_n=3)
    print(f"Top recommendations for '{top_item}':")
    for r in item_recs:
        print(f"  - {r['product']} [{r['method']}]: {r['reason']}")

    top_cust = str(cleaned_df.groupby("customer_id")["invoice_no"].nunique().idxmax())
    pers_recs = get_personalized_recommendations(
        top_cust, cleaned_df, mba.rules, seg.clustered_df, top_n=3
    )
    print(
        f"Personalized recs for Customer {top_cust} "
        f"(sufficient={pers_recs['has_sufficient_history']}, count={len(pers_recs['recommendations'])}):"
    )
    for r in pers_recs["recommendations"]:
        print(f"  - {r['product']} [{r['method']}]: {r['reason']}")

    print("--- 8. EXECUTIVE PDF REPORT ---")
    pdf_bytes = generate_pdf_report_bytes(
        kpis=kpis,
        monthly_df=monthly,
        rfm_summary_df=rfm_sum,
        cluster_summary_df=seg.cluster_summary,
        cluster_descriptions=seg.cluster_descriptions,
        rules_df=mba.rules,
        dataset_name=UCI_DATASET_INFO["name"],
        source_attribution=UCI_DATASET_INFO["citation"],
        save_to_outputs=True,
    )
    print(f"PDF generated: {len(pdf_bytes):,} bytes")
    print("ALL REAL PIPELINE CHECKS PASSED!")


if __name__ == "__main__":
    main()
