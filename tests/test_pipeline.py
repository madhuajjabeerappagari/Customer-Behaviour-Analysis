"""Comprehensive unit & integration test suite (Module 10).

Tests every core module deterministically using small, transparent retail fixtures
and verifies error handling, deduplication, RFM math, K-Means clustering, Apriori
association rules, recommendation explanations, CSV/PDF reports, and SQLite CRUD.
"""

from io import BytesIO
from pathlib import Path
import pandas as pd
import pytest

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
from src.database import DatabaseManager
from src.models import load_segmentation_artifact, run_kmeans_segmentation
from src.preprocessing import (
    auto_map_columns,
    clean_transactions,
    load_dataset_from_bytes,
    validate_mapped_dataframe,
)
from src.recommendations import (
    get_cross_sell_opportunities,
    get_frequently_purchased_products,
    get_personalized_recommendations,
    get_product_recommendations,
    run_market_basket_analysis,
)
from src.reports import dataframe_to_csv_bytes, generate_pdf_report_bytes


@pytest.fixture()
def sample_raw_df() -> pd.DataFrame:
    """Controlled fixture containing valid orders, duplicates, cancellations, and invalid rows."""
    rows = [
        # Customer C1: 3 frequent high-value orders buying Coffee + Mug + Tea
        ("INV001", "P1", "COFFEE BEANS", 2, "2025-01-05 10:00:00", 12.0, 10001.0, "United Kingdom"),
        ("INV001", "P2", "CERAMIC MUG", 2, "2025-01-05 10:00:00", 8.0, 10001.0, "United Kingdom"),
        ("INV001", "P3", "GREEN TEA", 1, "2025-01-05 10:00:00", 6.0, 10001.0, "United Kingdom"),
        # Exact duplicate of first row (should be dropped)
        ("INV001", "P1", "COFFEE BEANS", 2, "2025-01-05 10:00:00", 12.0, 10001.0, "United Kingdom"),
        ("INV002", "P1", "COFFEE BEANS", 3, "2025-02-10 11:30:00", 12.0, 10001.0, "United Kingdom"),
        ("INV002", "P2", "CERAMIC MUG", 1, "2025-02-10 11:30:00", 8.0, 10001.0, "United Kingdom"),
        ("INV003", "P1", "COFFEE BEANS", 4, "2025-03-18 14:00:00", 12.0, 10001.0, "United Kingdom"),
        ("INV003", "P4", "FRENCH PRESS", 1, "2025-03-18 14:00:00", 28.0, 10001.0, "United Kingdom"),
        # Customer C2: 2 orders buying Coffee + Mug
        ("INV004", "P1", "COFFEE BEANS", 1, "2025-01-12 09:15:00", 12.0, 10002.0, "France"),
        ("INV004", "P2", "CERAMIC MUG", 1, "2025-01-12 09:15:00", 8.0, 10002.0, "France"),
        ("INV005", "P1", "COFFEE BEANS", 2, "2025-03-10 16:45:00", 12.0, 10002.0, "France"),
        ("INV005", "P2", "CERAMIC MUG", 2, "2025-03-10 16:45:00", 8.0, 10002.0, "France"),
        # Customer C3: 1 order buying Tea + Kettle
        ("INV006", "P3", "GREEN TEA", 2, "2025-01-20 12:00:00", 6.0, 10003.0, "Germany"),
        ("INV006", "P5", "TEA KETTLE", 1, "2025-01-20 12:00:00", 35.0, 10003.0, "Germany"),
        # Customer C4: 1 order buying Coffee + Mug + Sugar
        ("INV007", "P1", "COFFEE BEANS", 1, "2025-02-22 15:20:00", 12.0, 10004.0, "United Kingdom"),
        ("INV007", "P2", "CERAMIC MUG", 1, "2025-02-22 15:20:00", 8.0, 10004.0, "United Kingdom"),
        ("INV007", "P6", "ORGANIC SUGAR", 2, "2025-02-22 15:20:00", 4.0, 10004.0, "United Kingdom"),
        # Customer C5: 2 orders buying Tea + Kettle + Honey
        ("INV008", "P3", "GREEN TEA", 3, "2025-02-02 10:00:00", 6.0, 10005.0, "United Kingdom"),
        ("INV008", "P5", "TEA KETTLE", 1, "2025-02-02 10:00:00", 35.0, 10005.0, "United Kingdom"),
        ("INV009", "P3", "GREEN TEA", 1, "2025-03-19 11:00:00", 6.0, 10005.0, "United Kingdom"),
        ("INV009", "P7", "RAW HONEY", 1, "2025-03-19 11:00:00", 10.0, 10005.0, "United Kingdom"),
        # Customer C6: 1 older small order
        ("INV010", "P6", "ORGANIC SUGAR", 1, "2025-01-03 08:30:00", 4.0, 10006.0, "United Kingdom"),
        # Invalid rows (must be removed during cleaning)
        ("CINV011", "P1", "COFFEE BEANS", 1, "2025-02-05 10:00:00", 12.0, 10001.0, "United Kingdom"),  # Cancelled
        ("INV012", "P1", "COFFEE BEANS", -2, "2025-02-06 10:00:00", 12.0, 10002.0, "France"),        # Negative qty
        ("INV013", "P1", "COFFEE BEANS", 1, "2025-02-07 10:00:00", 0.0, 10003.0, "Germany"),         # Zero price
        ("INV014", "P1", "COFFEE BEANS", 1, "2025-02-08 10:00:00", 12.0, None, "United Kingdom"),    # Missing CustomerID
        ("INV015", "POST", "POSTAGE", 1, "2025-02-09 10:00:00", 15.0, 10001.0, "United Kingdom"),    # Non-product fee
        ("INV016", "P1", "COFFEE BEANS", 1, "NOT_A_DATE", 12.0, 10001.0, "United Kingdom"),          # Bad date
        ("INV017", "P8", "   ", 1, "2025-02-11 10:00:00", 5.0, 10001.0, "United Kingdom"),           # Blank description
    ]
    return pd.DataFrame(
        rows,
        columns=[
            "InvoiceNo",
            "StockCode",
            "Description",
            "Quantity",
            "InvoiceDate",
            "UnitPrice",
            "CustomerID",
            "Country",
        ],
    )


@pytest.fixture()
def cleaned_df(sample_raw_df: pd.DataFrame) -> pd.DataFrame:
    df, _ = clean_transactions(sample_raw_df, dataset_name="test_fixture")
    return df


# --- MODULE 1: Dataset Management ---
def test_auto_mapping_and_validation(sample_raw_df: pd.DataFrame) -> None:
    mapping = auto_map_columns(list(sample_raw_df.columns))
    assert mapping["invoice_no"] == "InvoiceNo"
    assert mapping["customer_id"] == "CustomerID"
    assert validate_mapped_dataframe(sample_raw_df, mapping) == []


def test_clean_transactions_audit_counts(sample_raw_df: pd.DataFrame) -> None:
    cleaned, report = clean_transactions(sample_raw_df, dataset_name="unit_test")
    assert report.raw_rows == len(sample_raw_df)
    assert report.cleaned_rows == 21
    assert report.duplicates_removed == 1
    assert report.missing_customer_id_removed == 1
    assert report.cancelled_invoices_removed == 1
    assert report.invalid_dates_removed == 1
    assert report.invalid_quantity_removed == 1
    assert report.invalid_price_removed == 1
    assert report.missing_description_removed == 1
    assert report.non_product_codes_removed == 1
    assert (cleaned["quantity"] > 0).all()
    assert (cleaned["unit_price"] > 0).all()
    assert cleaned["customer_id"].isna().sum() == 0
    assert "total_price" in cleaned.columns


def test_load_dataset_from_bytes_formats(sample_raw_df: pd.DataFrame) -> None:
    # CSV
    csv_bytes = sample_raw_df.to_csv(index=False).encode("utf-8")
    df_csv = load_dataset_from_bytes(csv_bytes, "orders.csv")
    assert len(df_csv) == len(sample_raw_df)

    # Excel
    xls_buf = BytesIO()
    sample_raw_df.to_excel(xls_buf, index=False)
    df_xls = load_dataset_from_bytes(xls_buf.getvalue(), "orders.xlsx")
    assert len(df_xls) == len(sample_raw_df)

    # Parquet
    pq_buf = BytesIO()
    sample_raw_df.astype({"InvoiceDate": "str"}).to_parquet(pq_buf, index=False)
    df_pq = load_dataset_from_bytes(pq_buf.getvalue(), "orders.parquet")
    assert len(df_pq) == len(sample_raw_df)

    with pytest.raises(RuntimeError):
        load_dataset_from_bytes(b"hello", "unsupported.txt")


# --- MODULE 2: Customer Analytics ---
def test_customer_analytics_metrics(cleaned_df: pd.DataFrame) -> None:
    kpis = compute_kpis(cleaned_df)
    assert kpis["total_customers"] == 6
    assert kpis["total_transactions"] == 10
    expected_revenue = float(cleaned_df["total_price"].sum())
    assert pytest.approx(kpis["total_revenue"], rel=1e-4) == expected_revenue
    assert pytest.approx(kpis["avg_order_value"], rel=1e-4) == expected_revenue / 10
    assert pytest.approx(kpis["purchase_frequency"], abs=0.01) == 10 / 6

    monthly = compute_monthly_trends(cleaned_df)
    assert list(monthly["year_month"]) == ["2025-01", "2025-02", "2025-03"]
    assert compute_purchase_frequency_distribution(cleaned_df)["customer_count"].sum() == 6
    assert compute_repeat_vs_onetime(cleaned_df)["customers"].sum() == 6
    assert len(compute_top_products(cleaned_df, top_n=5)) == 5
    assert compute_country_revenue(cleaned_df)["revenue"].sum() == pytest.approx(expected_revenue)
    assert len(compute_top_customers(cleaned_df, top_n=3)) == 3
    assert compute_order_day_hour_heatmap(cleaned_df).values.sum() == 10
    assert len(compute_customer_behaviour_summary(cleaned_df)) == 6


# --- MODULE 3: RFM Analysis ---
def test_rfm_calculations_and_loyalty(cleaned_df: pd.DataFrame) -> None:
    rfm = compute_rfm(cleaned_df)
    assert len(rfm) == 6
    assert rfm["recency"].min() == 1  # snapshot is max date + 1 day
    assert rfm["r_score"].between(1, 5).all()
    assert rfm["f_score"].between(1, 5).all()
    assert rfm["m_score"].between(1, 5).all()

    c1 = rfm.loc[rfm["customer_id"] == "10001"].iloc[0]
    assert c1["frequency"] == 3
    assert c1["monetary"] == pytest.approx(
        cleaned_df.loc[cleaned_df["customer_id"] == "10001", "total_price"].sum()
    )

    seg_sum = compute_rfm_segment_summary(rfm)
    assert seg_sum["customers"].sum() == 6
    loyalty = compute_loyalty_metrics(rfm)
    assert loyalty["repeat_rate_pct"] == 50.0  # 3 repeat buyers out of 6


# --- MODULE 4: K-Means Segmentation ---
def test_kmeans_segmentation_and_persistence(cleaned_df: pd.DataFrame, tmp_path: Path) -> None:
    rfm = compute_rfm(cleaned_df)
    res = run_kmeans_segmentation(rfm, n_clusters=None, k_min=2, k_max=4, save_model=False)
    assert 2 <= res.selected_k <= 4
    assert len(res.clustered_df) == 6
    assert len(res.cluster_summary) == res.selected_k
    assert -1.0 <= res.silhouette <= 1.0
    assert res.inertia > 0
    assert len(res.cluster_descriptions) == res.selected_k
    assert "cluster_label" in res.clustered_df.columns

    # Verify save/load round-trip
    from src.models.segmentation import save_segmentation_artifact

    artifact_path = tmp_path / "test_kmeans.joblib"
    save_segmentation_artifact(res, path=artifact_path)
    loaded = load_segmentation_artifact(artifact_path)
    assert loaded is not None
    assert loaded["selected_k"] == res.selected_k


# --- MODULE 5: Market Basket Analysis ---
def test_market_basket_apriori_and_fpgrowth(cleaned_df: pd.DataFrame) -> None:
    for algo in ("apriori", "fpgrowth"):
        res = run_market_basket_analysis(
            cleaned_df,
            algorithm=algo,
            min_support=0.2,
            min_confidence=0.5,
            min_lift=1.0,
            max_products=20,
            min_item_orders=1,
        )
        assert res.n_baskets == 10
        assert not res.frequent_itemsets.empty
        assert not res.rules.empty
        assert (res.rules["confidence"] >= 0.5).all()
        assert (res.rules["lift"] >= 1.0).all()
        assert "COFFEE BEANS" in " ".join(res.rules["antecedents_str"].tolist() + res.rules["consequents_str"].tolist())


# --- MODULE 6: AI Product Recommendations ---
def test_recommendation_engine(cleaned_df: pd.DataFrame) -> None:
    rfm = compute_rfm(cleaned_df)
    mba = run_market_basket_analysis(
        cleaned_df, min_support=0.2, min_confidence=0.5, min_lift=1.0, min_item_orders=1
    )

    popular = get_frequently_purchased_products(cleaned_df, top_n=5)
    assert popular.iloc[0]["description"] == "COFFEE BEANS"

    item_recs = get_product_recommendations("COFFEE BEANS", mba.rules, cleaned_df, top_n=4)
    assert len(item_recs) > 0
    assert item_recs[0]["product"] == "CERAMIC MUG"
    assert "reason" in item_recs[0] and len(item_recs[0]["reason"]) > 15

    cross = get_cross_sell_opportunities(mba.rules, top_n=5)
    assert not cross.empty

    pers = get_personalized_recommendations("10002", cleaned_df, mba.rules, rfm, top_n=4)
    assert pers["has_sufficient_history"] is True
    assert len(pers["recommendations"]) > 0
    # Customer 10002 already bought COFFEE BEANS & CERAMIC MUG — must not re-recommend them
    rec_names = {r["product"] for r in pers["recommendations"]}
    assert "COFFEE BEANS" not in rec_names
    assert "CERAMIC MUG" not in rec_names


# --- MODULE 8: SQLite Database ---
def test_database_crud_and_deduplication(cleaned_df: pd.DataFrame, tmp_path: Path) -> None:
    db_file = tmp_path / "test_cba.db"
    db = DatabaseManager(db_path=db_file)

    first = db.save_transactions(cleaned_df, dataset_name="batch_1", source_attribution="pytest")
    assert first["status"] == "imported"
    assert first["rows_inserted"] == len(cleaned_df)

    # Second identical import must be skipped automatically
    second = db.save_transactions(cleaned_df, dataset_name="batch_1_dup", source_attribution="pytest")
    assert second["status"] == "duplicate_skipped"
    assert second["rows_inserted"] == 0

    counts = db.get_table_counts()
    assert counts["transactions"] == len(cleaned_df)
    assert counts["customers"] == 6

    loaded = db.load_transactions()
    assert len(loaded) == len(cleaned_df)

    rfm = compute_rfm(cleaned_df)
    saved_seg = db.save_customer_segments(rfm)
    assert saved_seg == 6


# --- MODULE 9: CSV & PDF Reports ---
def test_report_generation(cleaned_df: pd.DataFrame) -> None:
    kpis = compute_kpis(cleaned_df)
    monthly = compute_monthly_trends(cleaned_df)
    rfm = compute_rfm(cleaned_df)
    rfm_sum = compute_rfm_segment_summary(rfm)
    seg = run_kmeans_segmentation(rfm, k_min=2, k_max=3, save_model=False)
    mba = run_market_basket_analysis(
        cleaned_df, min_support=0.2, min_confidence=0.5, min_lift=1.0, min_item_orders=1
    )

    csv_bytes = dataframe_to_csv_bytes(mba.rules)
    assert len(csv_bytes) > 20
    assert b"antecedents_str" in csv_bytes

    pdf_bytes = generate_pdf_report_bytes(
        kpis=kpis,
        monthly_df=monthly,
        rfm_summary_df=rfm_sum,
        cluster_summary_df=seg.cluster_summary,
        cluster_descriptions=seg.cluster_descriptions,
        rules_df=mba.rules,
        dataset_name="pytest_fixture",
        source_attribution="Controlled test fixture",
    )
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 5000
