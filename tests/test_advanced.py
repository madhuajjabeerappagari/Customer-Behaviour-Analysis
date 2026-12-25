"""Comprehensive unit, integration & data-leakage tests for advanced modules."""

from io import BytesIO
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
import pytest

from src.analysis import (
    answer_business_question,
    compute_cohort_analysis,
    detect_revenue_and_transaction_anomalies,
)
from src.database import DatabaseManager
from src.models import (
    build_customer_features,
    run_sales_forecast,
    train_and_predict_churn,
    train_and_predict_clv,
)
from src.recommendations import (
    build_item_cf_model,
    get_hybrid_recommendations,
    get_similar_products,
    run_market_basket_analysis,
)
from src.reports import dataframes_to_excel_bytes


@pytest.fixture()
def multi_month_df() -> pd.DataFrame:
    """Deterministic 8-month real-schema fixture with >= 30 customers & varied patterns."""
    rng = np.random.default_rng(123)
    products = [
        ("P1", "COFFEE BEANS", 12.0),
        ("P2", "CERAMIC MUG", 8.0),
        ("P3", "GREEN TEA", 6.0),
        ("P4", "TEA KETTLE", 32.0),
        ("P5", "FRENCH PRESS", 26.0),
        ("P6", "ORGANIC SUGAR", 4.0),
        ("P7", "RAW HONEY", 9.0),
        ("P8", "GLASS TEAPOT", 22.0),
    ]
    rows = []
    inv_counter = 1
    base_date = pd.Timestamp("2025-01-01")
    for cid_num in range(1, 36):
        cid = f"C{cid_num:03d}"
        # First 15 customers are active throughout; next 20 stop early (churned labels!)
        max_month = 7 if cid_num <= 15 else 3
        n_orders = int(rng.integers(2, 7)) if cid_num <= 15 else int(rng.integers(1, 3))
        for _ in range(n_orders):
            month = int(rng.integers(0, max_month + 1))
            day = int(rng.integers(1, 27))
            dt = base_date + pd.DateOffset(months=month) + pd.Timedelta(days=day)
            inv = f"INV{inv_counter:05d}"
            inv_counter += 1
            chosen = rng.choice(len(products), size=int(rng.integers(1, 4)), replace=False)
            for idx in chosen:
                code, desc, price = products[int(idx)]
                qty = int(rng.integers(1, 5))
                rows.append((inv, code, desc, qty, dt, price, round(qty * price, 2), cid, "United Kingdom"))
        # Add coffee+mug co-purchase pattern
        if cid_num % 2 == 0:
            inv = f"INV{inv_counter:05d}"
            inv_counter += 1
            dt = base_date + pd.DateOffset(months=max_month - 1) + pd.Timedelta(days=5)
            rows.append((inv, "P1", "COFFEE BEANS", 2, dt, 12.0, 24.0, cid, "United Kingdom"))
            rows.append((inv, "P2", "CERAMIC MUG", 2, dt, 8.0, 16.0, cid, "United Kingdom"))

    # Inject one clear bulk order spike and one extreme unit price DQ outlier
    rows.append(("INV_BULK", "P4", "TEA KETTLE", 120, pd.Timestamp("2025-06-15 11:00:00"), 32.0, 3840.0, "C001", "United Kingdom"))
    rows.append(("INV_DQ", "P8", "GLASS TEAPOT", 1, pd.Timestamp("2025-07-02 12:00:00"), 9999.0, 9999.0, "C002", "United Kingdom"))

    return pd.DataFrame(
        rows,
        columns=["invoice_no", "stock_code", "description", "quantity", "invoice_date", "unit_price", "total_price", "customer_id", "country"],
    )


def test_cohort_retention_and_lifecycle(multi_month_df: pd.DataFrame) -> None:
    res = compute_cohort_analysis(multi_month_df)
    assert res.metrics["total_cohorts"] >= 1
    assert (res.retention_pct.iloc[:, 0] == 100.0).all()
    assert res.lifecycle_summary["customers"].sum() == multi_month_df["customer_id"].nunique()
    assert not res.monthly_repeat_summary.empty
    assert (res.monthly_repeat_summary["new_customers"] + res.monthly_repeat_summary["returning_customers"] == res.monthly_repeat_summary["active_customers"]).all()


def test_anomaly_detection_flags_spike_and_dq(multi_month_df: pd.DataFrame) -> None:
    res = detect_revenue_and_transaction_anomalies(multi_month_df, z_threshold=2.2, contamination=0.05)
    assert res.summary["days_analyzed"] > 30
    assert res.summary["revenue_anomalies_count"] >= 1
    assert res.summary["transaction_anomalies_count"] >= 1
    inv_set = set(res.transaction_anomalies["invoice_no"].astype(str))
    assert "INV_BULK" in inv_set or "INV_DQ" in inv_set


def test_clv_model_and_zero_leakage(multi_month_df: pd.DataFrame) -> None:
    # Explicit temporal anti-leakage check: modifying future rows must NOT alter features <= cutoff!
    cutoff = multi_month_df["invoice_date"].max() - pd.Timedelta(days=60)
    feats_before = build_customer_features(multi_month_df, cutoff)
    tampered = multi_month_df.copy()
    tampered.loc[tampered["invoice_date"] > cutoff, "total_price"] = 999999.0
    feats_after = build_customer_features(tampered, cutoff)
    pd.testing.assert_frame_equal(feats_before, feats_after)

    res = train_and_predict_clv(multi_month_df, horizon_days=60, save_model=False)
    assert res.best_model_name in {"Ridge Regression", "Random Forest", "Gradient Boosting"}
    assert len(res.model_comparison) == 3
    assert len(res.predictions_df) == multi_month_df["customer_id"].nunique()
    assert (res.predictions_df["predicted_next_horizon_clv"] >= 0).all()
    assert pytest.approx(res.feature_importance["importance_pct"].sum(), abs=0.5) == 100.0


def test_churn_model_metrics_and_strategies(multi_month_df: pd.DataFrame) -> None:
    res = train_and_predict_churn(multi_month_df, inactivity_days=60, save_model=False)
    assert 0.0 <= res.metrics["roc_auc"] <= 1.0
    assert 0.0 <= res.metrics["f1_score"] <= 1.0
    assert res.confusion_mat.shape == (2, 2)
    assert res.predictions_df["churn_probability"].between(0.0, 1.0).all()
    assert set(res.predictions_df["risk_group"]).issubset({"High Risk", "Medium Risk", "Low Risk"})
    assert len(res.model_comparison) == 3


def test_sales_forecasting_all_granularities(multi_month_df: pd.DataFrame) -> None:
    for freq, horizon in [("D", 14), ("W", 6), ("M", 2)]:
        res = run_sales_forecast(multi_month_df, frequency=freq, horizon=horizon)
        assert len(res.forecast_df) == horizon
        assert (res.forecast_df["lower_95"] <= res.forecast_df["forecast_revenue"]).all()
        assert (res.forecast_df["upper_95"] >= res.forecast_df["forecast_revenue"]).all()
        assert res.metrics["smape_pct"] >= 0.0
        assert res.baseline_metrics["rmse"] >= 0.0


def test_item_cf_and_hybrid_recommender(multi_month_df: pd.DataFrame) -> None:
    cf = build_item_cf_model(multi_month_df, max_products=50, min_buyers=2)
    assert cf.n_products >= 4
    sims = get_similar_products("COFFEE BEANS", cf, top_n=4)
    assert len(sims) > 0
    assert sims[0]["product"] == "CERAMIC MUG"

    mba = run_market_basket_analysis(multi_month_df, min_support=0.1, min_confidence=0.3, min_lift=1.0, min_item_orders=1)
    hyb = get_hybrid_recommendations("C001", multi_month_df, cf, mba.rules, top_n=5, exclude_purchased=True)
    bought = set(multi_month_df.loc[multi_month_df["customer_id"] == "C001", "description"].unique())
    rec_items = {r["product"] for r in hyb["recommendations"]}
    assert rec_items.isdisjoint(bought)


def test_bi_assistant_safe_sql_and_real_queries(multi_month_df: pd.DataFrame, tmp_path: Path) -> None:
    db = DatabaseManager(db_path=tmp_path / "bi_test.db")
    db.save_transactions(multi_month_df, dataset_name="bi_fixture")

    # Block raw SQL injection attempts
    blocked = answer_business_question("DROP TABLE transactions;", db=db)
    assert blocked["intent"] == "blocked_sql"
    blocked2 = answer_business_question("SELECT * FROM customers;", db=db)
    assert blocked2["intent"] == "blocked_sql"

    # Real parameterized intents
    kpi_ans = answer_business_question("What is our total revenue and average order value?", db=db, currency="£")
    assert kpi_ans["intent"] == "executive_summary"
    assert "Total Revenue" in kpi_ans["answer"]

    prod_ans = answer_business_question("Show top 5 products", db=db, currency="£")
    assert prod_ans["intent"] == "top_products"
    assert len(prod_ans["dataframe"]) == 5

    # Log & read ML monitoring run
    run_id = db.log_model_run("CLV Test", "regression", "Ridge", {"mae": 12.5}, {"horizon": 60}, 35)
    assert run_id >= 1
    assert len(db.get_model_runs()) == 1


def test_excel_multi_sheet_export(multi_month_df: pd.DataFrame) -> None:
    cohort = compute_cohort_analysis(multi_month_df)
    xlsx_bytes = dataframes_to_excel_bytes(
        {
            "Transactions_Sample": multi_month_df.head(50),
            "Retention_Pct": cohort.retention_pct.reset_index(),
        }
    )
    assert len(xlsx_bytes) > 2000
    wb = openpyxl.load_workbook(BytesIO(xlsx_bytes))
    assert "Transactions_Sample" in wb.sheetnames
    assert "Retention_Pct" in wb.sheetnames
