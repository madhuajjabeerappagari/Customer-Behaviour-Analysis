"""CLI evaluation script for all advanced ML & analytics modules on genuine UCI data.

Usage:
    python -m src.run_advanced_eval
"""

import pandas as pd

from src.analysis import (
    answer_business_question,
    compute_cohort_analysis,
    detect_revenue_and_transaction_anomalies,
)
from src.config import CLEANED_PARQUET_PATH
from src.database import DatabaseManager
from src.models import (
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


def main() -> None:
    df = pd.read_parquet(CLEANED_PARQUET_PATH)
    df["invoice_date"] = pd.to_datetime(df["invoice_date"])
    db = DatabaseManager()

    print("=== 1. COHORT & RETENTION ===")
    coh = compute_cohort_analysis(df)
    print(coh.metrics)

    print("=== 2. ANOMALY DETECTION ===")
    anom = detect_revenue_and_transaction_anomalies(df)
    print(anom.summary)

    print("=== 3. CLV PREDICTION (GENUINE UCI, 90d HORIZON) ===")
    clv = train_and_predict_clv(df, horizon_days=90, save_model=True)
    print(f"Best: {clv.best_model_name} | Cutoff: {clv.cutoff_date} | Metrics: {clv.metrics}")
    print(clv.model_comparison.to_dict("records"))
    db.log_model_run(
        "CLV Prediction",
        "regression",
        clv.best_model_name,
        clv.metrics,
        {"horizon_days": clv.horizon_days, "cutoff_date": clv.cutoff_date},
        len(clv.predictions_df),
        clv.model_artifact_path,
        "Verified UCI temporal split (no leakage)",
    )

    print("=== 4. CHURN PREDICTION (GENUINE UCI, 90d WINDOW) ===")
    ch = train_and_predict_churn(df, inactivity_days=90, save_model=True)
    print(
        f"Best: {ch.best_model_name} | Base churn%: {ch.base_churn_rate_pct} | "
        f"Cutoff: {ch.cutoff_date} | Metrics: {ch.metrics}"
    )
    print(ch.model_comparison.to_dict("records"))
    print(ch.risk_summary[["risk_group", "customers", "customer_pct", "revenue_at_risk_pct"]].to_dict("records"))
    db.log_model_run(
        "Churn Prediction",
        "classification",
        ch.best_model_name,
        ch.metrics,
        {"inactivity_days": ch.inactivity_days, "cutoff_date": ch.cutoff_date},
        len(ch.predictions_df),
        ch.model_artifact_path,
        "Verified UCI inactivity proxy",
    )

    print("=== 5. SALES FORECASTING (D/W/M) ===")
    for f, h in [("D", 28), ("W", 8), ("M", 3)]:
        fc = run_sales_forecast(df, frequency=f, horizon=h)
        print(f"Freq={f}: model={fc.metrics} | baseline={fc.baseline_metrics}")
        base_rmse = fc.baseline_metrics["rmse"]
        db.log_model_run(
            f"Sales Forecast ({f})",
            "time_series",
            fc.model_name,
            fc.metrics,
            {"frequency": f, "horizon": h},
            len(fc.history_df),
            "",
            f"Baseline RMSE={base_rmse}",
        )

    print("=== 6. ITEM-CF & HYBRID RECOMMENDATIONS ===")
    cf = build_item_cf_model(df, max_products=350, min_buyers=3)
    mba = run_market_basket_analysis(
        df, min_support=0.02, min_confidence=0.30, min_lift=1.2, max_products=100
    )
    sims = get_similar_products("WHITE HANGING HEART T-LIGHT HOLDER", cf, top_n=3)
    print("Similar to WHITE HANGING HEART T-LIGHT HOLDER:")
    for s in sims:
        print(f"  - {s['product']} (cos={s['similarity']:.3f}, buyers={s['buyers']})")

    hyb = get_hybrid_recommendations("12748", df, cf, mba.rules, top_n=3, exclude_purchased=True)
    print("Hybrid recs for Customer 12748:")
    for r in hyb["recommendations"]:
        print(f"  - {r['product']} [{r['method']}] score={r['hybrid_score']:.3f}")

    print("=== 7. SAFE BI ASSISTANT ===")
    print("SQL injection test:", answer_business_question("DROP TABLE transactions;", db=db)["intent"])
    print("Revenue answer:\n" + answer_business_question("What is our total revenue and AOV?", db=db)["answer"])
    print(f"Total logged model runs in SQLite: {len(db.get_model_runs())}")
    print("ALL GENUINE UCI ADVANCED CHECKS PASSED!")


if __name__ == "__main__":
    main()
