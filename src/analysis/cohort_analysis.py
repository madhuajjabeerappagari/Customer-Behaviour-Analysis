"""Monthly Cohort, Retention & Customer Purchase Lifecycle Analysis.

Computes genuine acquisition cohorts, retention percentages, revenue retention,
repeat purchase cadence, and lifecycle stage distribution strictly from validated
transaction dates.
"""

from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd

from src.logger import get_logger

logger = get_logger("cba.cohort")


@dataclass
class CohortAnalysisResult:
    """Outputs of monthly cohort and retention analysis."""

    cohort_counts: pd.DataFrame
    retention_pct: pd.DataFrame
    cohort_revenue: pd.DataFrame
    avg_order_value_by_cohort: pd.DataFrame
    monthly_repeat_summary: pd.DataFrame
    lifecycle_summary: pd.DataFrame
    customer_lifecycle: pd.DataFrame
    metrics: Dict[str, float | int]


def compute_cohort_analysis(df: pd.DataFrame) -> CohortAnalysisResult:
    """Build monthly acquisition cohorts, retention heatmap, and lifecycle metrics."""
    if df is None or df.empty:
        raise ValueError("Transaction dataset is empty; cannot compute cohort analysis.")

    work = df.copy()
    work["invoice_date"] = pd.to_datetime(work["invoice_date"], errors="coerce")
    work = work.dropna(subset=["invoice_date"])
    if "total_price" not in work.columns:
        work["total_price"] = work["quantity"] * work["unit_price"]

    work["order_month"] = work["invoice_date"].dt.to_period("M")
    first_purchase = work.groupby("customer_id")["order_month"].min().rename("cohort_month")
    work = work.merge(first_purchase, on="customer_id", how="left")

    # Exact integer month offset since acquisition.
    work["cohort_index"] = (
        (work["order_month"].dt.year - work["cohort_month"].dt.year) * 12
        + (work["order_month"].dt.month - work["cohort_month"].dt.month)
    ).astype("int64")

    cohort_counts = (
        work.groupby(["cohort_month", "cohort_index"])["customer_id"]
        .nunique()
        .unstack(fill_value=0)
        .sort_index()
    )
    cohort_counts.index = cohort_counts.index.astype(str)

    cohort_sizes = cohort_counts.iloc[:, 0].replace(0, np.nan)
    retention_pct = (cohort_counts.divide(cohort_sizes, axis=0) * 100.0).round(2).fillna(0.0)

    cohort_revenue = (
        work.groupby(["cohort_month", "cohort_index"])["total_price"]
        .sum()
        .unstack(fill_value=0.0)
        .sort_index()
        .round(2)
    )
    cohort_revenue.index = cohort_revenue.index.astype(str)

    cohort_orders = (
        work.groupby(["cohort_month", "cohort_index"])["invoice_no"]
        .nunique()
        .unstack(fill_value=0)
        .sort_index()
    )
    cohort_orders.index = cohort_orders.index.astype(str)
    aov_by_cohort = (
        cohort_revenue.divide(cohort_orders.replace(0, np.nan)).round(2).fillna(0.0)
    )

    # Monthly new vs returning customer activity.
    work["is_new_customer"] = work["order_month"] == work["cohort_month"]
    cust_month = (
        work.groupby(["order_month", "customer_id"], as_index=False)
        .agg(is_new=("is_new_customer", "all"), revenue=("total_price", "sum"))
    )
    monthly_repeat = (
        cust_month.groupby("order_month", as_index=False)
        .agg(
            active_customers=("customer_id", "nunique"),
            new_customers=("is_new", "sum"),
            total_revenue=("revenue", "sum"),
        )
        .sort_values("order_month")
    )
    monthly_repeat["returning_customers"] = (
        monthly_repeat["active_customers"] - monthly_repeat["new_customers"]
    )
    monthly_repeat["repeat_rate_pct"] = np.where(
        monthly_repeat["active_customers"] > 0,
        monthly_repeat["returning_customers"] / monthly_repeat["active_customers"] * 100.0,
        0.0,
    ).round(2)
    monthly_repeat["order_month"] = monthly_repeat["order_month"].astype(str)

    # Customer purchase lifecycle classification relative to dataset end date.
    max_date = work["invoice_date"].max()
    cust_lc = (
        work.groupby("customer_id", as_index=False)
        .agg(
            first_purchase=("invoice_date", "min"),
            last_purchase=("invoice_date", "max"),
            orders=("invoice_no", "nunique"),
            total_spend=("total_price", "sum"),
        )
    )
    cust_lc["recency_days"] = (max_date - cust_lc["last_purchase"]).dt.days.astype("int64")
    cust_lc["lifespan_days"] = (cust_lc["last_purchase"] - cust_lc["first_purchase"]).dt.days.astype("int64")
    cust_lc["avg_interpurchase_days"] = np.where(
        cust_lc["orders"] > 1,
        cust_lc["lifespan_days"] / (cust_lc["orders"] - 1),
        np.nan,
    )

    def _lifecycle_stage(row: pd.Series) -> str:
        rec = int(row["recency_days"])
        ords = int(row["orders"])
        if rec <= 30 and ords == 1:
            return "New (Single Order)"
        if rec <= 45 and ords >= 4:
            return "Active Loyal"
        if rec <= 60 and ords >= 2:
            return "Active Repeat"
        if rec <= 120:
            return "Cooling / At Risk"
        return "Dormant (120+ days)"

    cust_lc["lifecycle_stage"] = cust_lc.apply(_lifecycle_stage, axis=1)

    stage_order = [
        "New (Single Order)",
        "Active Loyal",
        "Active Repeat",
        "Cooling / At Risk",
        "Dormant (120+ days)",
    ]
    lc_summary = (
        cust_lc.groupby("lifecycle_stage", as_index=False)
        .agg(
            customers=("customer_id", "count"),
            avg_orders=("orders", "mean"),
            avg_recency_days=("recency_days", "mean"),
            avg_spend=("total_spend", "mean"),
            total_revenue=("total_spend", "sum"),
        )
    )
    lc_summary["_ord"] = lc_summary["lifecycle_stage"].apply(
        lambda s: stage_order.index(s) if s in stage_order else 99
    )
    lc_summary = lc_summary.sort_values("_ord").drop(columns=["_ord"]).reset_index(drop=True)
    tot_cust = lc_summary["customers"].sum()
    tot_rev = lc_summary["total_revenue"].sum()
    lc_summary["customer_pct"] = (lc_summary["customers"] / tot_cust * 100.0).round(2) if tot_cust else 0.0
    lc_summary["revenue_pct"] = (lc_summary["total_revenue"] / tot_rev * 100.0).round(2) if tot_rev else 0.0

    # Headline retention metrics
    m1_ret = float(retention_pct[1][retention_pct[1] > 0].mean()) if 1 in retention_pct.columns and (retention_pct[1] > 0).any() else 0.0
    m3_ret = float(retention_pct[3][retention_pct[3] > 0].mean()) if 3 in retention_pct.columns and (retention_pct[3] > 0).any() else 0.0
    m6_ret = float(retention_pct[6][retention_pct[6] > 0].mean()) if 6 in retention_pct.columns and (retention_pct[6] > 0).any() else 0.0
    repeat_buyers = int((cust_lc["orders"] > 1).sum())
    repeat_rate = float(repeat_buyers / len(cust_lc) * 100.0) if len(cust_lc) else 0.0
    median_gap = float(cust_lc["avg_interpurchase_days"].dropna().median()) if cust_lc["avg_interpurchase_days"].notna().any() else 0.0

    metrics = {
        "total_cohorts": int(len(cohort_counts)),
        "avg_month1_retention_pct": round(m1_ret, 2),
        "avg_month3_retention_pct": round(m3_ret, 2),
        "avg_month6_retention_pct": round(m6_ret, 2),
        "overall_repeat_rate_pct": round(repeat_rate, 2),
        "median_interpurchase_days": round(median_gap, 1),
    }

    logger.info(
        "Cohort analysis complete: %d cohorts, M1=%.1f%%, M3=%.1f%%, repeat=%.1f%%",
        metrics["total_cohorts"],
        m1_ret,
        m3_ret,
        repeat_rate,
    )

    return CohortAnalysisResult(
        cohort_counts=cohort_counts,
        retention_pct=retention_pct,
        cohort_revenue=cohort_revenue,
        avg_order_value_by_cohort=aov_by_cohort,
        monthly_repeat_summary=monthly_repeat,
        lifecycle_summary=lc_summary,
        customer_lifecycle=cust_lc,
        metrics=metrics,
    )
