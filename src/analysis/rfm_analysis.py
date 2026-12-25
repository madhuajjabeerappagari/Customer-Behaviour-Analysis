"""Module 3: RFM Analysis, Scoring, Loyalty Metrics & Segment Classification.

Uses real transaction timestamps relative to snapshot_date = max(invoice_date) + 1 day.
"""

from typing import Dict, Optional

import numpy as np
import pandas as pd

from src.logger import get_logger

logger = get_logger("cba.rfm")

RFM_SEGMENT_COLORS: Dict[str, str] = {
    "Champions": "#4F46E5",
    "Loyal Customers": "#0D9488",
    "Potential Loyalists": "#2563EB",
    "New Customers": "#0EA5E9",
    "Promising": "#7C3AED",
    "Need Attention": "#D97706",
    "About to Sleep": "#EA580C",
    "At Risk": "#E11D48",
    "Cannot Lose Them": "#BE123C",
    "Hibernating": "#64748B",
}


def _safe_qcut_score(series: pd.Series, q: int = 5, ascending: bool = True) -> pd.Series:
    """Assign integer quantile scores 1..q safely even with tied values."""
    if len(series) < 2 or series.nunique() == 1:
        return pd.Series(int(np.ceil(q / 2)), index=series.index, dtype="int64")

    ranked = series.rank(method="first", ascending=True)
    effective_q = min(q, len(series))
    labels = list(range(1, effective_q + 1)) if ascending else list(range(effective_q, 0, -1))
    scores = pd.qcut(ranked, q=effective_q, labels=labels)
    # Normalize to 1..5 scale if dataset has fewer than q customers.
    score_int = scores.astype("int64")
    if effective_q < q and effective_q > 1:
        score_int = np.round(1 + (score_int - 1) * (q - 1) / (effective_q - 1)).astype("int64")
    return score_int


def _classify_rfm_segment(r: int, f: int, m: int) -> str:
    """Map R, F, and M scores (1–5) into standard, interpretable RFM segments."""
    fm = (f + m) / 2.0
    if r >= 4 and fm >= 4.0:
        return "Champions"
    if r >= 3 and f >= 4 and m >= 3:
        return "Loyal Customers"
    if r >= 4 and f >= 2 and m >= 2:
        return "Potential Loyalists"
    if r == 5 and f == 1:
        return "New Customers"
    if r == 4 and f == 1:
        return "Promising"
    if r == 3 and fm >= 2.5:
        return "Need Attention"
    if r == 2 and f >= 4 and m >= 4:
        return "Cannot Lose Them"
    if r <= 2 and f >= 3 and m >= 3:
        return "At Risk"
    if r == 2 and f <= 2:
        return "About to Sleep"
    return "Hibernating"


def _classify_loyalty_tier(rfm_total: int) -> str:
    """Classify customer loyalty tier from combined R+F+M score (3–15)."""
    if rfm_total >= 13:
        return "Platinum"
    if rfm_total >= 10:
        return "Gold"
    if rfm_total >= 7:
        return "Silver"
    return "Bronze"


def compute_rfm(
    df: pd.DataFrame,
    reference_date: Optional[pd.Timestamp] = None,
    n_bins: int = 5,
) -> pd.DataFrame:
    """Compute Recency, Frequency, Monetary, scores, loyalty tier, and RFM segment."""
    if df is None or df.empty:
        raise ValueError("Cannot compute RFM metrics on an empty dataset.")

    work = df.copy()
    work["invoice_date"] = pd.to_datetime(work["invoice_date"], errors="coerce")
    work = work.dropna(subset=["invoice_date"])
    if "total_price" not in work.columns:
        work["total_price"] = work["quantity"] * work["unit_price"]

    snapshot = (
        pd.to_datetime(reference_date)
        if reference_date is not None
        else work["invoice_date"].max() + pd.Timedelta(days=1)
    )

    rfm = (
        work.groupby("customer_id", as_index=False)
        .agg(
            last_purchase_date=("invoice_date", "max"),
            first_purchase_date=("invoice_date", "min"),
            frequency=("invoice_no", "nunique"),
            monetary=("total_price", "sum"),
            total_units=("quantity", "sum"),
            country=("country", "first") if "country" in work.columns else ("customer_id", lambda _: "Unknown"),
        )
    )
    rfm["recency"] = (snapshot - rfm["last_purchase_date"]).dt.days.clip(lower=0).astype("int64")
    rfm["monetary"] = rfm["monetary"].round(2)
    rfm["tenure_days"] = (snapshot - rfm["first_purchase_date"]).dt.days.clip(lower=0).astype("int64")

    # Scoring: lower recency is better (5 = most recent), higher F/M is better (5 = best).
    rfm["r_score"] = _safe_qcut_score(rfm["recency"], q=n_bins, ascending=False)
    rfm["f_score"] = _safe_qcut_score(rfm["frequency"], q=n_bins, ascending=True)
    rfm["m_score"] = _safe_qcut_score(rfm["monetary"], q=n_bins, ascending=True)

    rfm["rfm_score_code"] = (
        rfm["r_score"].astype(str)
        + rfm["f_score"].astype(str)
        + rfm["m_score"].astype(str)
    )
    rfm["rfm_total_score"] = (rfm["r_score"] + rfm["f_score"] + rfm["m_score"]).astype("int64")
    rfm["rfm_segment"] = [
        _classify_rfm_segment(int(r), int(f), int(m))
        for r, f, m in zip(rfm["r_score"], rfm["f_score"], rfm["m_score"])
    ]
    rfm["loyalty_tier"] = rfm["rfm_total_score"].apply(_classify_loyalty_tier)

    logger.info(
        "Computed RFM for %d customers (snapshot=%s, segments=%d).",
        len(rfm),
        snapshot.strftime("%Y-%m-%d"),
        rfm["rfm_segment"].nunique(),
    )
    return rfm.sort_values("rfm_total_score", ascending=False).reset_index(drop=True)


def compute_rfm_segment_summary(rfm_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate real customer counts, spend share, and average RFM per segment."""
    if rfm_df is None or rfm_df.empty:
        return pd.DataFrame()

    summary = (
        rfm_df.groupby("rfm_segment", as_index=False)
        .agg(
            customers=("customer_id", "count"),
            avg_recency=("recency", "mean"),
            avg_frequency=("frequency", "mean"),
            avg_monetary=("monetary", "mean"),
            total_revenue=("monetary", "sum"),
            avg_rfm_score=("rfm_total_score", "mean"),
        )
        .sort_values("total_revenue", ascending=False)
        .reset_index(drop=True)
    )
    total_cust = summary["customers"].sum()
    total_rev = summary["total_revenue"].sum()
    summary["customer_pct"] = (summary["customers"] / total_cust * 100.0) if total_cust > 0 else 0.0
    summary["revenue_pct"] = (summary["total_revenue"] / total_rev * 100.0) if total_rev > 0 else 0.0
    return summary


def compute_loyalty_metrics(rfm_df: pd.DataFrame) -> Dict[str, object]:
    """Compute loyalty tier summary table and repeat-retention ratios."""
    if rfm_df is None or rfm_df.empty:
        return {"tier_summary": pd.DataFrame(), "repeat_rate_pct": 0.0, "champion_rev_pct": 0.0}

    tier_order = ["Platinum", "Gold", "Silver", "Bronze"]
    tier_summary = (
        rfm_df.groupby("loyalty_tier", as_index=False)
        .agg(
            customers=("customer_id", "count"),
            avg_recency=("recency", "mean"),
            avg_frequency=("frequency", "mean"),
            avg_monetary=("monetary", "mean"),
            total_revenue=("monetary", "sum"),
        )
    )
    tier_summary["_order"] = tier_summary["loyalty_tier"].apply(
        lambda t: tier_order.index(t) if t in tier_order else 99
    )
    tier_summary = tier_summary.sort_values("_order").drop(columns=["_order"]).reset_index(drop=True)

    total_cust = len(rfm_df)
    total_rev = float(rfm_df["monetary"].sum())
    tier_summary["customer_pct"] = tier_summary["customers"] / total_cust * 100.0 if total_cust > 0 else 0.0
    tier_summary["revenue_pct"] = tier_summary["total_revenue"] / total_rev * 100.0 if total_rev > 0 else 0.0

    repeat_rate = float((rfm_df["frequency"] > 1).mean() * 100.0)
    champ_rev = float(rfm_df.loc[rfm_df["rfm_segment"] == "Champions", "monetary"].sum())
    champ_rev_pct = (champ_rev / total_rev * 100.0) if total_rev > 0 else 0.0

    return {
        "tier_summary": tier_summary,
        "repeat_rate_pct": round(repeat_rate, 2),
        "champion_rev_pct": round(champ_rev_pct, 2),
    }
