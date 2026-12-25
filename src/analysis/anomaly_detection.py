"""Statistical & ML Anomaly Detection for Revenue and Transaction Behaviour.

Combines rolling Z-score, IQR bounds, and Scikit-learn IsolationForest to flag
unusual revenue days and abnormal invoices — explicitly distinguishing genuine
business anomalies (bulk orders, seasonal peaks) from potential data-quality issues.
"""

from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from src.logger import get_logger

logger = get_logger("cba.anomaly")


@dataclass
class AnomalyDetectionResult:
    """Outputs of daily revenue and transaction/invoice anomaly detection."""

    daily_series: pd.DataFrame
    revenue_anomalies: pd.DataFrame
    transaction_anomalies: pd.DataFrame
    summary: Dict[str, int | float]


def detect_revenue_and_transaction_anomalies(
    df: pd.DataFrame,
    z_threshold: float = 2.5,
    contamination: float = 0.02,
    rolling_window: int = 14,
    random_state: int = 42,
) -> AnomalyDetectionResult:
    """Detect daily revenue spikes/drops and abnormal invoice-level patterns."""
    if df is None or df.empty:
        raise ValueError("Transaction dataset is empty; cannot detect anomalies.")

    work = df.copy()
    work["invoice_date"] = pd.to_datetime(work["invoice_date"], errors="coerce")
    work = work.dropna(subset=["invoice_date"])
    if "total_price" not in work.columns:
        work["total_price"] = work["quantity"] * work["unit_price"]

    # --- 1. Daily Revenue Anomalies ---
    work["date_only"] = work["invoice_date"].dt.floor("D")
    daily = (
        work.groupby("date_only", as_index=False)
        .agg(
            revenue=("total_price", "sum"),
            orders=("invoice_no", "nunique"),
            customers=("customer_id", "nunique"),
            units=("quantity", "sum"),
        )
        .sort_values("date_only")
        .reset_index(drop=True)
    )

    win = max(3, min(int(rolling_window), max(3, len(daily) // 3)))
    daily["rolling_mean"] = daily["revenue"].rolling(win, min_periods=3, center=True).mean()
    daily["rolling_std"] = daily["revenue"].rolling(win, min_periods=3, center=True).std().replace(0, np.nan)
    daily["z_score"] = ((daily["revenue"] - daily["rolling_mean"]) / daily["rolling_std"]).fillna(0.0)

    q1 = daily["revenue"].quantile(0.25)
    q3 = daily["revenue"].quantile(0.75)
    iqr = max(q3 - q1, 1e-6)
    iqr_low = q1 - 1.5 * iqr
    iqr_high = q3 + 1.5 * iqr
    daily["iqr_flag"] = (daily["revenue"] < iqr_low) | (daily["revenue"] > iqr_high)
    daily["z_flag"] = daily["z_score"].abs() >= float(z_threshold)

    if len(daily) >= 12:
        iso_daily = IsolationForest(
            contamination=min(max(float(contamination), 0.005), 0.15),
            random_state=random_state,
        )
        daily_feats = StandardScaler().fit_transform(daily[["revenue", "orders", "units"]].fillna(0))
        daily["iso_flag"] = iso_daily.fit_predict(daily_feats) == -1
    else:
        daily["iso_flag"] = False

    daily["is_anomaly"] = daily["z_flag"] | (daily["iqr_flag"] & daily["iso_flag"])
    daily["deviation_pct"] = np.where(
        daily["rolling_mean"].notna() & (daily["rolling_mean"] > 0),
        (daily["revenue"] - daily["rolling_mean"]) / daily["rolling_mean"] * 100.0,
        0.0,
    ).round(1)

    def _explain_daily(row: pd.Series) -> tuple[str, str]:
        if not row["is_anomaly"]:
            return "Normal", "Within expected daily operating range."
        direction = "Spike" if row["revenue"] >= (row["rolling_mean"] or 0) else "Drop"
        methods = []
        if row["z_flag"]:
            methods.append(f"Z-score={row['z_score']:.2f}")
        if row["iqr_flag"]:
            methods.append("IQR outlier")
        if row["iso_flag"]:
            methods.append("IsolationForest")

        if row["orders"] > daily["orders"].median() * 1.5 and direction == "Spike":
            category = "Genuine Business Spike"
            reason = (
                f"High order volume ({int(row['orders'])} orders vs median {daily['orders'].median():.0f}) "
                f"drove revenue {row['deviation_pct']:+.1f}% vs rolling baseline ({', '.join(methods)})."
            )
        elif direction == "Spike":
            category = "Potential Bulk / Wholesale Event"
            reason = (
                f"Revenue jumped {row['deviation_pct']:+.1f}% with relatively normal order count "
                f"({int(row['orders'])} orders), indicating large basket/wholesale purchase ({', '.join(methods)})."
            )
        else:
            category = "Unusual Revenue Drop"
            reason = (
                f"Revenue dropped {row['deviation_pct']:+.1f}% below baseline "
                f"({int(row['orders'])} orders; {', '.join(methods)}). Could reflect partial day, holiday, or outage."
            )
        return category, reason

    explained_daily = daily.apply(_explain_daily, axis=1)
    daily["anomaly_type"] = [x[0] for x in explained_daily]
    daily["explanation"] = [x[1] for x in explained_daily]
    daily["expected_lower"] = (daily["rolling_mean"] - float(z_threshold) * daily["rolling_std"].fillna(0)).clip(lower=0)
    daily["expected_upper"] = daily["rolling_mean"] + float(z_threshold) * daily["rolling_std"].fillna(0)

    rev_anomalies = (
        daily.loc[daily["is_anomaly"]]
        .sort_values("z_score", key=lambda s: s.abs(), ascending=False)
        .reset_index(drop=True)
    )

    # --- 2. Invoice / Transaction-Level Anomalies ---
    invoices = (
        work.groupby("invoice_no", as_index=False)
        .agg(
            invoice_date=("invoice_date", "min"),
            customer_id=("customer_id", "first"),
            country=("country", "first") if "country" in work.columns else ("customer_id", lambda _: "Unknown"),
            total_price=("total_price", "sum"),
            total_units=("quantity", "sum"),
            unique_items=("description", "nunique"),
            max_unit_price=("unit_price", "max"),
            avg_unit_price=("unit_price", "mean"),
        )
    )

    # Compute extreme statistical thresholds for data-quality check hints.
    unit_price_p999 = float(invoices["max_unit_price"].quantile(0.999)) if len(invoices) > 20 else float("inf")
    units_p995 = float(invoices["total_units"].quantile(0.995)) if len(invoices) > 20 else float("inf")
    total_p995 = float(invoices["total_price"].quantile(0.995)) if len(invoices) > 20 else float("inf")

    if len(invoices) >= 20:
        feats = np.log1p(
            invoices[["total_price", "total_units", "unique_items", "avg_unit_price"]].clip(lower=0)
        )
        X_scaled = StandardScaler().fit_transform(feats)
        iso_tx = IsolationForest(
            contamination=min(max(float(contamination), 0.005), 0.10),
            random_state=random_state,
        )
        preds = iso_tx.fit_predict(X_scaled)
        scores = -iso_tx.decision_function(X_scaled)
        invoices["is_anomaly"] = preds == -1
        invoices["anomaly_score"] = scores.round(4)
    else:
        invoices["is_anomaly"] = False
        invoices["anomaly_score"] = 0.0

    def _classify_invoice_anomaly(row: pd.Series) -> tuple[str, str]:
        if row["max_unit_price"] >= unit_price_p999 and row["unique_items"] == 1:
            return (
                "Potential Data-Quality / Manual Entry",
                f"Single-item invoice with extreme unit price ({row['max_unit_price']:,.2f}). "
                "Verify whether this is a manual adjustment, luxury item, or pricing typo.",
            )
        if row["total_units"] >= units_p995 and row["total_price"] >= total_p995:
            return (
                "Genuine High-Value Bulk Order",
                f"Unusually large wholesale/bulk order ({int(row['total_units']):,} units, "
                f"total {row['total_price']:,.2f} across {int(row['unique_items'])} unique items).",
            )
        if row["total_price"] >= total_p995:
            return (
                "High-Value Outlier",
                f"Order value ({row['total_price']:,.2f}) exceeds 99.5th percentile.",
            )
        if row["total_units"] >= units_p995:
            return (
                "Unusual Unit Volume",
                f"High quantity ({int(row['total_units']):,} units) with lower average unit price "
                f"({row['avg_unit_price']:,.2f}).",
            )
        return (
            "Multivariate Outlier",
            f"Unusual combination of value ({row['total_price']:,.2f}), units ({int(row['total_units']):,}), "
            f"and product mix ({int(row['unique_items'])} items) detected by IsolationForest.",
        )

    tx_anoms = invoices.loc[invoices["is_anomaly"]].copy()
    if not tx_anoms.empty:
        classified = tx_anoms.apply(_classify_invoice_anomaly, axis=1)
        tx_anoms["anomaly_category"] = [c[0] for c in classified]
        tx_anoms["explanation"] = [c[1] for c in classified]
        tx_anoms = tx_anoms.sort_values("anomaly_score", ascending=False).reset_index(drop=True)
    else:
        tx_anoms["anomaly_category"] = pd.Series(dtype="object")
        tx_anoms["explanation"] = pd.Series(dtype="object")

    dq_suspects = int(
        tx_anoms["anomaly_category"].str.contains("Data-Quality", na=False).sum()
    ) if not tx_anoms.empty else 0

    summary = {
        "days_analyzed": int(len(daily)),
        "revenue_anomalies_count": int(len(rev_anomalies)),
        "revenue_spikes": int((rev_anomalies["deviation_pct"] > 0).sum()) if not rev_anomalies.empty else 0,
        "revenue_drops": int((rev_anomalies["deviation_pct"] < 0).sum()) if not rev_anomalies.empty else 0,
        "invoices_analyzed": int(len(invoices)),
        "transaction_anomalies_count": int(len(tx_anoms)),
        "potential_data_quality_flags": dq_suspects,
    }

    logger.info(
        "Anomaly detection complete: %d revenue anomalies (%d days), %d invoice anomalies (%d DQ flags).",
        summary["revenue_anomalies_count"],
        summary["days_analyzed"],
        summary["transaction_anomalies_count"],
        dq_suspects,
    )

    return AnomalyDetectionResult(
        daily_series=daily,
        revenue_anomalies=rev_anomalies,
        transaction_anomalies=tx_anoms,
        summary=summary,
    )
