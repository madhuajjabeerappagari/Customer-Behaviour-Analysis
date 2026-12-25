"""Customer Lifetime Value (CLV) Prediction using leakage-free temporal modeling.

Methodology:
1. Temporal split: Features are computed strictly from transactions <= cutoff_date
   (max_date - horizon_days). Target y is actual revenue generated strictly inside
   (cutoff_date, max_date]. Zero future data leaks into training features.
2. Evaluates Ridge Regression, Random Forest, and Gradient Boosting on a holdout
   test set (MAE, RMSE, R², Spearman rank correlation).
3. Retrains the selected best model on the full historical window to estimate
   forward horizon_days CLV for all customers (clearly flagged as estimates).
"""

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import CLV_MODEL_PATH
from src.logger import get_logger

logger = get_logger("cba.clv")

CLV_FEATURE_COLS = [
    "recency_days",
    "frequency",
    "monetary",
    "avg_order_value",
    "tenure_days",
    "avg_interpurchase_days",
    "unique_products",
    "total_units",
    "spend_last_30d",
    "spend_last_60d",
    "spend_last_90d",
    "orders_last_90d",
]


@dataclass
class CLVModelResult:
    """Outputs of leakage-free CLV model training, evaluation, and forward scoring."""

    predictions_df: pd.DataFrame
    holdout_df: pd.DataFrame
    model_comparison: pd.DataFrame
    feature_importance: pd.DataFrame
    segment_summary: pd.DataFrame
    best_model_name: str
    metrics: Dict[str, float]
    horizon_days: int
    cutoff_date: str
    max_date: str
    model_artifact_path: str
    limitations: str


def build_customer_features(df: pd.DataFrame, cutoff_date: pd.Timestamp) -> pd.DataFrame:
    """Compute strictly backward-looking customer features using data <= cutoff_date."""
    obs = df.loc[df["invoice_date"] <= cutoff_date].copy()
    if obs.empty:
        return pd.DataFrame(columns=["customer_id"] + CLV_FEATURE_COLS)

    agg = (
        obs.groupby("customer_id", as_index=False)
        .agg(
            last_purchase=("invoice_date", "max"),
            first_purchase=("invoice_date", "min"),
            frequency=("invoice_no", "nunique"),
            monetary=("total_price", "sum"),
            unique_products=("description", "nunique"),
            total_units=("quantity", "sum"),
        )
    )
    agg["recency_days"] = (cutoff_date - agg["last_purchase"]).dt.days.clip(lower=0).astype(float)
    agg["tenure_days"] = (cutoff_date - agg["first_purchase"]).dt.days.clip(lower=0).astype(float)
    agg["avg_order_value"] = np.where(
        agg["frequency"] > 0, agg["monetary"] / agg["frequency"], 0.0
    )
    lifespan = (agg["last_purchase"] - agg["first_purchase"]).dt.days.clip(lower=0)
    # Single-order buyers receive sentinel = tenure_days + 30 (no repeat yet)
    agg["avg_interpurchase_days"] = np.where(
        agg["frequency"] > 1,
        lifespan / (agg["frequency"] - 1),
        agg["tenure_days"] + 30.0,
    )

    for days, col in [(30, "spend_last_30d"), (60, "spend_last_60d"), (90, "spend_last_90d")]:
        win_start = cutoff_date - pd.Timedelta(days=days)
        sub = obs.loc[obs["invoice_date"] > win_start]
        sp = sub.groupby("customer_id")["total_price"].sum().rename(col)
        agg = agg.merge(sp, on="customer_id", how="left")
        agg[col] = agg[col].fillna(0.0)

    win_90 = obs.loc[obs["invoice_date"] > cutoff_date - pd.Timedelta(days=90)]
    ord_90 = win_90.groupby("customer_id")["invoice_no"].nunique().rename("orders_last_90d")
    agg = agg.merge(ord_90, on="customer_id", how="left")
    agg["orders_last_90d"] = agg["orders_last_90d"].fillna(0.0)

    agg["customer_id"] = agg["customer_id"].astype(str)
    return agg[["customer_id"] + CLV_FEATURE_COLS].copy()


def _extract_feature_importance(model: object, feature_names: List[str]) -> pd.DataFrame:
    if isinstance(model, Pipeline):
        est = model.named_steps.get("model")
        if est is not None and hasattr(est, "coef_"):
            imp = np.abs(np.ravel(est.coef_))
        else:
            imp = np.zeros(len(feature_names))
    elif hasattr(model, "feature_importances_"):
        imp = np.asarray(model.feature_importances_, dtype=float)
    else:
        imp = np.zeros(len(feature_names))

    total = imp.sum()
    norm = (imp / total * 100.0) if total > 0 else imp
    return (
        pd.DataFrame({"feature": feature_names, "importance_pct": np.round(norm, 2)})
        .sort_values("importance_pct", ascending=False)
        .reset_index(drop=True)
    )


def _categorize_clv_segments(values: pd.Series) -> pd.Series:
    if len(values) < 4 or values.nunique() == 1:
        return pd.Series("Standard Value", index=values.index)
    q90 = values.quantile(0.90)
    q70 = values.quantile(0.70)
    q40 = values.quantile(0.40)

    def _label(v: float) -> str:
        if v >= q90:
            return "VIP (Top 10%)"
        if v >= q70:
            return "High Value"
        if v >= q40:
            return "Medium Value"
        return "Low Value"

    return values.apply(_label)


def train_and_predict_clv(
    df: pd.DataFrame,
    horizon_days: int = 90,
    test_size: float = 0.25,
    random_state: int = 42,
    save_model: bool = True,
) -> CLVModelResult:
    """Train leakage-free CLV models, evaluate on holdout, and score all customers."""
    if df is None or df.empty:
        raise ValueError("Transaction dataset is empty; cannot train CLV model.")

    work = df.copy()
    work["invoice_date"] = pd.to_datetime(work["invoice_date"], errors="coerce")
    work = work.dropna(subset=["invoice_date"])
    if "total_price" not in work.columns:
        work["total_price"] = work["quantity"] * work["unit_price"]
    work["customer_id"] = work["customer_id"].astype(str)

    min_date = work["invoice_date"].min()
    max_date = work["invoice_date"].max()
    total_span_days = (max_date - min_date).days
    effective_horizon = int(min(max(14, horizon_days), max(14, total_span_days // 3)))
    cutoff_date = max_date - pd.Timedelta(days=effective_horizon)

    features_obs = build_customer_features(work, cutoff_date)
    if len(features_obs) < 15:
        raise ValueError(
            f"Need at least 15 customers observed before {cutoff_date.date()} to train CLV model."
        )

    # Strictly future target window: (cutoff_date, max_date]
    future = work.loc[work["invoice_date"] > cutoff_date]
    target_series = future.groupby("customer_id")["total_price"].sum().rename("actual_future_clv")

    dataset = features_obs.merge(target_series, on="customer_id", how="left")
    dataset["actual_future_clv"] = dataset["actual_future_clv"].fillna(0.0).clip(lower=0.0)

    X = dataset[CLV_FEATURE_COLS].astype(float)
    y = dataset["actual_future_clv"].astype(float)
    y_log = np.log1p(y)

    X_train, X_test, y_train_log, y_test_log, y_train_raw, y_test_raw, idx_train, idx_test = (
        train_test_split(
            X,
            y_log,
            y,
            dataset.index,
            test_size=test_size,
            random_state=random_state,
        )
    )

    candidates = {
        "Ridge Regression": Pipeline(
            [("scaler", StandardScaler()), ("model", Ridge(alpha=5.0))]
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=160,
            max_depth=8,
            min_samples_leaf=5,
            random_state=random_state,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=140,
            learning_rate=0.06,
            max_depth=3,
            subsample=0.85,
            random_state=random_state,
        ),
    }

    comp_rows = []
    fitted_models = {}
    holdout_preds = {}

    for name, est in candidates.items():
        est.fit(X_train, y_train_log)
        pred_log = est.predict(X_test)
        # Clip log prediction conservatively to avoid explosive expm1 on linear extrapolation
        max_log_cap = float(np.log1p(max(y_train_raw.max() * 1.5, 1.0)))
        pred_raw = np.expm1(np.clip(pred_log, 0.0, max_log_cap))

        mae = float(mean_absolute_error(y_test_raw, pred_raw))
        rmse = float(np.sqrt(mean_squared_error(y_test_raw, pred_raw)))
        r2 = float(r2_score(y_test_raw, pred_raw)) if len(y_test_raw) > 1 else 0.0
        sp_corr = spearmanr(y_test_raw, pred_raw).statistic
        sp_corr = float(sp_corr) if pd.notna(sp_corr) else 0.0

        comp_rows.append(
            {
                "model": name,
                "mae": round(mae, 2),
                "rmse": round(rmse, 2),
                "r2_score": round(r2, 4),
                "spearman_corr": round(sp_corr, 4),
            }
        )
        fitted_models[name] = est
        holdout_preds[name] = pred_raw

    comp_df = pd.DataFrame(comp_rows).sort_values("rmse", ascending=True).reset_index(drop=True)
    best_name = str(comp_df.iloc[0]["model"])
    best_metrics = {
        "mae": float(comp_df.iloc[0]["mae"]),
        "rmse": float(comp_df.iloc[0]["rmse"]),
        "r2_score": float(comp_df.iloc[0]["r2_score"]),
        "spearman_corr": float(comp_df.iloc[0]["spearman_corr"]),
        "train_customers": int(len(X_train)),
        "test_customers": int(len(X_test)),
    }

    holdout_df = pd.DataFrame(
        {
            "customer_id": dataset.loc[idx_test, "customer_id"].values,
            "historical_spend": dataset.loc[idx_test, "monetary"].round(2).values,
            "actual_future_clv": y_test_raw.round(2).values,
            "predicted_future_clv": np.round(holdout_preds[best_name], 2),
        }
    )
    holdout_df["error"] = (holdout_df["predicted_future_clv"] - holdout_df["actual_future_clv"]).round(2)

    feat_imp = _extract_feature_importance(fitted_models[best_name], CLV_FEATURE_COLS)

    # Retrain winning model architecture on full observation window up to cutoff for scoring
    # (target is strictly future spend observed in real data; then apply to current features up to max_date)
    final_model = candidates[best_name]
    final_model.fit(X, y_log)

    current_features = build_customer_features(work, max_date)
    full_cap = float(np.log1p(max(y.max() * 1.5, 1.0)))
    forward_pred_raw = np.expm1(
        np.clip(final_model.predict(current_features[CLV_FEATURE_COLS].astype(float)), 0.0, full_cap)
    )

    preds_df = current_features[
        ["customer_id", "recency_days", "frequency", "monetary", "avg_order_value", "tenure_days"]
    ].copy()
    preds_df = preds_df.rename(
        columns={"monetary": "historical_spend", "frequency": "historical_orders"}
    )
    preds_df["predicted_next_horizon_clv"] = np.round(forward_pred_raw, 2)
    preds_df["estimated_total_clv"] = (
        preds_df["historical_spend"] + preds_df["predicted_next_horizon_clv"]
    ).round(2)
    preds_df["clv_segment"] = _categorize_clv_segments(preds_df["predicted_next_horizon_clv"])
    preds_df = preds_df.sort_values("predicted_next_horizon_clv", ascending=False).reset_index(drop=True)

    seg_order = ["VIP (Top 10%)", "High Value", "Medium Value", "Low Value", "Standard Value"]
    seg_summary = (
        preds_df.groupby("clv_segment", as_index=False)
        .agg(
            customers=("customer_id", "count"),
            avg_historical_spend=("historical_spend", "mean"),
            avg_predicted_clv=("predicted_next_horizon_clv", "mean"),
            total_predicted_clv=("predicted_next_horizon_clv", "sum"),
        )
    )
    seg_summary["_ord"] = seg_summary["clv_segment"].apply(
        lambda s: seg_order.index(s) if s in seg_order else 99
    )
    seg_summary = seg_summary.sort_values("_ord").drop(columns=["_ord"]).reset_index(drop=True)
    tot_pred = seg_summary["total_predicted_clv"].sum()
    seg_summary["predicted_share_pct"] = (
        (seg_summary["total_predicted_clv"] / tot_pred * 100.0).round(2) if tot_pred > 0 else 0.0
    )

    artifact_path = ""
    if save_model:
        CLV_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "model": final_model,
                "best_model_name": best_name,
                "feature_cols": CLV_FEATURE_COLS,
                "horizon_days": effective_horizon,
                "metrics": best_metrics,
                "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            },
            CLV_MODEL_PATH,
        )
        artifact_path = str(CLV_MODEL_PATH)

    limitations = (
        f"Predictions estimate expected spend over the next {effective_horizon} days using a "
        f"temporal cutoff ({cutoff_date.strftime('%Y-%m-%d')}) trained on historical patterns only. "
        "Because the dataset covers a single year, strong seasonal spikes (e.g., Q4 holiday shopping) "
        "and occasional wholesale bulk orders introduce variance in individual dollar forecasts."
    )

    logger.info(
        "CLV model trained: best=%s, RMSE=%.2f, MAE=%.2f, R2=%.4f, Spearman=%.4f",
        best_name,
        best_metrics["rmse"],
        best_metrics["mae"],
        best_metrics["r2_score"],
        best_metrics["spearman_corr"],
    )

    return CLVModelResult(
        predictions_df=preds_df,
        holdout_df=holdout_df,
        model_comparison=comp_df,
        feature_importance=feat_imp,
        segment_summary=seg_summary,
        best_model_name=best_name,
        metrics=best_metrics,
        horizon_days=effective_horizon,
        cutoff_date=cutoff_date.strftime("%Y-%m-%d"),
        max_date=max_date.strftime("%Y-%m-%d"),
        model_artifact_path=artifact_path,
        limitations=limitations,
    )
