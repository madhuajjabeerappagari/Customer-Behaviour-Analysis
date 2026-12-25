"""Supervised Customer Churn / Inactivity Risk Prediction (leakage-free).

Churn Definition (documented proxy for non-contractual retail):
- Observation window: transactions <= cutoff_date (max_date - inactivity_days).
- Label churned = 1 if customer makes ZERO purchases in (cutoff_date, max_date].
- Label churned = 0 if customer returns with >= 1 purchase in (cutoff_date, max_date].

Clearly documents dataset limitations (1-year span, seasonal buyers, right-censoring).
"""

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import CHURN_MODEL_PATH
from src.logger import get_logger
from src.models.clv_model import CLV_FEATURE_COLS, build_customer_features

logger = get_logger("cba.churn")

RETENTION_STRATEGIES: Dict[str, str] = {
    "High Risk": (
        "Launch urgent win-back outreach: personalized incentive, reminder of previously purchased "
        "items, and frictionless reorder link. Prioritize highest historical spenders first."
    ),
    "Medium Risk": (
        "Run targeted re-engagement campaigns using cross-sell recommendations aligned with past "
        "basket categories and time-limited loyalty points."
    ),
    "Low Risk": (
        "Maintain retention momentum with VIP perks, early access to new/seasonal products, "
        "and referral rewards rather than heavy discounting."
    ),
}


@dataclass
class ChurnModelResult:
    """Outputs of leakage-free churn risk classification and evaluation."""

    predictions_df: pd.DataFrame
    model_comparison: pd.DataFrame
    confusion_mat: np.ndarray
    roc_curve_df: pd.DataFrame
    feature_importance: pd.DataFrame
    risk_summary: pd.DataFrame
    best_model_name: str
    metrics: Dict[str, float | int]
    inactivity_days: int
    cutoff_date: str
    max_date: str
    base_churn_rate_pct: float
    model_artifact_path: str
    limitations: str


def _extract_clf_importance(model: object, feature_names: List[str]) -> pd.DataFrame:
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


def _assign_risk_group(prob: float) -> str:
    if prob >= 0.65:
        return "High Risk"
    if prob >= 0.35:
        return "Medium Risk"
    return "Low Risk"


def train_and_predict_churn(
    df: pd.DataFrame,
    inactivity_days: int = 90,
    test_size: float = 0.25,
    random_state: int = 42,
    save_model: bool = True,
) -> ChurnModelResult:
    """Train leakage-free churn classifiers, evaluate metrics, and score customers."""
    if df is None or df.empty:
        raise ValueError("Transaction dataset is empty; cannot train churn model.")

    work = df.copy()
    work["invoice_date"] = pd.to_datetime(work["invoice_date"], errors="coerce")
    work = work.dropna(subset=["invoice_date"])
    if "total_price" not in work.columns:
        work["total_price"] = work["quantity"] * work["unit_price"]
    work["customer_id"] = work["customer_id"].astype(str)

    min_date = work["invoice_date"].min()
    max_date = work["invoice_date"].max()
    total_span_days = (max_date - min_date).days
    effective_window = int(min(max(14, inactivity_days), max(14, total_span_days // 3)))
    cutoff_date = max_date - pd.Timedelta(days=effective_window)

    obs_features = build_customer_features(work, cutoff_date)
    if len(obs_features) < 15:
        raise ValueError(
            f"Need at least 15 customers observed before {cutoff_date.date()} to train churn model."
        )

    active_after = set(
        work.loc[work["invoice_date"] > cutoff_date, "customer_id"].unique()
    )
    dataset = obs_features.copy()
    dataset["churned"] = (~dataset["customer_id"].isin(active_after)).astype(int)

    if dataset["churned"].nunique() < 2:
        raise ValueError(
            f"All observed customers share the same label using a {effective_window}-day window. "
            "Adjust inactivity_days so both active and inactive classes are present."
        )

    X = dataset[CLV_FEATURE_COLS].astype(float)
    y = dataset["churned"].astype(int)
    base_churn_rate = float(y.mean() * 100.0)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    candidates = {
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=random_state)),
            ]
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=180,
            max_depth=7,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=140,
            learning_rate=0.06,
            max_depth=3,
            random_state=random_state,
        ),
    }

    comp_rows = []
    fitted = {}
    test_probs = {}
    test_preds = {}

    for name, est in candidates.items():
        est.fit(X_train, y_train)
        probs = est.predict_proba(X_test)[:, 1]
        preds = (probs >= 0.5).astype(int)

        auc = float(roc_auc_score(y_test, probs)) if y_test.nunique() > 1 else 0.5
        pr_auc = float(average_precision_score(y_test, probs)) if y_test.nunique() > 1 else 0.0
        prec = float(precision_score(y_test, preds, zero_division=0))
        rec = float(recall_score(y_test, preds, zero_division=0))
        f1 = float(f1_score(y_test, preds, zero_division=0))

        comp_rows.append(
            {
                "model": name,
                "roc_auc": round(auc, 4),
                "pr_auc": round(pr_auc, 4),
                "f1_score": round(f1, 4),
                "precision": round(prec, 4),
                "recall": round(rec, 4),
            }
        )
        fitted[name] = est
        test_probs[name] = probs
        test_preds[name] = preds

    comp_df = pd.DataFrame(comp_rows).sort_values("roc_auc", ascending=False).reset_index(drop=True)
    best_name = str(comp_df.iloc[0]["model"])
    cm = confusion_matrix(y_test, test_preds[best_name], labels=[0, 1])

    fpr, tpr, thresholds = roc_curve(y_test, test_probs[best_name])
    roc_df = pd.DataFrame({"fpr": fpr, "tpr": tpr, "threshold": thresholds})

    best_metrics = {
        "roc_auc": float(comp_df.iloc[0]["roc_auc"]),
        "pr_auc": float(comp_df.iloc[0]["pr_auc"]),
        "f1_score": float(comp_df.iloc[0]["f1_score"]),
        "precision": float(comp_df.iloc[0]["precision"]),
        "recall": float(comp_df.iloc[0]["recall"]),
        "train_customers": int(len(X_train)),
        "test_customers": int(len(X_test)),
        "tn": int(cm[0, 0]),
        "fp": int(cm[0, 1]),
        "fn": int(cm[1, 0]),
        "tp": int(cm[1, 1]),
    }

    feat_imp = _extract_clf_importance(fitted[best_name], CLV_FEATURE_COLS)

    # Fit winning model on full labeled cutoff dataset, then score current customer state.
    final_model = candidates[best_name]
    final_model.fit(X, y)

    current_features = build_customer_features(work, max_date)
    churn_probs = final_model.predict_proba(current_features[CLV_FEATURE_COLS].astype(float))[:, 1]

    preds_df = current_features[
        ["customer_id", "recency_days", "frequency", "monetary", "avg_order_value", "tenure_days"]
    ].copy()
    preds_df["churn_probability"] = np.round(churn_probs, 4)
    preds_df["churn_risk_pct"] = np.round(churn_probs * 100.0, 1)
    preds_df["risk_group"] = preds_df["churn_probability"].apply(_assign_risk_group)
    preds_df["recommended_strategy"] = preds_df["risk_group"].map(RETENTION_STRATEGIES)
    preds_df = preds_df.sort_values("churn_probability", ascending=False).reset_index(drop=True)

    order = ["High Risk", "Medium Risk", "Low Risk"]
    risk_summary = (
        preds_df.groupby("risk_group", as_index=False)
        .agg(
            customers=("customer_id", "count"),
            avg_probability=("churn_probability", "mean"),
            avg_recency_days=("recency_days", "mean"),
            total_historical_revenue=("monetary", "sum"),
        )
    )
    risk_summary["_ord"] = risk_summary["risk_group"].apply(lambda g: order.index(g) if g in order else 99)
    risk_summary = risk_summary.sort_values("_ord").drop(columns=["_ord"]).reset_index(drop=True)
    tot_cust = risk_summary["customers"].sum()
    tot_rev = risk_summary["total_historical_revenue"].sum()
    risk_summary["customer_pct"] = (risk_summary["customers"] / tot_cust * 100.0).round(2) if tot_cust else 0.0
    risk_summary["revenue_at_risk_pct"] = (
        (risk_summary["total_historical_revenue"] / tot_rev * 100.0).round(2) if tot_rev else 0.0
    )

    artifact_path = ""
    if save_model:
        CHURN_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "model": final_model,
                "best_model_name": best_name,
                "feature_cols": CLV_FEATURE_COLS,
                "inactivity_days": effective_window,
                "metrics": best_metrics,
                "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            },
            CHURN_MODEL_PATH,
        )
        artifact_path = str(CHURN_MODEL_PATH)

    limitations = (
        f"Non-contractual retail has no explicit cancellation event, so churn is defined as "
        f"{effective_window}+ consecutive days of inactivity after {cutoff_date.strftime('%Y-%m-%d')}. "
        "Important dataset limitations: (1) UCI Online Retail covers only ~12 months (Dec 2010–Dec 2011), "
        "so annual holiday shoppers may appear inactive; (2) B2B/wholesale buyers purchase in infrequent "
        "bulk cycles; (3) right-censoring prevents observing whether recent buyers return after Dec 2011."
    )

    logger.info(
        "Churn model trained: best=%s, ROC-AUC=%.4f, F1=%.4f, Recall=%.4f, base_rate=%.1f%%",
        best_name,
        best_metrics["roc_auc"],
        best_metrics["f1_score"],
        best_metrics["recall"],
        base_churn_rate,
    )

    return ChurnModelResult(
        predictions_df=preds_df,
        model_comparison=comp_df,
        confusion_mat=cm,
        roc_curve_df=roc_df,
        feature_importance=feat_imp,
        risk_summary=risk_summary,
        best_model_name=best_name,
        metrics=best_metrics,
        inactivity_days=effective_window,
        cutoff_date=cutoff_date.strftime("%Y-%m-%d"),
        max_date=max_date.strftime("%Y-%m-%d"),
        base_churn_rate_pct=round(base_churn_rate, 2),
        model_artifact_path=artifact_path,
        limitations=limitations,
    )
