"""Module 4: K-Means Customer Segmentation with Elbow & Silhouette Analysis.

All cluster profiles, silhouette scores, inertia values, and descriptions are
computed directly from the actual RFM customer feature matrix using Scikit-learn.
"""

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.config import KMEANS_MODEL_PATH
from src.logger import get_logger

logger = get_logger("cba.segmentation")


@dataclass
class SegmentationResult:
    """Container for fitted K-Means clustering outputs and real evaluation metrics."""

    clustered_df: pd.DataFrame
    cluster_summary: pd.DataFrame
    k_evaluation: pd.DataFrame
    selected_k: int
    optimal_k: int
    inertia: float
    silhouette: float
    pca_explained_variance_pct: float
    cluster_descriptions: Dict[int, str]
    feature_cols: List[str]
    log_transform: bool
    model: KMeans
    scaler: StandardScaler
    pca: PCA


def _prepare_features(
    rfm_df: pd.DataFrame,
    feature_cols: List[str],
    log_transform: bool = True,
) -> Tuple[np.ndarray, StandardScaler]:
    """Extract, optionally log-transform, and standardize clustering features."""
    X_raw = rfm_df[feature_cols].astype(float).copy()
    if X_raw.isna().any().any():
        raise ValueError("RFM features contain NaN values; clean data before clustering.")

    if log_transform:
        X_raw = np.log1p(X_raw.clip(lower=0))

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw.to_numpy())
    return X_scaled, scaler


def evaluate_k_range(
    X_scaled: np.ndarray,
    k_min: int = 2,
    k_max: int = 8,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, int]:
    """Compute Elbow inertia and Silhouette score across k_min..k_max."""
    n_samples = X_scaled.shape[0]
    if n_samples < 3:
        raise ValueError("Need at least 3 customers to run K-Means evaluation.")

    upper_k = min(int(k_max), n_samples - 1)
    lower_k = max(2, min(int(k_min), upper_k))

    # Subsample silhouette computation only when very large for interactive responsiveness.
    sample_size = min(n_samples, 5000) if n_samples > 5000 else None

    rows = []
    for k in range(lower_k, upper_k + 1):
        km = KMeans(n_clusters=k, n_init=10, random_state=random_state)
        labels = km.fit_predict(X_scaled)
        n_unique = len(set(labels))
        sil = (
            float(
                silhouette_score(
                    X_scaled,
                    labels,
                    sample_size=sample_size,
                    random_state=random_state,
                )
            )
            if 1 < n_unique < n_samples
            else np.nan
        )
        rows.append(
            {
                "k": int(k),
                "inertia": round(float(km.inertia_), 2),
                "silhouette_score": round(sil, 4) if pd.notna(sil) else np.nan,
            }
        )

    eval_df = pd.DataFrame(rows)
    valid = eval_df.dropna(subset=["silhouette_score"])
    optimal_k = (
        int(valid.loc[valid["silhouette_score"].idxmax(), "k"])
        if not valid.empty
        else lower_k
    )
    return eval_df, optimal_k


def _generate_cluster_label_and_description(
    row: pd.Series,
    medians: Dict[str, float],
    total_revenue: float,
) -> Tuple[str, str]:
    """Build a strictly data-driven cluster label and description vs dataset medians."""
    r_val = float(row["avg_recency"])
    f_val = float(row["avg_frequency"])
    m_val = float(row["avg_monetary"])
    rev_share = (float(row["total_revenue"]) / total_revenue * 100.0) if total_revenue > 0 else 0.0

    r_recent = r_val <= medians["recency"]
    f_high = f_val >= medians["frequency"]
    m_high = m_val >= medians["monetary"]

    if r_recent and f_high and m_high:
        label = "High-Value Loyalists"
        action = "Prioritize VIP perks, early access, and referral incentives."
    elif r_recent and m_high:
        label = "High-Spend Recent Buyers"
        action = "Encourage repeat cadence with curated replenishment and bundles."
    elif r_recent and f_high:
        label = "Active Frequent Shoppers"
        action = "Increase basket value through targeted cross-selling recommendations."
    elif r_recent:
        label = "Recent / Developing Buyers"
        action = "Nurture onboarding and second-purchase conversion campaigns."
    elif f_high and m_high:
        label = "At-Risk High-Value"
        action = "Deploy win-back offers and personalized outreach immediately."
    elif f_high or m_high:
        label = "Lapsing Mid-Value"
        action = "Re-engage with reminders based on past favourite categories."
    else:
        label = "Inactive / Low-Value"
        action = "Test low-cost reactivation messages or keep in passive audience."

    desc = (
        f"Represents {int(row['customers']):,} customers ({row['customer_pct']:.1f}% of base) "
        f"contributing {rev_share:.1f}% of total revenue. "
        f"Avg Recency: {r_val:.1f} days (median {medians['recency']:.1f}), "
        f"Avg Frequency: {f_val:.2f} orders (median {medians['frequency']:.1f}), "
        f"Avg Monetary: {m_val:,.2f} (median {medians['monetary']:,.2f}). "
        f"Recommended focus: {action}"
    )
    return label, desc


def run_kmeans_segmentation(
    rfm_df: pd.DataFrame,
    n_clusters: Optional[int] = None,
    k_min: int = 2,
    k_max: int = 8,
    log_transform: bool = True,
    random_state: int = 42,
    save_model: bool = False,
) -> SegmentationResult:
    """Fit K-Means on RFM features, evaluate elbow & silhouette, and profile clusters."""
    if rfm_df is None or rfm_df.empty:
        raise ValueError("RFM DataFrame is empty; compute RFM before clustering.")

    feature_cols = ["recency", "frequency", "monetary"]
    for col in feature_cols:
        if col not in rfm_df.columns:
            raise ValueError(f"Missing required column '{col}' for clustering.")

    X_scaled, scaler = _prepare_features(rfm_df, feature_cols, log_transform=log_transform)
    eval_df, optimal_k = evaluate_k_range(
        X_scaled, k_min=k_min, k_max=k_max, random_state=random_state
    )

    selected_k = int(n_clusters) if n_clusters is not None else optimal_k
    selected_k = max(2, min(selected_k, len(rfm_df) - 1))

    model = KMeans(n_clusters=selected_k, n_init=15, random_state=random_state)
    labels = model.fit_predict(X_scaled)

    sample_size = min(len(rfm_df), 5000) if len(rfm_df) > 5000 else None
    sil_score = (
        float(
            silhouette_score(
                X_scaled,
                labels,
                sample_size=sample_size,
                random_state=random_state,
            )
        )
        if len(set(labels)) > 1
        else 0.0
    )

    # 2D PCA projection for cluster scatter visualization.
    pca = PCA(n_components=2, random_state=random_state)
    coords = pca.fit_transform(X_scaled)
    explained_pct = float(np.sum(pca.explained_variance_ratio_) * 100.0)

    clustered = rfm_df.copy()
    clustered["cluster_id"] = labels.astype("int64")
    clustered["pca_1"] = coords[:, 0]
    clustered["pca_2"] = coords[:, 1]

    summary = (
        clustered.groupby("cluster_id", as_index=False)
        .agg(
            customers=("customer_id", "count"),
            avg_recency=("recency", "mean"),
            avg_frequency=("frequency", "mean"),
            avg_monetary=("monetary", "mean"),
            median_monetary=("monetary", "median"),
            total_revenue=("monetary", "sum"),
        )
        .sort_values("total_revenue", ascending=False)
        .reset_index(drop=True)
    )
    total_customers = int(summary["customers"].sum())
    total_revenue = float(summary["total_revenue"].sum())
    summary["customer_pct"] = (
        summary["customers"] / total_customers * 100.0 if total_customers > 0 else 0.0
    )
    summary["revenue_pct"] = (
        summary["total_revenue"] / total_revenue * 100.0 if total_revenue > 0 else 0.0
    )

    medians = {
        "recency": float(rfm_df["recency"].median()),
        "frequency": float(rfm_df["frequency"].median()),
        "monetary": float(rfm_df["monetary"].median()),
    }

    label_map: Dict[int, str] = {}
    used_counts: Dict[str, int] = {}
    descriptions: Dict[int, str] = {}

    for row in summary.itertuples(index=False):
        cid = int(row.cluster_id)
        base_label, desc = _generate_cluster_label_and_description(
            pd.Series(row._asdict()), medians, total_revenue
        )
        used_counts[base_label] = used_counts.get(base_label, 0) + 1
        final_label = (
            base_label
            if used_counts[base_label] == 1
            else f"{base_label} ({used_counts[base_label]})"
        )
        label_map[cid] = final_label
        descriptions[cid] = desc

    summary["cluster_label"] = summary["cluster_id"].map(label_map)
    clustered["cluster_label"] = clustered["cluster_id"].map(label_map)

    result = SegmentationResult(
        clustered_df=clustered,
        cluster_summary=summary,
        k_evaluation=eval_df,
        selected_k=selected_k,
        optimal_k=optimal_k,
        inertia=round(float(model.inertia_), 2),
        silhouette=round(sil_score, 4),
        pca_explained_variance_pct=round(explained_pct, 2),
        cluster_descriptions=descriptions,
        feature_cols=feature_cols,
        log_transform=log_transform,
        model=model,
        scaler=scaler,
        pca=pca,
    )

    if save_model:
        save_segmentation_artifact(result)

    logger.info(
        "K-Means segmentation complete: k=%d (optimal=%d), silhouette=%.4f, inertia=%.2f, PCA=%.1f%%",
        selected_k,
        optimal_k,
        sil_score,
        result.inertia,
        explained_pct,
    )
    return result


def save_segmentation_artifact(
    result: SegmentationResult,
    path: Path = KMEANS_MODEL_PATH,
) -> Path:
    """Persist fitted K-Means model, scaler, PCA, and evaluation metadata via joblib."""
    path.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "model": result.model,
        "scaler": result.scaler,
        "pca": result.pca,
        "feature_cols": result.feature_cols,
        "log_transform": result.log_transform,
        "selected_k": result.selected_k,
        "optimal_k": result.optimal_k,
        "silhouette": result.silhouette,
        "inertia": result.inertia,
        "saved_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
    }
    joblib.dump(artifact, path)
    logger.info("Saved K-Means artifact to %s", path)
    return path


def load_segmentation_artifact(path: Path = KMEANS_MODEL_PATH) -> Optional[Dict[str, object]]:
    """Load a previously saved K-Means artifact safely if it exists."""
    if not path.exists():
        return None
    try:
        return joblib.load(path)
    except Exception as exc:
        logger.error("Failed to load K-Means artifact from %s: %s", path, exc)
        return None
