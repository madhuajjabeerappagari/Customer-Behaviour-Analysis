"""Item-Based Collaborative Filtering & Hybrid Product Similarity Engine.

Constructs a sparse CSR customer-by-product matrix from real purchase history and
computes cosine similarity between items using Scikit-learn. Integrates cleanly
with existing Apriori association rules while filtering out already-purchased items.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity

from src.logger import get_logger

logger = get_logger("cba.cf")


@dataclass
class ItemCFModel:
    """Fitted sparse Item-Based Collaborative Filtering similarity index."""

    product_names: List[str]
    product_index: Dict[str, int]
    similarity_matrix: np.ndarray
    item_buyer_counts: Dict[str, int]
    n_customers: int
    n_products: int


def build_item_cf_model(
    df: pd.DataFrame,
    max_products: int = 400,
    min_buyers: int = 3,
    use_binary: bool = True,
) -> ItemCFModel:
    """Build a cosine-similarity item-item model from genuine customer transactions."""
    if df is None or df.empty:
        raise ValueError("Transaction dataset is empty; cannot build collaborative filtering model.")

    work = df[["customer_id", "description", "quantity"]].copy()
    work["customer_id"] = work["customer_id"].astype(str)
    work["description"] = work["description"].astype(str).str.strip()

    buyer_counts = work.groupby("description")["customer_id"].nunique().sort_values(ascending=False)
    eligible = buyer_counts[buyer_counts >= max(1, int(min_buyers))]
    if eligible.empty:
        eligible = buyer_counts

    top_products = eligible.head(int(max_products)).index.tolist()
    filtered = work.loc[work["description"].isin(top_products)]

    cust_codes = pd.Categorical(filtered["customer_id"])
    prod_codes = pd.Categorical(filtered["description"], categories=top_products)

    if use_binary:
        # Deduplicate customer-product pairs so repeat orders don't dominate similarity.
        pairs = pd.DataFrame({"c": cust_codes.codes, "p": prod_codes.codes}).drop_duplicates()
        values = np.ones(len(pairs), dtype=np.float32)
        rows = pairs["p"].to_numpy()
        cols = pairs["c"].to_numpy()
    else:
        grouped = filtered.groupby(["description", "customer_id"], as_index=False)["quantity"].sum()
        p_idx = pd.Categorical(grouped["description"], categories=top_products).codes
        c_idx = pd.Categorical(grouped["customer_id"]).codes
        values = np.log1p(grouped["quantity"].clip(lower=0)).to_numpy(dtype=np.float32)
        rows = p_idx
        cols = c_idx

    n_products = len(top_products)
    n_customers = int(cols.max()) + 1 if len(cols) > 0 else 0

    item_user_mat = csr_matrix((values, (rows, cols)), shape=(n_products, max(1, n_customers)))
    sim_mat = cosine_similarity(item_user_mat, dense_output=True).astype(np.float32)
    np.fill_diagonal(sim_mat, 0.0)

    logger.info(
        "Built Item-CF similarity matrix: %d products x %d customers.",
        n_products,
        n_customers,
    )

    return ItemCFModel(
        product_names=top_products,
        product_index={name: idx for idx, name in enumerate(top_products)},
        similarity_matrix=sim_mat,
        item_buyer_counts={str(k): int(v) for k, v in buyer_counts.items()},
        n_customers=n_customers,
        n_products=n_products,
    )


def get_similar_products(
    product_name: str,
    cf_model: ItemCFModel,
    top_n: int = 8,
    exclude_items: Optional[set[str]] = None,
) -> List[Dict[str, object]]:
    """Return most similar products based on shared customer purchase patterns."""
    target = str(product_name).strip()
    if cf_model is None or target not in cf_model.product_index:
        return []

    idx = cf_model.product_index[target]
    scores = cf_model.similarity_matrix[idx]
    ranked_indices = np.argsort(scores)[::-1]
    excluded = (exclude_items or set()) | {target}

    results: List[Dict[str, object]] = []
    for cand_idx in ranked_indices:
        sim = float(scores[cand_idx])
        if sim <= 0:
            break
        cand_name = cf_model.product_names[int(cand_idx)]
        if cand_name in excluded:
            continue
        results.append(
            {
                "product": cand_name,
                "method": "Item-Based CF (Cosine Similarity)",
                "similarity": round(sim, 4),
                "score": round(sim, 4),
                "buyers": cf_model.item_buyer_counts.get(cand_name, 0),
                "reason": (
                    f"Strong buyer overlap with '{target}' (cosine similarity {sim:.3f}, "
                    f"purchased by {cf_model.item_buyer_counts.get(cand_name, 0):,} unique customers)."
                ),
            }
        )
        if len(results) >= int(top_n):
            break
    return results


def get_hybrid_recommendations(
    customer_id: str,
    transactions_df: pd.DataFrame,
    cf_model: ItemCFModel,
    rules_df: Optional[pd.DataFrame] = None,
    top_n: int = 8,
    cf_weight: float = 0.55,
    rule_weight: float = 0.45,
    exclude_purchased: bool = True,
) -> Dict[str, object]:
    """Combine Item-Based CF similarity + Apriori association rules for a customer."""
    cid = str(customer_id).strip()
    cust_tx = transactions_df.loc[transactions_df["customer_id"].astype(str) == cid]
    if cust_tx.empty:
        return {
            "customer_id": cid,
            "purchased_count": 0,
            "recommendations": [],
            "message": f"No purchase history found for customer '{cid}'.",
        }

    item_orders = cust_tx.groupby("description")["invoice_no"].nunique().sort_values(ascending=False)
    purchased_set = set(item_orders.index.astype(str))
    excluded = purchased_set if exclude_purchased else set()

    combined: Dict[str, Dict[str, object]] = {}

    # 1. Item-Based CF scores summed across customer's seed history
    seed_items = [str(p) for p in item_orders.head(15).index if str(p) in cf_model.product_index]
    for seed in seed_items:
        sims = get_similar_products(seed, cf_model, top_n=12, exclude_items=excluded)
        for s in sims:
            prod = str(s["product"])
            if prod not in combined:
                combined[prod] = {
                    "product": prod,
                    "cf_score": 0.0,
                    "rule_score": 0.0,
                    "sources": set(),
                    "cf_trigger": seed,
                    "rule_detail": "",
                }
            if float(s["similarity"]) > combined[prod]["cf_score"]:
                combined[prod]["cf_score"] = float(s["similarity"])
                combined[prod]["cf_trigger"] = seed
            combined[prod]["sources"].add("Item-CF")

    # 2. Apriori Association Rule scores
    if rules_df is not None and not rules_df.empty and "antecedents" in rules_df.columns:
        max_lift = max(float(rules_df["lift"].max()), 1.0)
        for row in rules_df.itertuples(index=False):
            ant_set = {str(x) for x in row.antecedents}
            hit = ant_set & purchased_set
            if not hit:
                continue
            norm_rule_score = min(1.0, (float(row.lift) / max_lift) * 0.55 + float(row.confidence) * 0.45)
            for item in sorted(str(x) for x in row.consequents):
                if item in excluded:
                    continue
                if item not in combined:
                    combined[item] = {
                        "product": item,
                        "cf_score": 0.0,
                        "rule_score": 0.0,
                        "sources": set(),
                        "cf_trigger": "",
                        "rule_detail": "",
                    }
                if norm_rule_score > combined[item]["rule_score"]:
                    combined[item]["rule_score"] = norm_rule_score
                    trigger_lbl = ", ".join(sorted(hit)[:2])
                    combined[item]["rule_detail"] = (
                        f"Apriori rule from '{trigger_lbl}' ({row.confidence:.0%} conf, {row.lift:.1f}x lift)"
                    )
                combined[item]["sources"].add("Apriori")

    recs: List[Dict[str, object]] = []
    for prod, info in combined.items():
        hybrid_score = cf_weight * info["cf_score"] + rule_weight * info["rule_score"]
        parts = []
        if info["cf_score"] > 0:
            parts.append(
                f"Similar to '{info['cf_trigger']}' (cosine similarity {info['cf_score']:.3f})"
            )
        if info["rule_detail"]:
            parts.append(info["rule_detail"])
        method = "Hybrid (CF + Apriori)" if len(info["sources"]) == 2 else (
            "Item-Based CF" if "Item-CF" in info["sources"] else "Apriori Rule"
        )
        recs.append(
            {
                "product": prod,
                "method": method,
                "hybrid_score": round(float(hybrid_score), 4),
                "cf_similarity": round(float(info["cf_score"]), 4),
                "rule_score": round(float(info["rule_score"]), 4),
                "reason": " | ".join(parts),
            }
        )

    recs.sort(key=lambda r: float(r["hybrid_score"]), reverse=True)
    return {
        "customer_id": cid,
        "purchased_count": int(len(purchased_set)),
        "recommendations": recs[: int(top_n)],
        "message": "" if recs else "No unpurchased hybrid recommendations matched this customer's history.",
    }
