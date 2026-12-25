"""Module 6: AI-Driven Product Recommendation Engine (Transparent & Data-Grounded).

Generates explainable product suggestions strictly from actual customer history,
co-purchase frequencies, and mined association rules — never fabricated outputs.
"""

from typing import Dict, List, Optional

import pandas as pd

from src.logger import get_logger

logger = get_logger("cba.recommender")


def get_frequently_purchased_products(
    df: pd.DataFrame,
    top_n: int = 10,
) -> pd.DataFrame:
    """Return most frequently purchased products by distinct order count."""
    if df is None or df.empty:
        return pd.DataFrame()

    total_orders = int(df["invoice_no"].nunique())
    freq = (
        df.groupby("description", as_index=False)
        .agg(
            orders=("invoice_no", "nunique"),
            customers=("customer_id", "nunique"),
            units_sold=("quantity", "sum"),
            revenue=("total_price", "sum"),
            avg_price=("unit_price", "mean"),
        )
        .sort_values(["orders", "revenue"], ascending=False)
        .head(int(top_n))
        .reset_index(drop=True)
    )
    freq["order_penetration_pct"] = (
        freq["orders"] / total_orders * 100.0 if total_orders > 0 else 0.0
    )
    return freq


def get_product_recommendations(
    product_name: str,
    rules_df: Optional[pd.DataFrame],
    transactions_df: Optional[pd.DataFrame] = None,
    top_n: int = 6,
) -> List[Dict[str, object]]:
    """Recommend companion products for a selected item with clear explanations.

    Priority 1: Mined association rules where the product appears in antecedents.
    Fallback (real co-occurrence): Products most frequently bought inside the same
    invoices as `product_name` when no rule meets the active threshold.
    """
    if not product_name:
        return []

    target = product_name.strip()
    recommendations: List[Dict[str, object]] = []
    seen: set[str] = {target}

    # 1. Association-rule-based recommendations
    if rules_df is not None and not rules_df.empty and "antecedents" in rules_df.columns:
        matched = rules_df[
            rules_df["antecedents"].apply(lambda items: target in items)
        ].sort_values(["lift", "confidence", "support"], ascending=False)

        for row in matched.itertuples(index=False):
            for item in sorted(str(x) for x in row.consequents):
                if item in seen:
                    continue
                seen.add(item)
                conf_pct = float(row.confidence) * 100.0
                sup_pct = float(row.support) * 100.0
                lift_val = float(row.lift)
                recommendations.append(
                    {
                        "product": item,
                        "method": "Association Rule",
                        "score": round(lift_val * float(row.confidence), 4),
                        "support": round(float(row.support), 4),
                        "confidence": round(float(row.confidence), 4),
                        "lift": round(lift_val, 2),
                        "reason": (
                            f"Customers who buy '{target}' also buy '{item}' "
                            f"{conf_pct:.1f}% of the time (lift {lift_val:.2f}x above random, "
                            f"present in {sup_pct:.2f}% of baskets)."
                        ),
                    }
                )
                if len(recommendations) >= int(top_n):
                    return recommendations

    # 2. Direct real invoice co-occurrence fallback if rules didn't fill top_n
    if transactions_df is not None and not transactions_df.empty and len(recommendations) < int(top_n):
        target_invoices = transactions_df.loc[
            transactions_df["description"] == target, "invoice_no"
        ].unique()
        total_target_orders = len(target_invoices)

        if total_target_orders > 0:
            co_df = transactions_df.loc[
                transactions_df["invoice_no"].isin(target_invoices)
                & (~transactions_df["description"].isin(seen))
            ]
            if not co_df.empty:
                total_all_orders = int(transactions_df["invoice_no"].nunique())
                item_all_orders = transactions_df.groupby("description")["invoice_no"].nunique()
                co_counts = (
                    co_df.groupby("description")["invoice_no"]
                    .nunique()
                    .sort_values(ascending=False)
                )
                for item, co_cnt in co_counts.items():
                    if len(recommendations) >= int(top_n):
                        break
                    conf = co_cnt / total_target_orders
                    support = co_cnt / total_all_orders if total_all_orders > 0 else 0.0
                    base_prob = (
                        item_all_orders.get(item, 0) / total_all_orders
                        if total_all_orders > 0
                        else 0.0
                    )
                    lift = (conf / base_prob) if base_prob > 0 else 0.0
                    seen.add(str(item))
                    recommendations.append(
                        {
                            "product": str(item),
                            "method": "Co-Purchase History",
                            "score": round(conf * max(lift, 0.1), 4),
                            "support": round(float(support), 4),
                            "confidence": round(float(conf), 4),
                            "lift": round(float(lift), 2),
                            "reason": (
                                f"Co-purchased with '{target}' in {int(co_cnt):,} of "
                                f"{total_target_orders:,} orders ({conf * 100:.1f}% conditional rate, "
                                f"lift {lift:.2f}x)."
                            ),
                        }
                    )

    return recommendations


def get_cross_sell_opportunities(
    rules_df: Optional[pd.DataFrame],
    top_n: int = 12,
) -> pd.DataFrame:
    """Rank top cross-selling bundles from real association rules."""
    if rules_df is None or rules_df.empty:
        return pd.DataFrame()

    opps = rules_df.copy()
    opps["bundle_score"] = (opps["lift"] * opps["confidence"] * (opps["support"] ** 0.5)).round(4)
    opps["explanation"] = opps.apply(
        lambda r: (
            f"Pair '{r['antecedents_str']}' → '{r['consequents_str']}': "
            f"{r['confidence'] * 100:.1f}% buy together ({r['lift']:.2f}x lift)"
        ),
        axis=1,
    )
    cols = [
        "antecedents_str",
        "consequents_str",
        "support",
        "confidence",
        "lift",
        "bundle_score",
        "explanation",
    ]
    return (
        opps[[c for c in cols if c in opps.columns]]
        .sort_values("bundle_score", ascending=False)
        .head(int(top_n))
        .reset_index(drop=True)
    )


def get_personalized_recommendations(
    customer_id: str,
    transactions_df: pd.DataFrame,
    rules_df: Optional[pd.DataFrame] = None,
    rfm_df: Optional[pd.DataFrame] = None,
    top_n: int = 6,
    min_history_items: int = 2,
) -> Dict[str, object]:
    """Generate personalized product suggestions for a real customer with explanations.

    Checks whether the customer has sufficient purchase history.
    Uses:
    1. Association rules triggered by items the customer actually bought.
    2. Co-purchase signals from their past orders.
    3. Peer-segment popularity (from real RFM/cluster peers) for remaining slots.
    """
    cid = str(customer_id).strip()
    cust_tx = transactions_df.loc[transactions_df["customer_id"].astype(str) == cid].copy()

    if cust_tx.empty:
        return {
            "customer_id": cid,
            "has_sufficient_history": False,
            "history_summary": {},
            "purchased_products": [],
            "recommendations": [],
            "message": f"No transaction history found for customer '{cid}'.",
        }

    purchased_counts = (
        cust_tx.groupby("description")["invoice_no"].nunique().sort_values(ascending=False)
    )
    purchased_set = set(purchased_counts.index.astype(str))
    order_count = int(cust_tx["invoice_no"].nunique())
    total_spend = float(cust_tx["total_price"].sum())

    segment_label = None
    if rfm_df is not None and not rfm_df.empty:
        match = rfm_df.loc[rfm_df["customer_id"].astype(str) == cid]
        if not match.empty:
            if "cluster_label" in match.columns and pd.notna(match["cluster_label"].iloc[0]):
                segment_label = str(match["cluster_label"].iloc[0])
            elif "rfm_segment" in match.columns:
                segment_label = str(match["rfm_segment"].iloc[0])

    history_summary = {
        "orders": order_count,
        "unique_products": int(len(purchased_set)),
        "total_spend": round(total_spend, 2),
        "last_purchase": cust_tx["invoice_date"].max().strftime("%Y-%m-%d"),
        "segment": segment_label or "Unsegmented",
    }

    sufficient = len(purchased_set) >= min_history_items
    candidates: Dict[str, Dict[str, object]] = {}

    # 1. Rule-based personalized recommendations from customer's purchased items
    if rules_df is not None and not rules_df.empty and "antecedents" in rules_df.columns:
        for row in rules_df.itertuples(index=False):
            ant_set = {str(x) for x in row.antecedents}
            matched_items = ant_set & purchased_set
            if not matched_items:
                continue
            for item in sorted(str(x) for x in row.consequents):
                if item in purchased_set:
                    continue
                score = float(row.lift) * float(row.confidence)
                if item not in candidates or score > float(candidates[item]["score"]):
                    trigger_text = ", ".join(sorted(matched_items)[:2])
                    candidates[item] = {
                        "product": item,
                        "method": "Personalized (Association Rule)",
                        "score": round(score, 4),
                        "confidence": round(float(row.confidence), 4),
                        "lift": round(float(row.lift), 2),
                        "reason": (
                            f"Based on your past purchase of '{trigger_text}': "
                            f"{row.confidence * 100:.1f}% of similar baskets also included "
                            f"'{item}' (lift {row.lift:.2f}x)."
                        ),
                    }

    # 2. Direct co-purchase fallback across customer's top recent items
    if len(candidates) < int(top_n):
        seed_items = list(purchased_counts.head(5).index)
        for seed in seed_items:
            recs = get_product_recommendations(
                product_name=str(seed),
                rules_df=None,
                transactions_df=transactions_df,
                top_n=top_n,
            )
            for rec in recs:
                prod = str(rec["product"])
                if prod in purchased_set or prod in candidates:
                    continue
                candidates[prod] = {
                    "product": prod,
                    "method": "Personalized (Co-Purchase)",
                    "score": float(rec["score"]) * 0.9,
                    "confidence": rec["confidence"],
                    "lift": rec["lift"],
                    "reason": (
                        f"Frequently bought alongside '{seed}' (which you previously purchased): "
                        f"{rec['confidence'] * 100:.1f}% co-purchase rate across real orders."
                    ),
                }

    # 3. Peer-segment popularity fallback (using real peer customer transactions)
    if len(candidates) < int(top_n) and rfm_df is not None and not rfm_df.empty and segment_label:
        seg_col = "cluster_label" if "cluster_label" in rfm_df.columns else "rfm_segment"
        peer_ids = rfm_df.loc[rfm_df[seg_col] == segment_label, "customer_id"].astype(str)
        peer_tx = transactions_df.loc[
            transactions_df["customer_id"].astype(str).isin(peer_ids)
            & (~transactions_df["description"].isin(purchased_set))
        ]
        if not peer_tx.empty:
            peer_popular = (
                peer_tx.groupby("description")["customer_id"]
                .nunique()
                .sort_values(ascending=False)
            )
            n_peers = max(1, int(peer_ids.nunique()))
            for prod, cust_cnt in peer_popular.items():
                if len(candidates) >= int(top_n) * 2:
                    break
                prod_str = str(prod)
                if prod_str in candidates:
                    continue
                adoption = cust_cnt / n_peers
                candidates[prod_str] = {
                    "product": prod_str,
                    "method": f"Peer Segment Popularity ({segment_label})",
                    "score": round(float(adoption), 4),
                    "confidence": round(float(adoption), 4),
                    "lift": None,
                    "reason": (
                        f"Popular among {int(cust_cnt):,} of {n_peers:,} customers in your "
                        f"'{segment_label}' segment ({adoption * 100:.1f}% adoption), "
                        "and not yet in your purchase history."
                    ),
                }

    ranked = sorted(candidates.values(), key=lambda x: float(x["score"]), reverse=True)[
        : int(top_n)
    ]

    msg = ""
    if not sufficient:
        msg = (
            f"Customer '{cid}' has limited purchase history ({len(purchased_set)} unique product(s)). "
            "Suggestions rely primarily on co-purchase and peer-segment patterns."
        )

    return {
        "customer_id": cid,
        "has_sufficient_history": sufficient,
        "history_summary": history_summary,
        "purchased_products": list(purchased_counts.head(10).index.astype(str)),
        "recommendations": ranked,
        "message": msg,
    }
