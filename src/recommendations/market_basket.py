"""Module 5: Market Basket Analysis using Apriori & Association Rule Mining.

Computes frequent itemsets and association rules (support, confidence, lift,
leverage, conviction) strictly from real multi-item invoice baskets via MLxtend.
"""

from dataclasses import dataclass
import inspect
from typing import Optional

import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules, fpgrowth

from src.logger import get_logger

logger = get_logger("cba.mba")


@dataclass
class MarketBasketResult:
    """Outputs of Apriori / FP-Growth mining and association rule generation."""

    frequent_itemsets: pd.DataFrame
    rules: pd.DataFrame
    n_baskets: int
    n_multi_item_baskets: int
    n_products_included: int
    algorithm: str
    min_support: float
    min_confidence: float
    min_lift: float
    country_filter: Optional[str] = None
    note: str = ""


def build_basket_matrix(
    df: pd.DataFrame,
    country_filter: Optional[str] = None,
    max_products: int = 120,
    min_item_orders: int = 5,
) -> tuple[pd.DataFrame, int, int]:
    """Create a boolean invoice-by-product matrix for association mining.

    Returns:
        Tuple of (basket_bool_df, total_baskets, multi_item_baskets).
    """
    if df is None or df.empty:
        raise ValueError("Transaction dataset is empty; cannot build basket matrix.")

    work = df.copy()
    if country_filter and country_filter != "All Countries" and "country" in work.columns:
        work = work.loc[work["country"] == country_filter].copy()

    if work.empty:
        raise ValueError(f"No transactions found for filter '{country_filter}'.")

    work["description"] = work["description"].astype(str).str.strip()
    total_baskets = int(work["invoice_no"].nunique())

    # Count distinct invoices per product and restrict to the most frequent items
    # so Apriori remains responsive and memory-safe on real retail catalogs.
    item_invoice_counts = (
        work.groupby("description")["invoice_no"].nunique().sort_values(ascending=False)
    )
    eligible = item_invoice_counts[item_invoice_counts >= max(1, int(min_item_orders))]
    if eligible.empty:
        eligible = item_invoice_counts

    selected_products = eligible.head(int(max_products)).index.tolist()
    filtered = work.loc[work["description"].isin(selected_products), ["invoice_no", "description"]]

    # Build sparse-friendly boolean matrix via crosstab.
    basket = (
        filtered.drop_duplicates()
        .assign(present=True)
        .pivot(index="invoice_no", columns="description", values="present")
        .fillna(False)
        .astype(bool)
    )

    multi_item_baskets = int((basket.sum(axis=1) >= 2).sum())
    return basket, total_baskets, multi_item_baskets


def _format_itemset(itemset: frozenset) -> str:
    return ", ".join(sorted(str(item) for item in itemset))


def _call_association_rules(
    frequent_itemsets: pd.DataFrame,
    metric: str,
    min_threshold: float,
    num_itemsets: int,
) -> pd.DataFrame:
    """Call mlxtend.association_rules compatibly across mlxtend versions."""
    sig = inspect.signature(association_rules)
    kwargs = {"metric": metric, "min_threshold": min_threshold}
    if "num_itemsets" in sig.parameters:
        kwargs["num_itemsets"] = num_itemsets
    return association_rules(frequent_itemsets, **kwargs)


def run_market_basket_analysis(
    df: pd.DataFrame,
    algorithm: str = "apriori",
    min_support: float = 0.02,
    min_confidence: float = 0.25,
    min_lift: float = 1.1,
    max_products: int = 120,
    min_item_orders: int = 5,
    country_filter: Optional[str] = None,
    max_len: int = 3,
) -> MarketBasketResult:
    """Mine frequent itemsets and association rules from real transactions."""
    if not (0 < min_support < 1):
        raise ValueError("min_support must be strictly between 0 and 1.")
    if not (0 < min_confidence <= 1):
        raise ValueError("min_confidence must be in (0, 1].")

    basket, total_baskets, multi_item_baskets = build_basket_matrix(
        df=df,
        country_filter=country_filter,
        max_products=max_products,
        min_item_orders=min_item_orders,
    )

    algo = algorithm.strip().lower()
    if algo not in {"apriori", "fpgrowth"}:
        raise ValueError("algorithm must be 'apriori' or 'fpgrowth'.")

    miner = apriori if algo == "apriori" else fpgrowth
    freq_sets = miner(
        basket,
        min_support=float(min_support),
        use_colnames=True,
        max_len=int(max_len),
    )

    if freq_sets.empty:
        return MarketBasketResult(
            frequent_itemsets=pd.DataFrame(columns=["itemset", "length", "support", "support_pct", "basket_count"]),
            rules=pd.DataFrame(
                columns=[
                    "antecedents_str",
                    "consequents_str",
                    "antecedent_support",
                    "consequent_support",
                    "support",
                    "confidence",
                    "lift",
                    "leverage",
                    "conviction",
                ]
            ),
            n_baskets=len(basket),
            n_multi_item_baskets=multi_item_baskets,
            n_products_included=basket.shape[1],
            algorithm=algo,
            min_support=min_support,
            min_confidence=min_confidence,
            min_lift=min_lift,
            country_filter=country_filter,
            note="No frequent itemsets met the minimum support threshold. Try lowering min_support.",
        )

    freq_formatted = freq_sets.copy()
    freq_formatted["itemset"] = freq_formatted["itemsets"].apply(_format_itemset)
    freq_formatted["length"] = freq_formatted["itemsets"].apply(len)
    freq_formatted["support_pct"] = (freq_formatted["support"] * 100.0).round(2)
    freq_formatted["basket_count"] = np.round(freq_formatted["support"] * len(basket)).astype("int64")
    freq_formatted = freq_formatted.sort_values(
        ["support", "length"], ascending=[False, False]
    ).reset_index(drop=True)

    multi_sets_exist = (freq_formatted["length"] >= 2).any()
    if not multi_sets_exist:
        return MarketBasketResult(
            frequent_itemsets=freq_formatted[
                ["itemset", "length", "support", "support_pct", "basket_count", "itemsets"]
            ],
            rules=pd.DataFrame(
                columns=[
                    "antecedents_str",
                    "consequents_str",
                    "antecedent_support",
                    "consequent_support",
                    "support",
                    "confidence",
                    "lift",
                    "leverage",
                    "conviction",
                ]
            ),
            n_baskets=len(basket),
            n_multi_item_baskets=multi_item_baskets,
            n_products_included=basket.shape[1],
            algorithm=algo,
            min_support=min_support,
            min_confidence=min_confidence,
            min_lift=min_lift,
            country_filter=country_filter,
            note="Frequent single items found, but no multi-item pairs met min_support. Try lowering min_support.",
        )

    raw_rules = _call_association_rules(
        freq_sets,
        metric="confidence",
        min_threshold=float(min_confidence),
        num_itemsets=len(freq_sets),
    )

    if raw_rules.empty:
        formatted_rules = pd.DataFrame(
            columns=[
                "antecedents_str",
                "consequents_str",
                "antecedent_support",
                "consequent_support",
                "support",
                "confidence",
                "lift",
                "leverage",
                "conviction",
            ]
        )
        note = "No rules met min_confidence. Try lowering the confidence threshold."
    else:
        filtered_rules = raw_rules.loc[raw_rules["lift"] >= float(min_lift)].copy()
        if filtered_rules.empty:
            formatted_rules = pd.DataFrame(
                columns=[
                    "antecedents_str",
                    "consequents_str",
                    "antecedent_support",
                    "consequent_support",
                    "support",
                    "confidence",
                    "lift",
                    "leverage",
                    "conviction",
                ]
            )
            note = "Rules found, but none met min_lift. Try lowering min_lift."
        else:
            filtered_rules["antecedents_str"] = filtered_rules["antecedents"].apply(_format_itemset)
            filtered_rules["consequents_str"] = filtered_rules["consequents"].apply(_format_itemset)
            filtered_rules["conviction"] = filtered_rules["conviction"].replace(
                [np.inf, -np.inf], np.nan
            )
            # Keep clean rounded numerical columns
            keep_cols = [
                "antecedents_str",
                "consequents_str",
                "antecedent_support",
                "consequent_support",
                "support",
                "confidence",
                "lift",
                "leverage",
                "conviction",
                "antecedents",
                "consequents",
            ]
            formatted_rules = (
                filtered_rules[[c for c in keep_cols if c in filtered_rules.columns]]
                .sort_values(["lift", "confidence", "support"], ascending=False)
                .reset_index(drop=True)
            )
            note = ""

    logger.info(
        "Market basket (%s) complete: %d baskets, %d products, %d frequent itemsets, %d rules.",
        algo,
        len(basket),
        basket.shape[1],
        len(freq_formatted),
        len(formatted_rules),
    )

    return MarketBasketResult(
        frequent_itemsets=freq_formatted[
            ["itemset", "length", "support", "support_pct", "basket_count", "itemsets"]
        ],
        rules=formatted_rules,
        n_baskets=len(basket),
        n_multi_item_baskets=multi_item_baskets,
        n_products_included=basket.shape[1],
        algorithm=algo,
        min_support=min_support,
        min_confidence=min_confidence,
        min_lift=min_lift,
        country_filter=country_filter,
        note=note,
    )
