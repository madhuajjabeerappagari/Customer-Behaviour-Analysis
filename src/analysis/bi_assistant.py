"""Safe Natural-Language AI Business Intelligence Assistant.

Security & Integrity Design:
- Strictly routes natural-language questions to pre-approved, parameterized SQLite
  queries and verified Python analytics functions.
- NEVER executes arbitrary SQL supplied by users.
- NEVER invents or fabricates numbers, customers, or metrics.
"""

import re
from typing import Dict, Optional

import pandas as pd

from src.analysis.customer_analytics import compute_kpis, compute_monthly_trends
from src.database.db_manager import DatabaseManager
from src.logger import get_logger

logger = get_logger("cba.bi")

PRESET_QUESTIONS = [
    "What is our total revenue, customers, and average order value?",
    "Show monthly revenue trend and best performing month",
    "Who are our top 10 highest-spending customers?",
    "Which top 10 products generate the most revenue?",
    "Which countries contribute the most revenue?",
    "How are customers distributed across RFM segments?",
    "What is our revenue growth and latest month performance?",
    "Summarize K-Means customer clusters",
    "Which customers are at highest churn risk?",
    "Who has the highest predicted CLV?",
    "What are the top product association rules?",
    "Were any unusual revenue anomalies detected?",
]


def _extract_top_n(text: str, default: int = 10, max_n: int = 50) -> int:
    match = re.search(r"\btop\s+(\d+)\b", text)
    if match:
        return max(1, min(int(match.group(1)), max_n))
    return default


def answer_business_question(
    question: str,
    db: DatabaseManager,
    df: Optional[pd.DataFrame] = None,
    rfm_df: Optional[pd.DataFrame] = None,
    seg_result: Optional[object] = None,
    clv_result: Optional[object] = None,
    churn_result: Optional[object] = None,
    mba_result: Optional[object] = None,
    anomaly_result: Optional[object] = None,
    currency: str = "£",
) -> Dict[str, object]:
    """Answer a natural-language analytics question using ONLY real DB/computed data."""
    q_raw = (question or "").strip()
    if not q_raw:
        return {
            "intent": "empty",
            "answer": "Please enter a business question or pick one of the suggested prompts.",
            "dataframe": None,
            "source": "Input validator",
        }

    q = q_raw.lower()

    # Safety check: reject arbitrary SQL statements rather than running them.
    if re.match(r"^\s*(select|drop|delete|insert|update|alter|pragma|attach)\b", q):
        logger.warning("Blocked raw SQL input in BI Assistant: %s", q_raw[:80])
        return {
            "intent": "blocked_sql",
            "answer": (
                "For security, arbitrary SQL queries are not executed. Please ask your question "
                "in plain English (e.g., *'What are the top 10 products by revenue?'*)."
            ),
            "dataframe": None,
            "source": "Security guard (parameterized intents only)",
        }

    top_n = _extract_top_n(q, default=10)

    # 1. Churn Risk
    if "churn" in q or "risk" in q or "inactive" in q or "leave" in q:
        if churn_result is None:
            return {
                "intent": "churn_missing",
                "answer": (
                    "The Churn Prediction model has not been trained in this session yet. "
                    "Open **Churn Prediction** in the sidebar to train and inspect real risk scores."
                ),
                "dataframe": None,
                "source": "Churn module status",
            }
        high_df = churn_result.predictions_df.loc[
            churn_result.predictions_df["risk_group"] == "High Risk"
        ].head(top_n)
        return {
            "intent": "churn_summary",
            "answer": (
                f"Using the **{churn_result.best_model_name}** model "
                f"(ROC-AUC `{churn_result.metrics['roc_auc']:.3f}`, "
                f"inactivity window `{churn_result.inactivity_days}` days), "
                f"**{len(churn_result.predictions_df.loc[churn_result.predictions_df['risk_group']=='High Risk']):,}** "
                f"customers are classified as **High Risk**. Top {len(high_df)} by risk probability are shown below."
            ),
            "dataframe": high_df[["customer_id", "recency_days", "frequency", "monetary", "churn_risk_pct", "risk_group"]],
            "source": f"ChurnModelResult ({churn_result.best_model_name})",
        }

    # 2. CLV Predictions
    if "clv" in q or "lifetime value" in q or "future value" in q:
        if clv_result is None:
            return {
                "intent": "clv_missing",
                "answer": (
                    "The CLV Prediction model has not been trained in this session yet. "
                    "Open **CLV Prediction** to train it on the real UCI transaction history."
                ),
                "dataframe": None,
                "source": "CLV module status",
            }
        top_clv = clv_result.predictions_df.head(top_n)
        return {
            "intent": "clv_leaders",
            "answer": (
                f"Top {len(top_clv)} customers by estimated next-{clv_result.horizon_days}-day CLV "
                f"using **{clv_result.best_model_name}** "
                f"(MAE `{currency}{clv_result.metrics['mae']:,.2f}`, Spearman `{clv_result.metrics['spearman_corr']:.3f}`). "
                "Estimates are probabilistic and based strictly on historical behaviour."
            ),
            "dataframe": top_clv[["customer_id", "historical_orders", "historical_spend", "predicted_next_horizon_clv", "clv_segment"]],
            "source": f"CLVModelResult ({clv_result.best_model_name})",
        }

    # 3. Anomalies
    if "anomal" in q or "unusual" in q or "spike" in q or "drop" in q or "outlier" in q:
        if anomaly_result is None:
            return {
                "intent": "anomaly_missing",
                "answer": (
                    "Anomaly Detection has not been run yet in this session. "
                    "Open **Anomaly Detection** to flag unusual revenue days and invoices."
                ),
                "dataframe": None,
                "source": "Anomaly module status",
            }
        rev_a = anomaly_result.revenue_anomalies.head(top_n)
        return {
            "intent": "anomaly_summary",
            "answer": (
                f"Across **{anomaly_result.summary['days_analyzed']}** days analyzed, "
                f"**{anomaly_result.summary['revenue_anomalies_count']}** revenue anomalies "
                f"({anomaly_result.summary['revenue_spikes']} spikes, {anomaly_result.summary['revenue_drops']} drops) "
                f"and **{anomaly_result.summary['transaction_anomalies_count']}** unusual invoices "
                f"({anomaly_result.summary['potential_data_quality_flags']} potential data-quality flags) were detected."
            ),
            "dataframe": rev_a[["date_only", "revenue", "orders", "deviation_pct", "anomaly_type", "explanation"]] if not rev_a.empty else None,
            "source": "AnomalyDetectionResult (Z-score + IQR + IsolationForest)",
        }

    # 4. Association Rules / Cross-sell / Basket
    if "basket" in q or "association" in q or "rule" in q or "bought together" in q or "cross-sell" in q or "pair" in q:
        if mba_result is None or mba_result.rules.empty:
            return {
                "intent": "mba_missing",
                "answer": (
                    "Association rules have not been mined yet. Open **Market Basket Analysis** "
                    "to run Apriori / FP-Growth on real invoice baskets."
                ),
                "dataframe": None,
                "source": "MBA module status",
            }
        top_rules = mba_result.rules.head(top_n)[
            ["antecedents_str", "consequents_str", "support", "confidence", "lift"]
        ]
        lead = top_rules.iloc[0]
        return {
            "intent": "mba_rules",
            "answer": (
                f"Found **{len(mba_result.rules):,}** association rules via **{mba_result.algorithm.upper()}**. "
                f"Strongest rule by lift: **{lead['antecedents_str']} → {lead['consequents_str']}** "
                f"({lead['confidence']:.1%} confidence, **{lead['lift']:.2f}x** lift)."
            ),
            "dataframe": top_rules,
            "source": f"MarketBasketResult ({mba_result.algorithm.upper()})",
        }

    # 5. K-Means Clusters
    if "cluster" in q or "k-means" in q or "kmeans" in q:
        if seg_result is None:
            return {
                "intent": "clusters_missing",
                "answer": (
                    "K-Means clustering has not been executed in this session yet. "
                    "Open **Customer Segmentation** to fit and inspect clusters."
                ),
                "dataframe": None,
                "source": "Segmentation module status",
            }
        return {
            "intent": "kmeans_summary",
            "answer": (
                f"K-Means segmentation fitted **{seg_result.selected_k}** clusters "
                f"(silhouette score `{seg_result.silhouette:.4f}`, PCA variance explained "
                f"`{seg_result.pca_explained_variance_pct:.1f}%`)."
            ),
            "dataframe": seg_result.cluster_summary[
                ["cluster_id", "cluster_label", "customers", "avg_recency", "avg_frequency", "avg_monetary", "revenue_pct"]
            ],
            "source": "SegmentationResult (Scikit-learn KMeans)",
        }

    # 6. RFM Segments
    if "rfm" in q or "champion" in q or "loyal" in q or "segment" in q:
        seg_df = db.query_rfm_segment_breakdown()
        if seg_df.empty and rfm_df is not None and not rfm_df.empty:
            from src.analysis.rfm_analysis import compute_rfm_segment_summary
            seg_df = compute_rfm_segment_summary(rfm_df)
        if seg_df.empty:
            return {
                "intent": "rfm_missing",
                "answer": "No RFM segments saved yet. Open **RFM Analysis** to compute and store them.",
                "dataframe": None,
                "source": "SQLite customer_segments table",
            }
        lead = seg_df.iloc[0]
        return {
            "intent": "rfm_breakdown",
            "answer": (
                f"Top RFM segment by revenue is **{lead['rfm_segment']}** with "
                f"**{int(lead['customers']):,}** customers generating **{currency}{float(lead['total_revenue']):,.2f}**."
            ),
            "dataframe": seg_df,
            "source": "SQLite parameterized query on customer_segments",
        }

    # 7. Top Products
    if "product" in q or "item" in q or "best sell" in q or "sku" in q:
        prod_df = db.query_top_products(limit=top_n)
        if prod_df.empty:
            return {"intent": "empty_db", "answer": "No products found in SQLite database.", "dataframe": None, "source": "SQLite"}
        top_p = prod_df.iloc[0]
        return {
            "intent": "top_products",
            "answer": (
                f"Highest-revenue product is **{top_p['description']}** with "
                f"**{currency}{float(top_p['revenue']):,.2f}** across **{int(top_p['orders']):,}** orders "
                f"({int(top_p['units_sold']):,} units sold). Showing top {len(prod_df)} products:"
            ),
            "dataframe": prod_df,
            "source": "SQLite parameterized query on transactions",
        }

    # 8. Top Customers
    if "top" in q and "customer" in q or "highest" in q and "customer" in q or "who" in q and "customer" in q or "spend" in q:
        cust_df = db.query_top_customers(limit=top_n)
        if cust_df.empty:
            return {"intent": "empty_db", "answer": "No customers found in SQLite database.", "dataframe": None, "source": "SQLite"}
        top_c = cust_df.iloc[0]
        return {
            "intent": "top_customers",
            "answer": (
                f"Top spending customer is **ID {top_c['customer_id']}** ({top_c['country']}) with "
                f"**{currency}{float(top_c['total_spend']):,.2f}** across **{int(top_c['total_orders']):,}** orders."
            ),
            "dataframe": cust_df,
            "source": "SQLite parameterized query on customers",
        }

    # 9. Country Revenue
    if "countr" in q or "region" in q or "market" in q or "where" in q or "geo" in q:
        ctry_df = db.query_country_summary(limit=top_n)
        if ctry_df.empty:
            return {"intent": "empty_db", "answer": "No country data found in SQLite.", "dataframe": None, "source": "SQLite"}
        lead_c = ctry_df.iloc[0]
        tot_rev = float(db.query_revenue_summary().get("total_revenue", 0.0))
        share = (float(lead_c["revenue"]) / tot_rev * 100.0) if tot_rev > 0 else 0.0
        return {
            "intent": "country_summary",
            "answer": (
                f"**{lead_c['country']}** leads total revenue with **{currency}{float(lead_c['revenue']):,.2f}** "
                f"(**{share:.1f}%** of total revenue) across **{int(lead_c['customers']):,}** customers."
            ),
            "dataframe": ctry_df,
            "source": "SQLite parameterized query on transactions",
        }

    # 10. Monthly trends / growth / best month
    if "month" in q or "trend" in q or "growth" in q or "best" in q and "period" in q:
        m_df = db.query_monthly_revenue()
        if m_df.empty:
            return {"intent": "empty_db", "answer": "No monthly transaction data found.", "dataframe": None, "source": "SQLite"}
        m_df["mom_growth_pct"] = (m_df["revenue"].pct_change() * 100.0).round(2)
        best = m_df.loc[m_df["revenue"].idxmax()]
        latest = m_df.iloc[-1]
        growth_txt = (
            f"{latest['mom_growth_pct']:+.1f}%"
            if pd.notna(latest["mom_growth_pct"])
            else "N/A"
        )
        return {
            "intent": "monthly_trends",
            "answer": (
                f"Peak revenue month was **{best['year_month']}** with **{currency}{float(best['revenue']):,.2f}** "
                f"({int(best['orders']):,} orders). Latest month **{latest['year_month']}** recorded "
                f"**{currency}{float(latest['revenue']):,.2f}** (MoM change: `{growth_txt}`)."
            ),
            "dataframe": m_df,
            "source": "SQLite parameterized monthly aggregation",
        }

    # 11. Overall Revenue / KPIs / Transactions / AOV (default summary)
    summary = db.query_revenue_summary()
    if not summary or int(summary.get("total_line_items", 0)) == 0:
        return {
            "intent": "empty_db",
            "answer": "SQLite database currently contains no validated transactions.",
            "dataframe": None,
            "source": "SQLite",
        }

    total_rev = float(summary["total_revenue"])
    total_orders = int(summary["total_transactions"])
    total_cust = int(summary["total_customers"])
    aov = total_rev / total_orders if total_orders > 0 else 0.0
    freq = total_orders / total_cust if total_cust > 0 else 0.0

    # If exact keyword not matched, clearly tell the user what topics are supported while giving the real summary.
    known_general = any(k in q for k in ["revenue", "sales", "total", "summary", "kpi", "aov", "average", "order", "transaction", "how many", "overview"])
    prefix = "" if known_general else (
        "I didn't match a specialized module for that phrasing, so here is the verified executive summary from SQLite "
        "(try asking about **top products**, **countries**, **monthly trends**, **RFM**, **clusters**, **CLV**, **churn**, **rules**, or **anomalies**):\n\n"
    )
    return {
        "intent": "executive_summary",
        "answer": (
            f"{prefix}"
            f"- **Period:** `{str(summary['min_date'])[:10]}` to `{str(summary['max_date'])[:10]}`\n"
            f"- **Total Revenue:** **{currency}{total_rev:,.2f}**\n"
            f"- **Total Customers:** **{total_cust:,}**\n"
            f"- **Total Transactions:** **{total_orders:,}** ({int(summary['total_units']):,} units)\n"
            f"- **Average Order Value (AOV):** **{currency}{aov:,.2f}**\n"
            f"- **Purchase Frequency:** **{freq:.2f} orders / customer**"
        ),
        "dataframe": None,
        "source": "SQLite parameterized aggregate query on transactions",
    }
