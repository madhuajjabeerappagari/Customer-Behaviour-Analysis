"""Read-Only Analytics Context Builder for the Customer Intelligence AI Assistant.

Extracts verified metrics, tables, and ML evaluation outputs from SQLite and
existing Python analytics/ML modules. NEVER executes arbitrary user SQL and
NEVER modifies database records.
"""

import json
from typing import Any, Dict, List, Optional

import pandas as pd

from src.analysis.cohort_analysis import compute_cohort_analysis
from src.analysis.customer_analytics import compute_kpis, compute_monthly_trends
from src.analysis.rfm_analysis import compute_loyalty_metrics, compute_rfm_segment_summary
from src.database.db_manager import DatabaseManager
from src.logger import get_logger
from src.recommendations.recommender import get_cross_sell_opportunities, get_frequently_purchased_products

logger = get_logger("cba.ai.context")


def _df_to_records(df: Optional[pd.DataFrame], cols: Optional[List[str]] = None, limit: int = 10) -> List[Dict[str, Any]]:
    """Convert a DataFrame slice into compact JSON-safe records."""
    if df is None or df.empty:
        return []
    sub = df[cols].copy() if cols else df.copy()
    sub = sub.head(int(limit))
    records: List[Dict[str, Any]] = []
    for row in sub.to_dict(orient="records"):
        clean_row: Dict[str, Any] = {}
        for k, v in row.items():
            if pd.isna(v):
                clean_row[k] = None
            elif isinstance(v, (pd.Timestamp,)):
                clean_row[k] = v.strftime("%Y-%m-%d")
            elif isinstance(v, float):
                clean_row[k] = round(v, 4)
            elif isinstance(v, (int, str, bool)):
                clean_row[k] = v
            else:
                clean_row[k] = str(v)
        records.append(clean_row)
    return records


def build_analytics_context(
    db: DatabaseManager,
    df: Optional[pd.DataFrame] = None,
    rfm_df: Optional[pd.DataFrame] = None,
    seg_result: Optional[object] = None,
    clv_result: Optional[object] = None,
    churn_result: Optional[object] = None,
    mba_result: Optional[object] = None,
    cohort_result: Optional[object] = None,
    anomaly_result: Optional[object] = None,
    forecast_result: Optional[object] = None,
    currency: str = "£",
) -> Dict[str, Any]:
    """Assemble a verified, grounded analytics snapshot across all platform modules.

    Uses strictly read-only SQLite queries and existing computed ML outputs.
    Clearly labels modules that have not been run yet so the LLM never fabricates them.
    """
    sources_used: List[str] = []
    ctx: Dict[str, Any] = {
        "currency_symbol": currency,
        "dataset_source": "UCI Online Retail (Chen, D. 2015, CC BY 4.0)" if db.get_import_history().empty else str(db.get_import_history().iloc[0]["dataset_name"]),
        "modules": {},
        "sources_used": sources_used,
    }

    # 1. Core KPIs & Revenue Summary (SQLite read-only + Pandas fallback)
    try:
        summary = db.query_revenue_summary()
        if summary and int(summary.get("total_line_items", 0)) > 0:
            total_rev = float(summary["total_revenue"])
            total_tx = int(summary["total_transactions"])
            total_cust = int(summary["total_customers"])
            ctx["modules"]["executive_kpis"] = {
                "status": "verified",
                "date_min": str(summary["min_date"])[:10],
                "date_max": str(summary["max_date"])[:10],
                "total_revenue": round(total_rev, 2),
                "total_customers": total_cust,
                "total_transactions": total_tx,
                "total_line_items": int(summary["total_line_items"]),
                "total_units": int(summary["total_units"]),
                "total_products": int(summary["total_products"]),
                "avg_order_value": round(total_rev / total_tx, 2) if total_tx else 0.0,
                "purchase_frequency": round(total_tx / total_cust, 2) if total_cust else 0.0,
                "revenue_per_customer": round(total_rev / total_cust, 2) if total_cust else 0.0,
            }
            sources_used.append("SQLite: transactions aggregate summary")
        elif df is not None and not df.empty:
            ctx["modules"]["executive_kpis"] = {"status": "verified", **compute_kpis(df)}
            sources_used.append("Active DataFrame: compute_kpis()")
    except Exception as exc:
        logger.warning("Context KPIs error: %s", exc)

    # 2. Monthly Revenue Trends
    try:
        m_df = db.query_monthly_revenue()
        if m_df.empty and df is not None and not df.empty:
            m_df = compute_monthly_trends(df)
        if not m_df.empty:
            m_df = m_df.copy()
            m_df["mom_growth_pct"] = (m_df["revenue"].pct_change() * 100.0).round(2)
            best = m_df.loc[m_df["revenue"].idxmax()]
            worst = m_df.loc[m_df["revenue"].idxmin()]
            ctx["modules"]["monthly_sales"] = {
                "status": "verified",
                "best_month": {"year_month": str(best["year_month"]), "revenue": round(float(best["revenue"]), 2), "orders": int(best["orders"])},
                "lowest_month": {"year_month": str(worst["year_month"]), "revenue": round(float(worst["revenue"]), 2), "orders": int(worst["orders"])},
                "monthly_series": _df_to_records(m_df, ["year_month", "revenue", "orders", "customers", "mom_growth_pct"], limit=18),
            }
            sources_used.append("SQLite: monthly revenue aggregation")
    except Exception as exc:
        logger.warning("Context monthly sales error: %s", exc)

    # 3. Top Products, Top Customers & Countries (read-only SQLite)
    try:
        top_prods = db.query_top_products(limit=10)
        if not top_prods.empty:
            ctx["modules"]["top_products"] = {
                "status": "verified",
                "items": _df_to_records(top_prods, limit=10),
            }
            sources_used.append("SQLite: top 10 products")

        top_custs = db.query_top_customers(limit=10)
        if not top_custs.empty:
            ctx["modules"]["top_customers"] = {
                "status": "verified",
                "items": _df_to_records(top_custs, limit=10),
            }
            sources_used.append("SQLite: top 10 customers")

        countries = db.query_country_summary(limit=8)
        if not countries.empty:
            ctx["modules"]["countries"] = {
                "status": "verified",
                "items": _df_to_records(countries, limit=8),
            }
            sources_used.append("SQLite: revenue by country")
    except Exception as exc:
        logger.warning("Context SQL lookup error: %s", exc)

    # 4. RFM Analysis & Loyalty
    try:
        rfm_sql = db.query_rfm_segment_breakdown()
        if rfm_df is not None and not rfm_df.empty:
            seg_sum = compute_rfm_segment_summary(rfm_df)
            loyalty = compute_loyalty_metrics(rfm_df)
            ctx["modules"]["rfm_analysis"] = {
                "status": "verified",
                "repeat_rate_pct": loyalty["repeat_rate_pct"],
                "champion_revenue_pct": loyalty["champion_rev_pct"],
                "segments": _df_to_records(
                    seg_sum,
                    ["rfm_segment", "customers", "customer_pct", "avg_recency", "avg_frequency", "avg_monetary", "total_revenue", "revenue_pct"],
                    limit=12,
                ),
                "loyalty_tiers": _df_to_records(loyalty["tier_summary"], limit=6),
            }
            sources_used.append("RFM Analysis module")
        elif not rfm_sql.empty:
            tot_rev = float(rfm_sql["total_revenue"].sum())
            rfm_sql["revenue_pct"] = (rfm_sql["total_revenue"] / tot_rev * 100.0).round(2) if tot_rev > 0 else 0.0
            ctx["modules"]["rfm_analysis"] = {
                "status": "verified",
                "segments": _df_to_records(rfm_sql, limit=12),
            }
            sources_used.append("SQLite: customer_segments RFM breakdown")
        else:
            ctx["modules"]["rfm_analysis"] = {"status": "not_yet_computed"}
    except Exception as exc:
        logger.warning("Context RFM error: %s", exc)

    # 5. K-Means Customer Segmentation
    if seg_result is not None:
        ctx["modules"]["kmeans_segmentation"] = {
            "status": "verified",
            "selected_k": seg_result.selected_k,
            "optimal_k": seg_result.optimal_k,
            "silhouette_score": seg_result.silhouette,
            "inertia": seg_result.inertia,
            "pca_explained_variance_pct": seg_result.pca_explained_variance_pct,
            "clusters": _df_to_records(
                seg_result.cluster_summary,
                ["cluster_id", "cluster_label", "customers", "customer_pct", "avg_recency", "avg_frequency", "avg_monetary", "total_revenue", "revenue_pct"],
                limit=10,
            ),
            "descriptions": {str(k): v for k, v in seg_result.cluster_descriptions.items()},
        }
        sources_used.append("ML Model: K-Means Segmentation")
    else:
        ctx["modules"]["kmeans_segmentation"] = _load_latest_model_run_summary(db, "Customer Segmentation")

    # 6. CLV Prediction
    if clv_result is not None:
        ctx["modules"]["clv_prediction"] = {
            "status": "verified",
            "best_model": clv_result.best_model_name,
            "horizon_days": clv_result.horizon_days,
            "cutoff_date": clv_result.cutoff_date,
            "metrics": clv_result.metrics,
            "segments": _df_to_records(clv_result.segment_summary, limit=6),
            "top_clv_customers": _df_to_records(
                clv_result.predictions_df,
                ["customer_id", "historical_orders", "historical_spend", "predicted_next_horizon_clv", "clv_segment"],
                limit=8,
            ),
            "top_features": _df_to_records(clv_result.feature_importance, limit=6),
            "limitations": clv_result.limitations,
        }
        sources_used.append(f"ML Model: CLV Prediction ({clv_result.best_model_name})")
    else:
        ctx["modules"]["clv_prediction"] = _load_latest_model_run_summary(db, "CLV Prediction")

    # 7. Churn Prediction
    if churn_result is not None:
        ctx["modules"]["churn_prediction"] = {
            "status": "verified",
            "best_model": churn_result.best_model_name,
            "inactivity_days": churn_result.inactivity_days,
            "cutoff_date": churn_result.cutoff_date,
            "base_churn_rate_pct": churn_result.base_churn_rate_pct,
            "metrics": churn_result.metrics,
            "risk_groups": _df_to_records(churn_result.risk_summary, limit=5),
            "highest_risk_sample": _df_to_records(
                churn_result.predictions_df.loc[churn_result.predictions_df["risk_group"] == "High Risk"],
                ["customer_id", "recency_days", "frequency", "monetary", "churn_risk_pct", "risk_group"],
                limit=8,
            ),
            "top_features": _df_to_records(churn_result.feature_importance, limit=6),
            "limitations": churn_result.limitations,
        }
        sources_used.append(f"ML Model: Churn Prediction ({churn_result.best_model_name})")
    else:
        ctx["modules"]["churn_prediction"] = _load_latest_model_run_summary(db, "Churn Prediction")

    # 8. Market Basket Analysis & Product Recommendations
    if mba_result is not None and not mba_result.rules.empty:
        opps = get_cross_sell_opportunities(mba_result.rules, top_n=10)
        ctx["modules"]["market_basket_analysis"] = {
            "status": "verified",
            "algorithm": mba_result.algorithm,
            "baskets_analyzed": mba_result.n_baskets,
            "frequent_itemsets_count": int(len(mba_result.frequent_itemsets)),
            "rules_count": int(len(mba_result.rules)),
            "top_rules": _df_to_records(
                mba_result.rules,
                ["antecedents_str", "consequents_str", "support", "confidence", "lift"],
                limit=10,
            ),
            "top_cross_sell_bundles": _df_to_records(opps, ["antecedents_str", "consequents_str", "confidence", "lift", "bundle_score"], limit=6),
        }
        sources_used.append(f"Market Basket ({mba_result.algorithm.upper()})")
    else:
        ctx["modules"]["market_basket_analysis"] = {"status": "not_yet_computed"}

    if df is not None and not df.empty:
        try:
            freq_prods = get_frequently_purchased_products(df, top_n=8)
            ctx["modules"]["frequently_purchased_products"] = {
                "status": "verified",
                "items": _df_to_records(freq_prods, ["description", "orders", "customers", "revenue", "order_penetration_pct"], limit=8),
            }
        except Exception as exc:
            logger.warning("Context freq products error: %s", exc)

    # 9. Cohort & Retention Analysis (compute lightweight if not cached)
    try:
        coh = cohort_result
        if coh is None and df is not None and not df.empty:
            coh = compute_cohort_analysis(df)
        if coh is not None:
            ctx["modules"]["cohort_retention"] = {
                "status": "verified",
                "metrics": coh.metrics,
                "lifecycle_stages": _df_to_records(
                    coh.lifecycle_summary,
                    ["lifecycle_stage", "customers", "customer_pct", "avg_orders", "avg_recency_days", "revenue_pct"],
                    limit=6,
                ),
            }
            sources_used.append("Cohort & Retention Analysis")
    except Exception as exc:
        logger.warning("Context cohort error: %s", exc)

    # 10. Anomaly Detection
    if anomaly_result is not None:
        ctx["modules"]["anomaly_detection"] = {
            "status": "verified",
            "summary": anomaly_result.summary,
            "top_revenue_anomalies": _df_to_records(
                anomaly_result.revenue_anomalies,
                ["date_only", "revenue", "orders", "deviation_pct", "z_score", "anomaly_type", "explanation"],
                limit=8,
            ),
            "top_invoice_anomalies": _df_to_records(
                anomaly_result.transaction_anomalies,
                ["invoice_no", "invoice_date", "customer_id", "total_price", "total_units", "anomaly_category", "explanation"],
                limit=8,
            ),
        }
        sources_used.append("Anomaly Detection (Z-score + IQR + IsolationForest)")
    else:
        ctx["modules"]["anomaly_detection"] = {"status": "not_yet_computed"}

    # 11. Sales Forecasting
    if forecast_result is not None:
        ctx["modules"]["sales_forecasting"] = {
            "status": "verified",
            "frequency": forecast_result.frequency,
            "horizon": forecast_result.horizon,
            "model_name": forecast_result.model_name,
            "metrics": forecast_result.metrics,
            "baseline_metrics": forecast_result.baseline_metrics,
            "forecast_periods": _df_to_records(
                forecast_result.forecast_df,
                ["date", "forecast_revenue", "lower_80", "upper_80", "lower_95", "upper_95"],
                limit=10,
            ),
            "disclaimer": forecast_result.disclaimer,
        }
        sources_used.append(f"Sales Forecasting ({forecast_result.frequency})")
    else:
        ctx["modules"]["sales_forecasting"] = _load_latest_model_run_summary(db, "Sales Forecast")

    return ctx


def _load_latest_model_run_summary(db: DatabaseManager, name_prefix: str) -> Dict[str, Any]:
    """Fallback to persisted SQLite model_runs metrics when live result isn't in session."""
    try:
        runs = db.get_model_runs(limit=50)
        if runs.empty:
            return {"status": "not_yet_computed"}
        matched = runs.loc[runs["model_name"].astype(str).str.startswith(name_prefix)]
        if matched.empty:
            return {"status": "not_yet_computed"}
        latest = matched.iloc[0]
        return {
            "status": "persisted_metrics_only",
            "model_name": str(latest["model_name"]),
            "algorithm": str(latest["algorithm"]),
            "metrics": json.loads(latest["metrics_json"]) if latest["metrics_json"] else {},
            "trained_at": str(latest["trained_at"]),
            "note": "Detailed per-customer rows will populate after running this module in the current session.",
        }
    except Exception:
        return {"status": "not_yet_computed"}


def build_customer_context(
    customer_id: str,
    db: DatabaseManager,
    df: Optional[pd.DataFrame] = None,
    rfm_df: Optional[pd.DataFrame] = None,
    clv_result: Optional[object] = None,
    churn_result: Optional[object] = None,
    currency: str = "£",
) -> Dict[str, Any]:
    """Build a verified single-customer profile for AI Behaviour Explanation."""
    cid = str(customer_id).strip()
    tx_df = db.query_customer_transactions(cid)
    if tx_df.empty and df is not None and not df.empty:
        tx_df = df.loc[df["customer_id"].astype(str) == cid].sort_values("invoice_date", ascending=False)

    if tx_df.empty:
        return {"customer_id": cid, "status": "not_found"}

    orders = int(tx_df["invoice_no"].nunique())
    spend = float(tx_df["total_price"].sum())
    top_items = (
        tx_df.groupby("description", as_index=False)
        .agg(orders=("invoice_no", "nunique"), units=("quantity", "sum"), spend=("total_price", "sum"))
        .sort_values("spend", ascending=False)
        .head(8)
    )

    profile: Dict[str, Any] = {
        "customer_id": cid,
        "status": "verified",
        "currency": currency,
        "country": str(tx_df["country"].iloc[0]) if "country" in tx_df.columns else "Unknown",
        "first_purchase": tx_df["invoice_date"].min().strftime("%Y-%m-%d"),
        "last_purchase": tx_df["invoice_date"].max().strftime("%Y-%m-%d"),
        "total_orders": orders,
        "total_spend": round(spend, 2),
        "avg_order_value": round(spend / orders, 2) if orders else 0.0,
        "total_units": int(tx_df["quantity"].sum()),
        "unique_products": int(tx_df["description"].nunique()),
        "top_products": _df_to_records(top_items, limit=8),
    }

    if rfm_df is not None and not rfm_df.empty:
        m = rfm_df.loc[rfm_df["customer_id"].astype(str) == cid]
        if not m.empty:
            r = m.iloc[0]
            profile["rfm"] = {
                "recency_days": int(r["recency"]),
                "frequency": int(r["frequency"]),
                "monetary": round(float(r["monetary"]), 2),
                "rfm_score_code": str(r.get("rfm_score_code", "")),
                "rfm_segment": str(r.get("rfm_segment", "")),
                "loyalty_tier": str(r.get("loyalty_tier", "")),
                "cluster_label": str(r.get("cluster_label", "")) if "cluster_label" in m.columns and pd.notna(r.get("cluster_label")) else None,
            }

    if clv_result is not None:
        m = clv_result.predictions_df.loc[clv_result.predictions_df["customer_id"].astype(str) == cid]
        if not m.empty:
            r = m.iloc[0]
            profile["clv_prediction"] = {
                "model": clv_result.best_model_name,
                "horizon_days": clv_result.horizon_days,
                "predicted_next_horizon_clv": float(r["predicted_next_horizon_clv"]),
                "clv_segment": str(r["clv_segment"]),
            }

    if churn_result is not None:
        m = churn_result.predictions_df.loc[churn_result.predictions_df["customer_id"].astype(str) == cid]
        if not m.empty:
            r = m.iloc[0]
            profile["churn_prediction"] = {
                "model": churn_result.best_model_name,
                "inactivity_days": churn_result.inactivity_days,
                "churn_risk_pct": float(r["churn_risk_pct"]),
                "risk_group": str(r["risk_group"]),
            }

    return profile


def context_to_prompt_text(context: Dict[str, Any]) -> str:
    """Serialize verified context dictionary into concise, readable JSON for the LLM."""
    return json.dumps(context, indent=2, default=str)
