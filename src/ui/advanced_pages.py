"""Advanced intelligence pages: Cohort, CLV, Churn, Forecasting, Anomaly, BI, Drill-Down, Monitoring, About."""

import json
from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st

from src.analysis import (
    PRESET_QUESTIONS,
    answer_business_question,
    compute_cohort_analysis,
    detect_revenue_and_transaction_anomalies,
)
from src.config import (
    CHURN_MODEL_PATH,
    CLV_MODEL_PATH,
    DB_PATH,
    KMEANS_MODEL_PATH,
    MODELS_DIR,
    PROJECT_TITLE,
    THEME_COLORS,
    UCI_DATASET_INFO,
)
from src.database import DatabaseManager
from src.logger import get_logger
from src.models import (
    RETENTION_STRATEGIES,
    run_sales_forecast,
    train_and_predict_churn,
    train_and_predict_clv,
)
from src.recommendations import (
    build_item_cf_model,
    get_hybrid_recommendations,
    get_similar_products,
)
from src.reports import dataframe_to_csv_bytes, dataframes_to_excel_bytes
from src.ui.charts import (
    plot_clv_actual_vs_pred,
    plot_cohort_heatmap,
    plot_confusion_matrix,
    plot_feature_importance,
    plot_lifecycle_stages,
    plot_new_vs_returning,
    plot_revenue_anomalies,
    plot_roc_curve,
    plot_sales_forecast,
    plot_top_horizontal_bar,
)
from src.ui.styles import render_hero, render_kpi_card, render_recommendation_card

logger = get_logger("cba.ui.advanced")


def _require_data(df: Optional[pd.DataFrame]) -> bool:
    if df is None or df.empty:
        st.info(
            "No validated transaction dataset is active for the current filter selection. "
            "Adjust sidebar filters or load data in **Dataset Management**."
        )
        return False
    return True


def render_cohort_page(df: Optional[pd.DataFrame], currency: str) -> None:
    """Monthly acquisition cohorts, retention heatmap, repeat buyers, and purchase lifecycle."""
    st.title("🔁 Cohort & Retention Analysis")
    st.caption("Track customer acquisition cohorts, month-over-month retention %, and lifecycle stages.")
    if not _require_data(df):
        return

    with st.spinner("Computing acquisition cohorts and customer lifecycles..."):
        res = compute_cohort_analysis(df)

    m = res.metrics
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Acquisition Cohorts", str(m["total_cohorts"]), "Monthly cohorts", "navy")
    with c2:
        render_kpi_card("Avg Month-1 Retention", f"{m['avg_month1_retention_pct']:.1f}%", "Returning next month", "purple")
    with c3:
        render_kpi_card("Overall Repeat Rate", f"{m['overall_repeat_rate_pct']:.1f}%", "2+ distinct orders", "navy")
    with c4:
        render_kpi_card("Median Order Gap", f"{m['median_interpurchase_days']:.1f} days", "Inter-purchase cadence", "purple")

    st.plotly_chart(plot_cohort_heatmap(res.retention_pct), width="stretch")

    col_l, col_r = st.columns(2, gap="medium")
    with col_l:
        st.plotly_chart(plot_new_vs_returning(res.monthly_repeat_summary), width="stretch")
    with col_r:
        st.plotly_chart(plot_lifecycle_stages(res.lifecycle_summary), width="stretch")

    st.markdown("#### Customer Lifecycle Summary")
    st.dataframe(res.lifecycle_summary, width="stretch", hide_index=True)

    with st.expander("View Cohort Revenue Matrix & Monthly Repeat Table"):
        st.markdown("**Cohort Revenue**")
        st.dataframe(res.cohort_revenue, width="stretch")
        st.markdown("**Monthly Repeat Summary**")
        st.dataframe(res.monthly_repeat_summary, width="stretch", hide_index=True)

    st.download_button(
        "Download Cohort Workbook (Excel)",
        data=dataframes_to_excel_bytes(
            {
                "Retention_Pct": res.retention_pct.reset_index(),
                "Cohort_Counts": res.cohort_counts.reset_index(),
                "Cohort_Revenue": res.cohort_revenue.reset_index(),
                "Lifecycle_Summary": res.lifecycle_summary,
                "Monthly_Repeat": res.monthly_repeat_summary,
            }
        ),
        file_name="cohort_retention_analysis.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )


def render_clv_page(df: Optional[pd.DataFrame], db: DatabaseManager, currency: str) -> None:
    """Leakage-free Customer Lifetime Value Prediction with model comparison & explainability."""
    st.title("💎 Customer Lifetime Value (CLV) Prediction")
    st.caption(
        "Leakage-free temporal regression: features computed strictly before cutoff date; "
        "target is actual future spend inside the holdout horizon."
    )
    if not _require_data(df):
        return

    c1, c2 = st.columns([1, 2])
    horizon_days = c1.slider("Prediction horizon (days)", min_value=30, max_value=120, value=90, step=15)
    run_btn = c2.button("Train & Evaluate CLV Models", type="primary")

    if run_btn or "clv_result" not in st.session_state:
        try:
            with st.spinner("Training Ridge, Random Forest & Gradient Boosting CLV models..."):
                res = train_and_predict_clv(df, horizon_days=horizon_days, save_model=True)
                st.session_state["clv_result"] = res
                db.log_model_run(
                    model_name="CLV Prediction",
                    model_type="regression",
                    algorithm=res.best_model_name,
                    metrics=res.metrics,
                    params={"horizon_days": res.horizon_days, "cutoff_date": res.cutoff_date},
                    data_rows=len(res.predictions_df),
                    artifact_path=res.model_artifact_path,
                    notes="Temporal cutoff split (no future leakage).",
                )
        except Exception as exc:
            logger.exception("CLV training failed")
            st.error(f"CLV modeling failed: {exc}")
            return

    res = st.session_state["clv_result"]
    st.info(f"**Methodology Note:** {res.limitations}")

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Winning Model", res.best_model_name, f"Horizon: {res.horizon_days} days", "navy")
    with k2:
        render_kpi_card("Holdout MAE", f"{currency}{res.metrics['mae']:,.2f}", f"RMSE: {currency}{res.metrics['rmse']:,.2f}", "purple")
    with k3:
        render_kpi_card("Holdout R²", f"{res.metrics['r2_score']:.3f}", f"Spearman ρ: {res.metrics['spearman_corr']:.3f}", "navy")
    with k4:
        tot_pred = float(res.predictions_df["predicted_next_horizon_clv"].sum())
        render_kpi_card(f"Est. Next-{res.horizon_days}d Total", f"{currency}{tot_pred:,.0f}", f"{len(res.predictions_df):,} customers", "purple")

    st.markdown("#### Model Evaluation Comparison (Holdout Test Set)")
    st.dataframe(res.model_comparison, width="stretch", hide_index=True)

    g1, g2 = st.columns(2, gap="medium")
    with g1:
        st.plotly_chart(plot_clv_actual_vs_pred(res.holdout_df, currency=currency), width="stretch")
    with g2:
        st.plotly_chart(plot_feature_importance(res.feature_importance, "CLV Feature Importance (%)"), width="stretch")

    st.markdown("#### Predicted CLV Value Segments")
    st.dataframe(res.segment_summary, width="stretch", hide_index=True)

    st.markdown("#### Customer-Level CLV Estimates")
    seg_filter = st.selectbox(
        "Filter CLV Segment",
        ["All Segments"] + res.segment_summary["clv_segment"].tolist(),
    )
    view_tbl = (
        res.predictions_df
        if seg_filter == "All Segments"
        else res.predictions_df.loc[res.predictions_df["clv_segment"] == seg_filter]
    )
    st.dataframe(view_tbl.head(500), width="stretch", hide_index=True)

    st.download_button(
        "Download CLV Predictions (CSV)",
        data=dataframe_to_csv_bytes(res.predictions_df),
        file_name="clv_predictions.csv",
        mime="text/csv",
    )


def render_churn_page(df: Optional[pd.DataFrame], db: DatabaseManager, currency: str) -> None:
    """Leakage-free Customer Churn Risk Classification with ROC, Confusion Matrix & Strategies."""
    st.title("⚠️ Customer Churn Prediction & Risk Analysis")
    st.caption(
        "Supervised ML classification estimating inactivity/churn risk using a documented "
        "temporal inactivity cutoff (zero future data leakage)."
    )
    if not _require_data(df):
        return

    c1, c2 = st.columns([1, 2])
    inactivity_days = c1.slider("Inactivity churn window (days)", min_value=30, max_value=120, value=90, step=15)
    run_btn = c2.button("Train & Evaluate Churn Models", type="primary")

    if run_btn or "churn_result" not in st.session_state:
        try:
            with st.spinner("Training Logistic Regression, Random Forest & Gradient Boosting..."):
                res = train_and_predict_churn(df, inactivity_days=inactivity_days, save_model=True)
                st.session_state["churn_result"] = res
                db.log_model_run(
                    model_name="Churn Prediction",
                    model_type="classification",
                    algorithm=res.best_model_name,
                    metrics=res.metrics,
                    params={
                        "inactivity_days": res.inactivity_days,
                        "cutoff_date": res.cutoff_date,
                        "base_churn_rate_pct": res.base_churn_rate_pct,
                    },
                    data_rows=len(res.predictions_df),
                    artifact_path=res.model_artifact_path,
                    notes="Non-contractual inactivity proxy label.",
                )
        except Exception as exc:
            logger.exception("Churn training failed")
            st.error(f"Churn modeling failed: {exc}")
            return

    res = st.session_state["churn_result"]
    st.warning(f"**Important Dataset Limitations:** {res.limitations}")

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Winning Classifier", res.best_model_name, f"Base rate: {res.base_churn_rate_pct:.1f}%", "navy")
    with k2:
        render_kpi_card("ROC-AUC (Holdout)", f"{res.metrics['roc_auc']:.3f}", f"PR-AUC: {res.metrics['pr_auc']:.3f}", "purple")
    with k3:
        render_kpi_card("F1-Score", f"{res.metrics['f1_score']:.3f}", f"Prec: {res.metrics['precision']:.3f} | Rec: {res.metrics['recall']:.3f}", "navy")
    with k4:
        high_n = int((res.predictions_df["risk_group"] == "High Risk").sum())
        render_kpi_card("High Risk Customers", f"{high_n:,}", f"≥65% churn probability", "purple")

    st.markdown("#### Classifier Comparison (Stratified Holdout Set)")
    st.dataframe(res.model_comparison, width="stretch", hide_index=True)

    g1, g2 = st.columns(2, gap="medium")
    with g1:
        st.plotly_chart(plot_confusion_matrix(res.confusion_mat), width="stretch")
    with g2:
        st.plotly_chart(plot_roc_curve(res.roc_curve_df, res.metrics["roc_auc"]), width="stretch")

    g3, g4 = st.columns([1.2, 1], gap="medium")
    with g3:
        st.plotly_chart(plot_feature_importance(res.feature_importance, "Key Drivers of Churn Risk (%)"), width="stretch")
    with g4:
        st.markdown("#### Risk Group Summary")
        st.dataframe(res.risk_summary, width="stretch", hide_index=True)
        for group, strategy in RETENTION_STRATEGIES.items():
            render_recommendation_card(group, "Retention Playbook", strategy, [])

    st.markdown("#### Customer Churn Risk Scores")
    risk_filter = st.selectbox("Filter Risk Group", ["All Groups", "High Risk", "Medium Risk", "Low Risk"])
    view_tbl = (
        res.predictions_df
        if risk_filter == "All Groups"
        else res.predictions_df.loc[res.predictions_df["risk_group"] == risk_filter]
    )
    st.dataframe(view_tbl.head(500), width="stretch", hide_index=True)

    st.download_button(
        "Download Churn Risk Predictions (CSV)",
        data=dataframe_to_csv_bytes(res.predictions_df),
        file_name="churn_risk_predictions.csv",
        mime="text/csv",
    )


def render_forecasting_page(df: Optional[pd.DataFrame], db: DatabaseManager, currency: str) -> None:
    """Daily, Weekly, and Monthly sales forecasting with uncertainty intervals & backtest."""
    st.title("🔮 Sales Revenue Forecasting")
    st.caption("Chronological backtest + forward time-series estimates with empirical uncertainty bands.")
    if not _require_data(df):
        return

    c1, c2 = st.columns(2)
    freq_label = c1.selectbox("Forecast Granularity", ["Daily", "Weekly", "Monthly"], index=1)
    freq_code = {"Daily": "D", "Weekly": "W", "Monthly": "M"}[freq_label]
    default_h = {"D": 28, "W": 8, "M": 3}[freq_code]
    max_h = {"D": 60, "W": 16, "M": 6}[freq_code]
    horizon = c2.slider(f"Forecast Horizon ({freq_label} periods)", min_value=2, max_value=max_h, value=default_h)

    try:
        res = run_sales_forecast(df, frequency=freq_code, horizon=horizon)
        if st.button("Log Forecast Run to Monitoring"):
            db.log_model_run(
                model_name=f"Sales Forecast ({freq_label})",
                model_type="time_series",
                algorithm=res.model_name,
                metrics=res.metrics,
                params={"frequency": freq_code, "horizon": horizon},
                data_rows=len(res.history_df),
                notes=f"Baseline RMSE={res.baseline_metrics['rmse']}",
            )
            st.success("Forecast run logged to Model Monitoring.")
    except Exception as exc:
        logger.exception("Forecast failed")
        st.error(f"Forecasting failed: {exc}")
        return

    st.info(f"**Forecast Disclaimer:** {res.disclaimer}")

    m = res.metrics
    bm = res.baseline_metrics
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Model RMSE", f"{currency}{m['rmse']:,.0f}", f"Baseline: {currency}{bm['rmse']:,.0f}", "navy")
    with k2:
        render_kpi_card("Model MAE", f"{currency}{m['mae']:,.0f}", f"Baseline: {currency}{bm['mae']:,.0f}", "purple")
    with k3:
        render_kpi_card("sMAPE", f"{m['smape_pct']:.1f}%", f"Baseline: {bm['smape_pct']:.1f}%", "navy")
    with k4:
        est_sum = float(res.forecast_df["forecast_revenue"].sum())
        render_kpi_card(f"Total Est. Next {horizon} {freq_label[0]}", f"{currency}{est_sum:,.0f}", "Probabilistic sum", "purple")

    st.plotly_chart(
        plot_sales_forecast(
            res.history_df,
            res.holdout_df,
            res.forecast_df,
            currency=currency,
            title=f"{freq_label} Revenue: Historical Actual, Holdout Backtest & Forecast",
        ),
        width="stretch",
    )

    t1, t2 = st.columns(2, gap="medium")
    with t1:
        st.markdown("#### Forward Forecast Table (with 80% / 95% Intervals)")
        st.dataframe(res.forecast_df, width="stretch", hide_index=True)
    with t2:
        st.markdown("#### Chronological Holdout Backtest")
        st.dataframe(res.holdout_df, width="stretch", hide_index=True)

    st.download_button(
        "Download Forecast Results (CSV)",
        data=dataframe_to_csv_bytes(res.forecast_df),
        file_name=f"sales_forecast_{freq_label.lower()}.csv",
        mime="text/csv",
    )


def render_anomaly_page(df: Optional[pd.DataFrame], currency: str) -> None:
    """Statistical + IsolationForest anomaly detection with DQ vs business explanations."""
    st.title("🚨 Anomaly Detection")
    st.caption(
        "Detects unusual daily revenue spikes/drops and abnormal invoices — distinguishing genuine "
        "wholesale/seasonal events from potential data-quality issues."
    )
    if not _require_data(df):
        return

    c1, c2 = st.columns(2)
    z_thresh = c1.slider("Daily Z-score threshold", min_value=1.8, max_value=4.0, value=2.5, step=0.1)
    contam = c2.slider("IsolationForest contamination", min_value=0.005, max_value=0.05, value=0.02, step=0.005, format="%.3f")

    res = detect_revenue_and_transaction_anomalies(df, z_threshold=z_thresh, contamination=contam)
    st.session_state["anomaly_result"] = res
    s = res.summary

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Revenue Anomalies", str(s["revenue_anomalies_count"]), f"{s['revenue_spikes']} spikes · {s['revenue_drops']} drops", "navy")
    with k2:
        render_kpi_card("Invoice Outliers", str(s["transaction_anomalies_count"]), f"of {s['invoices_analyzed']:,} invoices", "purple")
    with k3:
        render_kpi_card("Potential DQ Flags", str(s["potential_data_quality_flags"]), "Verify price/manual entries", "navy")
    with k4:
        render_kpi_card("Days Analyzed", str(s["days_analyzed"]), "Rolling Z + IQR + IsoForest", "purple")

    st.plotly_chart(plot_revenue_anomalies(res.daily_series, currency=currency), width="stretch")

    tab_rev, tab_tx = st.tabs(["Daily Revenue Anomalies", "Abnormal Invoice Patterns"])
    with tab_rev:
        if res.revenue_anomalies.empty:
            st.info("No daily revenue anomalies crossed the active thresholds.")
        else:
            st.dataframe(
                res.revenue_anomalies[
                    ["date_only", "revenue", "orders", "deviation_pct", "z_score", "anomaly_type", "explanation"]
                ],
                width="stretch",
                hide_index=True,
            )
    with tab_tx:
        if res.transaction_anomalies.empty:
            st.info("No abnormal invoice patterns detected.")
        else:
            st.dataframe(
                res.transaction_anomalies[
                    ["invoice_no", "invoice_date", "customer_id", "country", "total_price", "total_units", "unique_items", "max_unit_price", "anomaly_category", "explanation"]
                ].head(200),
                width="stretch",
                hide_index=True,
            )


def render_bi_assistant_page(df: Optional[pd.DataFrame], db: DatabaseManager, currency: str) -> None:
    """Safe natural-language Business Intelligence Assistant (SQLite BI + optional Gemini AI)."""
    from src.ai import CustomerIntelligenceAssistant, GeminiProvider, build_analytics_context

    st.title("🤖 AI Business Intelligence Assistant")
    st.caption(
        "Ask business questions in plain English. Every answer is computed strictly from "
        "parameterized read-only SQLite queries and real analytics models — zero hallucinated results."
    )

    if "bi_chat_history" not in st.session_state:
        st.session_state["bi_chat_history"] = []

    provider = GeminiProvider()
    llm_ready = provider.is_configured()

    # Engine mode selector (keeps verified SQLite BI working even without a Gemini key)
    mode_col, status_col = st.columns([2.2, 1.8])
    with mode_col:
        engine_mode = st.radio(
            "Answer Engine",
            options=["SQLite BI Engine (Instant)", "Gemini LLM (Grounded AI)"],
            index=0,
            horizontal=True,
            key="bi_engine_mode",
        )
    with status_col:
        st.write("")
        if llm_ready:
            st.success(f"Gemini ready (`{provider.model}`)")
        elif engine_mode == "Gemini LLM (Grounded AI)":
            st.error("Gemini API key missing — configure `[gemini] api_key` in Streamlit Secrets.")
        else:
            st.info("SQLite BI active · Add Gemini API key in Secrets for LLM explanations.")

    st.markdown("#### Quick Question Suggestions")
    q_cols = st.columns(3)
    clicked_prompt = None
    for idx, q_text in enumerate(PRESET_QUESTIONS):
        if q_cols[idx % 3].button(q_text, key=f"preset_q_{idx}", width="stretch"):
            clicked_prompt = q_text

    # Display conversation history clearly above the visible input controls
    if st.session_state["bi_chat_history"]:
        hdr_l, hdr_r = st.columns([4, 1])
        hdr_l.markdown("#### Conversation")
        if hdr_r.button("Clear Conversation", key="bi_clear_btn", width="stretch"):
            st.session_state["bi_chat_history"] = []
            st.rerun()

        for turn in st.session_state["bi_chat_history"]:
            with st.chat_message("user"):
                st.write(turn["question"])
            with st.chat_message("assistant"):
                reply = turn["reply"]
                if reply.get("is_error"):
                    st.error(reply["answer"])
                else:
                    st.markdown(reply["answer"])
                if reply.get("dataframe") is not None:
                    st.dataframe(reply["dataframe"], width="stretch", hide_index=True)
                st.caption(f"Source: `{reply['source']}`")

    # Always-visible inline message submission form inside main page flow
    # (prevents missing input on Streamlit Cloud / narrow iframes / scrolled viewports)
    st.markdown("#### Ask a Business Question")
    with st.form("bi_assistant_inline_form", clear_on_submit=True):
        in_col, btn_col = st.columns([5, 1])
        inline_text = in_col.text_input(
            "Ask about revenue, customers, products, RFM, CLV, churn, rules, or anomalies",
            placeholder="e.g., What is our total revenue, customers, and average order value?",
            label_visibility="collapsed",
            key="bi_inline_question_input",
        )
        inline_submit = btn_col.form_submit_button("Send", type="primary", width="stretch")

    # Also render pinned bottom chat_input at top-level (never hidden inside tabs)
    chat_bar_input = st.chat_input(
        "Ask about revenue, customers, products, RFM, CLV, churn, rules, or anomalies...",
        key="bi_bottom_chat_input",
    )

    prompt = (
        clicked_prompt
        or (inline_text.strip() if inline_submit and inline_text and inline_text.strip() else None)
        or (chat_bar_input.strip() if chat_bar_input and chat_bar_input.strip() else None)
    )

    if prompt:
        if engine_mode == "Gemini LLM (Grounded AI)":
            assistant = CustomerIntelligenceAssistant(provider=provider)
            context = build_analytics_context(
                db=db,
                df=df,
                rfm_df=st.session_state.get("rfm_df"),
                seg_result=st.session_state.get("seg_result"),
                clv_result=st.session_state.get("clv_result"),
                churn_result=st.session_state.get("churn_result"),
                mba_result=st.session_state.get("mba_result"),
                anomaly_result=st.session_state.get("anomaly_result"),
                currency=currency,
            )
            prior = []
            for t in st.session_state["bi_chat_history"]:
                prior.append({"role": "user", "content": t["question"]})
                if not t["reply"].get("is_error"):
                    prior.append({"role": "assistant", "content": t["reply"]["answer"]})

            with st.spinner("Querying verified analytics & generating Gemini AI response..."):
                llm_reply = assistant.ask(question=prompt, context=context, chat_history=prior)
            reply = {
                "intent": "llm_response" if llm_reply.ok else llm_reply.error_type,
                "answer": llm_reply.answer,
                "dataframe": None,
                "source": (
                    f"Google Gemini ({llm_reply.model}) · {', '.join(llm_reply.sources_used[:3])}"
                    if llm_reply.ok
                    else f"Gemini AI ({llm_reply.error_type})"
                ),
                "is_error": not llm_reply.ok,
            }
        else:
            reply = answer_business_question(
                question=prompt,
                db=db,
                df=df,
                rfm_df=st.session_state.get("rfm_df"),
                seg_result=st.session_state.get("seg_result"),
                clv_result=st.session_state.get("clv_result"),
                churn_result=st.session_state.get("churn_result"),
                mba_result=st.session_state.get("mba_result"),
                anomaly_result=st.session_state.get("anomaly_result"),
                currency=currency,
            )
            reply["is_error"] = reply.get("intent") in {"blocked_sql", "empty"}

        st.session_state["bi_chat_history"].append({"question": prompt, "reply": reply})
        st.rerun()


def render_customer_drilldown_page(df: Optional[pd.DataFrame], db: DatabaseManager, currency: str) -> None:
    """Individual Customer 360 drill-down with DB transactions, RFM, CLV, churn & hybrid recs."""
    st.title("👤 Customer 360 Drill-Down")
    st.caption("Inspect any individual customer's real transaction history, risk profile, value & recommendations.")
    if not _require_data(df):
        return

    cust_ids = sorted(df["customer_id"].astype(str).unique().tolist())
    # Default to highest-spending customer for immediate insight.
    top_cust_id = str(df.groupby("customer_id")["total_price"].sum().idxmax())
    default_idx = cust_ids.index(top_cust_id) if top_cust_id in cust_ids else 0
    selected_id = st.selectbox("Search or Select Customer ID", cust_ids, index=default_idx)

    tx_df = db.query_customer_transactions(selected_id)
    if tx_df.empty:
        tx_df = df.loc[df["customer_id"].astype(str) == str(selected_id)].sort_values("invoice_date", ascending=False)

    orders = int(tx_df["invoice_no"].nunique())
    spend = float(tx_df["total_price"].sum())
    units = int(tx_df["quantity"].sum())
    unique_items = int(tx_df["description"].nunique())
    country = str(tx_df["country"].iloc[0]) if "country" in tx_df.columns and not tx_df.empty else "Unknown"

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Customer ID", selected_id, f"Country: {country}", "navy")
    with c2:
        render_kpi_card("Total Spend", f"{currency}{spend:,.2f}", f"AOV: {currency}{spend / max(1, orders):,.2f}", "purple")
    with c3:
        render_kpi_card("Orders / Units", f"{orders:,} orders", f"{units:,} units · {unique_items} items", "navy")
    with c4:
        rfm_df = st.session_state.get("rfm_df")
        seg_label = "Not computed"
        if rfm_df is not None:
            m = rfm_df.loc[rfm_df["customer_id"].astype(str) == selected_id]
            if not m.empty:
                seg_label = str(m["rfm_segment"].iloc[0])
        render_kpi_card("RFM Segment", seg_label, f"Last order: {tx_df['invoice_date'].max().strftime('%Y-%m-%d')}", "purple")

    # Show CLV & Churn if trained
    clv_res = st.session_state.get("clv_result")
    churn_res = st.session_state.get("churn_result")
    if clv_res is not None or churn_res is not None:
        pc1, pc2 = st.columns(2)
        if clv_res is not None:
            cm = clv_res.predictions_df.loc[clv_res.predictions_df["customer_id"].astype(str) == selected_id]
            if not cm.empty:
                r = cm.iloc[0]
                pc1.success(
                    f"**Estimated Next-{clv_res.horizon_days}d CLV:** {currency}{r['predicted_next_horizon_clv']:,.2f} "
                    f"| Segment: **{r['clv_segment']}**"
                )
        if churn_res is not None:
            chm = churn_res.predictions_df.loc[churn_res.predictions_df["customer_id"].astype(str) == selected_id]
            if not chm.empty:
                r = chm.iloc[0]
                pc2.warning(
                    f"**Churn Risk:** {r['churn_risk_pct']:.1f}% (**{r['risk_group']}**) — "
                    f"{r['recommended_strategy']}"
                )

    t1, t2 = st.columns([1.2, 1], gap="medium")
    with t1:
        top_cust_prods = (
            tx_df.groupby("description", as_index=False)["total_price"]
            .sum()
            .sort_values("total_price", ascending=False)
            .head(8)
        )
        st.plotly_chart(
            plot_top_horizontal_bar(top_cust_prods, "description", "total_price", "Customer's Top Purchased Products", THEME_COLORS["royal_navy"]),
            width="stretch",
        )
    with t2:
        st.markdown("#### Hybrid Recommendations (Item-CF + Apriori)")
        if "cf_model" not in st.session_state:
            with st.spinner("Building Item-CF similarity matrix..."):
                st.session_state["cf_model"] = build_item_cf_model(df, max_products=300, min_buyers=3)
        mba_res = st.session_state.get("mba_result")
        hyb = get_hybrid_recommendations(
            customer_id=selected_id,
            transactions_df=df,
            cf_model=st.session_state["cf_model"],
            rules_df=mba_res.rules if mba_res else None,
            top_n=4,
            exclude_purchased=True,
        )
        for rec in hyb["recommendations"]:
            render_recommendation_card(
                rec["product"],
                rec["method"],
                rec["reason"],
                [f"Score: {rec['hybrid_score']:.3f}"],
            )
        if not hyb["recommendations"]:
            st.info(hyb["message"])

    st.markdown("#### Transaction History (from SQLite)")
    st.dataframe(tx_df.head(300), width="stretch", hide_index=True)


def render_model_monitoring_page(db: DatabaseManager) -> None:
    """Track all trained ML model runs, metrics, params, and saved artifacts."""
    st.title("📡 Model Performance Monitoring")
    st.caption("Audit trail of real training & evaluation runs persisted in SQLite (`model_runs`).")

    runs_df = db.get_model_runs(limit=100)
    artifacts = list(MODELS_DIR.glob("*.joblib"))

    k1, k2, k3 = st.columns(3)
    with k1:
        render_kpi_card("Logged Model Runs", str(len(runs_df)), "SQLite model_runs table", "navy")
    with k2:
        render_kpi_card("Saved Artifacts", str(len(artifacts)), f"Folder: {MODELS_DIR.name}/", "purple")
    with k3:
        total_mb = sum(p.stat().st_size for p in artifacts) / (1024 * 1024) if artifacts else 0.0
        render_kpi_card("Artifact Footprint", f"{total_mb:.2f} MB", "Joblib serialized bundles", "navy")

    st.markdown("#### Saved Model Artifacts on Disk")
    if artifacts:
        art_rows = [
            {
                "artifact": p.name,
                "size_kb": round(p.stat().st_size / 1024, 2),
                "path": str(p),
            }
            for p in sorted(artifacts)
        ]
        st.dataframe(pd.DataFrame(art_rows), width="stretch", hide_index=True)
    else:
        st.info("No serialized `.joblib` model artifacts saved yet.")

    st.markdown("#### Evaluation Run History")
    if runs_df.empty:
        st.info(
            "No runs logged yet. Train models in **CLV Prediction**, **Churn Prediction**, "
            "**Customer Segmentation**, or click *Log Forecast Run* in **Sales Forecasting**."
        )
    else:
        # Pretty-format JSON metrics into readable summary strings.
        display_df = runs_df.copy()
        display_df["metrics_summary"] = display_df["metrics_json"].apply(
            lambda s: ", ".join(f"{k}={v}" for k, v in json.loads(s).items()) if s else ""
        )
        st.dataframe(
            display_df[["run_id", "model_name", "model_type", "algorithm", "metrics_summary", "data_rows", "trained_at", "notes"]],
            width="stretch",
            hide_index=True,
        )
        st.download_button(
            "Download Model Monitoring Log (CSV)",
            data=dataframe_to_csv_bytes(runs_df),
            file_name="model_monitoring_runs.csv",
            mime="text/csv",
        )


def render_about_page() -> None:
    """Professional project About page detailing architecture, dataset, ML & limitations."""
    render_hero(
        title=PROJECT_TITLE,
        subtitle=(
            "A production-quality Customer Intelligence & Predictive Analytics Platform built with "
            "Python, Streamlit, Scikit-learn, MLxtend, Plotly, ReportLab, and SQLite."
        ),
        badge="About the Platform",
    )

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        st.markdown(
            f"""
            <div class="info-card">
                <h4 style="margin-top:0; color:#1E3A8A;">Genuine Dataset Attribution</h4>
                <p style="font-size:0.9rem; color:#334155;">
                    <strong>{UCI_DATASET_INFO['name']}</strong><br>
                    {UCI_DATASET_INFO['description']}
                </p>
                <p style="font-size:0.84rem; color:#475569; margin-bottom:0;">
                    <strong>Author:</strong> {UCI_DATASET_INFO['author']}<br>
                    <strong>License:</strong> {UCI_DATASET_INFO['license']}<br>
                    <strong>Citation:</strong> {UCI_DATASET_INFO['citation']}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="info-card">
                <h4 style="margin-top:0; color:#5B21B6;">Integrity & Anti-Leakage Principles</h4>
                <ul style="font-size:0.88rem; color:#334155; padding-left:1.1rem; line-height:1.65;">
                    <li>Zero synthetic data, fake KPIs, or fabricated model accuracy.</li>
                    <li>Temporal cutoff splits ensure future revenue/activity never leaks into CLV or Churn features.</li>
                    <li>Forecasting uses chronological holdout backtests benchmarked against a moving-average baseline.</li>
                    <li>AI BI Assistant routes questions strictly to parameterized read-only SQLite queries — zero arbitrary SQL execution.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("### Machine Learning & Analytical Techniques")
    tech_table = pd.DataFrame(
        [
            ("RFM & Loyalty Analysis", "Quantile scoring (1–5)", "Recency, Frequency, Monetary tiers & segment revenue share"),
            ("Customer Segmentation", "K-Means + PCA (Scikit-learn)", "Elbow inertia, Silhouette score, 2D PCA & 3D RFM scatter"),
            ("CLV Prediction", "Ridge, Random Forest, Gradient Boosting", "Holdout MAE, RMSE, R², Spearman rank correlation, feature importance"),
            ("Churn Prediction", "Logistic Regression, Random Forest, GBM", "Confusion matrix, Precision, Recall, F1, ROC-AUC, PR-AUC"),
            ("Sales Forecasting", "Ridge Trend + Fourier Seasonality", "Chronological MAE, RMSE, sMAPE, MAPE, 80%/95% uncertainty bands"),
            ("Anomaly Detection", "Rolling Z-Score + IQR + IsolationForest", "Daily revenue spikes/drops & DQ vs wholesale invoice flags"),
            ("Market Basket Analysis", "Apriori & FP-Growth (MLxtend)", "Frequent itemsets, Support, Confidence, Lift, Leverage, Conviction"),
            ("Hybrid Recommendations", "Item-Based CF (Cosine) + Apriori", "Shared-buyer similarity + association rules, filters purchased items"),
        ],
        columns=["Capability", "Algorithm / Method", "Key Metrics & Outputs"],
    )
    st.dataframe(tech_table, width="stretch", hide_index=True)

    st.markdown("### Key Dataset Limitations")
    st.info(
        "The UCI Online Retail dataset spans roughly 12 months (Dec 2010–Dec 2011) for a UK-based non-store "
        "retailer heavily serving wholesale gift buyers. Annual seasonal shoppers and bulk B2B purchase cycles "
        "mean inactivity-based churn labels are proxies rather than confirmed cancellations, and revenue forecasts "
        "should be interpreted alongside their uncertainty intervals rather than as guarantees."
    )
