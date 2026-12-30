"""Main Streamlit application entry point with RBAC Authentication & Admin Panel.

Preserves all 17 Customer Intelligence & Predictive Analytics pages while adding
secure Argon2id login, session timeout, role-based access control (ADMIN, ANALYST,
VIEWER), audit logging, and a dedicated dark navy/purple Admin Console.
"""

from datetime import datetime, timezone
import html
from typing import Dict, Optional

import pandas as pd
import streamlit as st

from src.auth import (
    AuthService,
    clear_user_session,
    get_allowed_pages,
    has_permission,
)
from src.auth.auth_service import PAGE_REQUIRED_PERMISSION
from src.config import (
    CLEANED_PARQUET_PATH,
    DB_PATH,
    PROJECT_SHORT_TITLE,
    ensure_directories,
)
from src.database import DatabaseManager
from src.database.admin_db import AdminRepository
from src.logger import get_logger
from src.ui.admin_pages import (
    ADMIN_NAV_PAGES,
    render_access_denied,
    render_admin_dashboard_page,
    render_audit_logs_page,
    render_change_password_page,
    render_dataset_admin_page,
    render_login_page,
    render_model_admin_page,
    render_system_settings_page,
    render_user_management_page,
)
from src.ui.advanced_pages import (
    render_about_page,
    render_anomaly_page,
    render_bi_assistant_page,
    render_churn_page,
    render_clv_page,
    render_cohort_page,
    render_customer_drilldown_page,
    render_forecasting_page,
    render_model_monitoring_page,
)
from src.ui.ai_assistant_page import render_ai_assistant_page
from src.ui.pages import (
    render_customer_analytics_page,
    render_dataset_management_page,
    render_market_basket_page,
    render_overview_page,
    render_recommendations_page,
    render_reports_page,
    render_rfm_page,
    render_segmentation_page,
)
from src.ui.styles import inject_dashboard_styles

logger = get_logger("cba.app")

NAV_PAGES = [
    "🏠 Executive Overview",
    "📈 Customer Analytics",
    "🔁 Cohort & Retention",
    "🧮 RFM Analysis",
    "🎯 Customer Segmentation",
    "💎 CLV Prediction",
    "⚠️ Churn Prediction",
    "🔮 Sales Forecasting",
    "🚨 Anomaly Detection",
    "🛒 Market Basket Analysis",
    "✨ AI Recommendations",
    "🧠 Customer Intelligence AI",
    "🤖 AI BI Assistant",
    "👤 Customer Drill-Down",
    "📡 Model Monitoring",
    "🗂️ Dataset Management",
    "📄 Reports & Exports",
    "ℹ️ About Project",
]


def load_active_transactions(db: DatabaseManager) -> pd.DataFrame | None:
    """Hydrate active validated transactions from session state, Parquet, or SQLite."""
    if "active_df" in st.session_state and isinstance(st.session_state["active_df"], pd.DataFrame):
        return st.session_state["active_df"]

    try:
        if CLEANED_PARQUET_PATH.exists():
            df = pd.read_parquet(CLEANED_PARQUET_PATH)
            if not df.empty:
                df["invoice_date"] = pd.to_datetime(df["invoice_date"], errors="coerce")
                st.session_state["active_df"] = df
                return df
    except Exception as exc:
        logger.warning("Failed to read cached cleaned Parquet: %s", exc)

    try:
        db_df = db.load_transactions()
        if not db_df.empty:
            st.session_state["active_df"] = db_df
            return db_df
    except Exception as exc:
        logger.warning("Failed to load transactions from SQLite: %s", exc)

    return None


def apply_global_filters(
    df: pd.DataFrame | None,
    date_range: tuple | None,
    countries: list[str],
    product_query: str,
) -> tuple[pd.DataFrame | None, bool]:
    """Apply sidebar global filters safely without mutating the source DataFrame."""
    if df is None or df.empty:
        return df, False

    filtered = df
    is_filtered = False

    if date_range and len(date_range) == 2:
        start_d = pd.Timestamp(date_range[0])
        end_d = pd.Timestamp(date_range[1]) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
        min_d = df["invoice_date"].min().floor("D")
        max_d = df["invoice_date"].max().floor("D")
        if start_d.floor("D") > min_d or end_d.floor("D") < max_d:
            filtered = filtered.loc[
                (filtered["invoice_date"] >= start_d) & (filtered["invoice_date"] <= end_d)
            ]
            is_filtered = True

    if countries:
        filtered = filtered.loc[filtered["country"].isin(countries)]
        is_filtered = True

    if product_query and product_query.strip():
        q = product_query.strip()
        filtered = filtered.loc[
            filtered["description"].astype(str).str.contains(q, case=False, na=False, regex=False)
        ]
        is_filtered = True

    return filtered, is_filtered


def render_sidebar(
    user: Dict[str, object],
    auth_service: AuthService,
    repo: AdminRepository,
    df: pd.DataFrame | None,
    db: DatabaseManager,
) -> tuple[str, str, str, pd.DataFrame | None, bool]:
    """Render authenticated sidebar with role-scoped navigation, Admin switcher & logout."""
    with st.sidebar:
        st.markdown(f"### 📊 {PROJECT_SHORT_TITLE}")
        role = str(user.get("role_name", "VIEWER"))
        role_color = {"ADMIN": "#A78BFA", "ANALYST": "#60A5FA", "VIEWER": "#34D399"}.get(role, "#CBD5E1")
        st.markdown(
            f"""
            <div class="sidebar-status" style="margin-bottom:0.5rem;">
                <strong>Signed in:</strong> {html.escape(str(user.get('full_name') or user.get('username')))}<br>
                <strong>User:</strong> <code>{html.escape(str(user.get('username')))}</code> ·
                <span style="color:{role_color}; font-weight:700;">{html.escape(role)}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Workspace switcher for Administrators only
        mode = "Analytics Platform"
        if has_permission(user, "admin:access"):
            mode = st.radio(
                "Workspace",
                options=["Analytics Platform", "Admin Console"],
                index=0 if st.session_state.get("app_mode", "Analytics Platform") == "Analytics Platform" else 1,
                horizontal=True,
                key="workspace_mode_switch",
            )
            st.session_state["app_mode"] = mode

        st.divider()

        if mode == "Admin Console":
            page = st.radio(
                "Admin Modules",
                options=ADMIN_NAV_PAGES,
                index=0,
                label_visibility="collapsed",
                key="admin_nav_radio",
            )
        else:
            allowed_pages = get_allowed_pages(user, NAV_PAGES)
            page = st.radio(
                "Navigate Modules",
                options=allowed_pages,
                index=0,
                label_visibility="collapsed",
                key="analytics_nav_radio",
            )

        st.divider()
        filtered_df = df
        is_filtered = False
        if mode == "Analytics Platform" and df is not None and not df.empty:
            with st.expander("Global Filters", expanded=False):
                min_date = df["invoice_date"].min().date()
                max_date = df["invoice_date"].max().date()
                date_range = st.date_input(
                    "Date Range",
                    value=(min_date, max_date),
                    min_value=min_date,
                    max_value=max_date,
                )
                all_countries = sorted(df["country"].dropna().astype(str).unique().tolist())
                sel_countries = st.multiselect("Countries (blank = all)", options=all_countries, default=[])
                prod_query = st.text_input("Product contains", value="", placeholder="e.g. TEACUP")
                filtered_df, is_filtered = apply_global_filters(
                    df,
                    date_range if isinstance(date_range, tuple) and len(date_range) == 2 else None,
                    sel_countries,
                    prod_query,
                )
                if is_filtered:
                    st.caption(f"Filtered: {len(filtered_df):,} / {len(df):,} rows")

        settings = repo.get_settings()
        currency_opts = ["£", "$", "€", "₹"]
        default_curr = settings.get("default_currency", "£")
        currency = st.selectbox(
            "Display Currency",
            options=currency_opts,
            index=currency_opts.index(default_curr) if default_curr in currency_opts else 0,
            help="Display symbol only; UCI Online Retail prices are recorded in GBP (£).",
        )

        counts = db.get_table_counts()
        st.markdown(
            f"""
            <div class="sidebar-status">
                <strong>Transactions:</strong> {counts.get('transactions', 0):,}<br>
                <strong>Customers:</strong> {counts.get('customers', 0):,}<br>
                <strong>ML Runs:</strong> {counts.get('model_runs', 0):,}<br>
                <strong>DB:</strong> {html.escape(DB_PATH.name)}
            </div>
            """,
            unsafe_allow_html=True,
        )

        if st.button("🔑 Change Password", width="stretch", key="change_pw_btn"):
            st.session_state["show_change_password"] = True
            st.rerun()

        if st.button("Sign Out", width="stretch", key="logout_btn"):
            auth_service.logout(user)
            clear_user_session(st.session_state)
            st.rerun()

    return mode, page, currency, filtered_df, is_filtered


def main() -> None:
    """Application entry point with authentication gate, RBAC, and error handling."""
    st.set_page_config(
        page_title=PROJECT_SHORT_TITLE,
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_dashboard_styles()
    ensure_directories()

    try:
        db = DatabaseManager()
        repo = AdminRepository()
        auth_service = AuthService(repo)

        user: Optional[Dict[str, object]] = st.session_state.get("auth_user")

        # Validate active session & inactivity timeout
        if user is not None:
            if auth_service.is_session_expired(user):
                auth_service.logout(user)
                clear_user_session(st.session_state)
                st.warning("Your session expired due to inactivity. Please sign in again.")
                user = None
            else:
                # Refresh active role/status from SQLite so deactivation takes immediate effect.
                fresh = repo.get_user_by_id(int(user["user_id"]))
                if fresh is None or not bool(fresh["is_active"]):
                    clear_user_session(st.session_state)
                    st.error("Your account is no longer active.")
                    user = None
                else:
                    user["role_name"] = str(fresh["role_name"])
                    user["is_active"] = bool(fresh["is_active"])
                    user["must_change_password"] = bool(fresh["must_change_password"])
                    user["last_activity_at"] = datetime.now(timezone.utc).isoformat()
                    st.session_state["auth_user"] = user

        if user is None:
            render_login_page(auth_service, repo)
            return

        raw_active_df = load_active_transactions(db)
        mode, selected_page, currency, view_df, is_filtered = render_sidebar(
            user, auth_service, repo, raw_active_df, db
        )

        # Self-service password change view for any authenticated user
        if st.session_state.get("show_change_password", False):
            render_change_password_page(user, auth_service)
            return

        if user.get("must_change_password"):
            st.warning(
                "Please update your temporary password using **🔑 Change Password** in the sidebar."
            )

        # --- ADMIN CONSOLE ROUTES ---
        if mode == "Admin Console":
            if selected_page == "🛡️ Admin Dashboard":
                render_admin_dashboard_page(user, raw_active_df, db, repo, currency)
            elif selected_page == "👥 User Management":
                render_user_management_page(user, auth_service, repo)
            elif selected_page == "🗄️ Dataset Administration":
                render_dataset_admin_page(user, db, repo, currency)
            elif selected_page == "🤖 Model Administration":
                render_model_admin_page(user, raw_active_df, db, repo)
            elif selected_page == "⚙️ System Settings":
                render_system_settings_page(user, auth_service, repo)
            elif selected_page == "📜 Audit & Login Logs":
                render_audit_logs_page(user, repo)
        else:
            # --- ANALYTICS PLATFORM ROUTES (all 17 pages, RBAC checked!) ---
            req_perm = PAGE_REQUIRED_PERMISSION.get(selected_page, "analytics:read")
            if not has_permission(user, req_perm):
                render_access_denied(user, req_perm, selected_page)
                return

            if is_filtered and selected_page not in {"🗂️ Dataset Management", "ℹ️ About Project", "📡 Model Monitoring"}:
                st.info(
                    f"**Global Filter Active:** Displaying **{len(view_df):,}** of "
                    f"**{len(raw_active_df):,}** validated transaction rows. "
                    "Clear filters in the sidebar to view the full dataset."
                )

            if selected_page == "🏠 Executive Overview":
                render_overview_page(view_df, db, currency)
            elif selected_page == "📈 Customer Analytics":
                render_customer_analytics_page(view_df, currency)
            elif selected_page == "🔁 Cohort & Retention":
                render_cohort_page(view_df, currency)
            elif selected_page == "🧮 RFM Analysis":
                render_rfm_page(view_df, db, currency)
            elif selected_page == "🎯 Customer Segmentation":
                render_segmentation_page(view_df, db, currency)
            elif selected_page == "💎 CLV Prediction":
                render_clv_page(raw_active_df if not is_filtered else view_df, db, currency)
            elif selected_page == "⚠️ Churn Prediction":
                render_churn_page(raw_active_df if not is_filtered else view_df, db, currency)
            elif selected_page == "🔮 Sales Forecasting":
                render_forecasting_page(view_df, db, currency)
            elif selected_page == "🚨 Anomaly Detection":
                render_anomaly_page(view_df, currency)
            elif selected_page == "🛒 Market Basket Analysis":
                render_market_basket_page(view_df)
            elif selected_page == "✨ AI Recommendations":
                render_recommendations_page(view_df, currency)
            elif selected_page == "🧠 Customer Intelligence AI":
                render_ai_assistant_page(
                    view_df,
                    db,
                    currency,
                    on_audit=lambda action, details: repo.log_audit_event(
                        str(user["username"]),
                        str(user["role_name"]),
                        action,
                        resource="llm_assistant",
                        status="SUCCESS" if details.get("ok", True) else "FAILURE",
                        details=details,
                    ),
                )
            elif selected_page == "🤖 AI BI Assistant":
                render_bi_assistant_page(view_df, db, currency)
            elif selected_page == "👤 Customer Drill-Down":
                render_customer_drilldown_page(raw_active_df, db, currency)
            elif selected_page == "📡 Model Monitoring":
                render_model_monitoring_page(db)
            elif selected_page == "🗂️ Dataset Management":
                render_dataset_management_page(db, currency)
            elif selected_page == "📄 Reports & Exports":
                render_reports_page(
                    view_df,
                    db,
                    currency,
                    on_export=lambda rtype, fname: auth_service.log_report_export(user, rtype, fname),
                )
            elif selected_page == "ℹ️ About Project":
                render_about_page()
    except PermissionError as exc:
        st.error(f"🚫 {exc}")
    except Exception as exc:
        logger.exception("Unhandled error in Streamlit app")
        st.error(
            "An unexpected error occurred while rendering the dashboard. "
            "Details have been written to `logs/app.log`."
        )
        st.exception(exc)

    st.markdown(
        '<div class="footer-bar">'
        "Customer Intelligence & Predictive Analytics Platform · Argon2id Auth & RBAC Secured · "
        "Genuine Data & Anti-Leakage ML"
        "</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
