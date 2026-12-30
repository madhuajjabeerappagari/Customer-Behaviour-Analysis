"""Secure Admin Panel UI: Login, Admin Dashboard, User/Dataset/Model Admin, Settings & Audit Logs.

Styled in dark navy and purple to match the Customer Intelligence Platform.
Every privileged operation verifies RBAC via require_permission().
"""

from datetime import datetime, timezone
import html
import json
from pathlib import Path
import shutil
from typing import Dict, Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.analysis import compute_kpis, compute_rfm
from src.auth import (
    ALL_ROLES,
    AuthService,
    bootstrap_admin_from_env_or_secrets,
    has_permission,
    require_permission,
)
from src.config import (
    BACKUPS_DIR,
    CHURN_MODEL_PATH,
    CLEANED_PARQUET_PATH,
    CLV_MODEL_PATH,
    DB_PATH,
    KMEANS_MODEL_PATH,
    PROJECT_TITLE,
    THEME_COLORS,
)
from src.database import DatabaseManager
from src.database.admin_db import AdminRepository
from src.logger import get_logger
from src.models import (
    run_kmeans_segmentation,
    run_sales_forecast,
    train_and_predict_churn,
    train_and_predict_clv,
)
from src.preprocessing import (
    CANONICAL_COLUMNS,
    REQUIRED_COLUMNS,
    auto_map_columns,
    clean_transactions,
    load_dataset_from_bytes,
    save_cleaned_dataset,
    validate_mapped_dataframe,
)
from src.reports import dataframe_to_csv_bytes
from src.ui.styles import render_hero, render_kpi_card

logger = get_logger("cba.ui.admin")

ADMIN_NAV_PAGES = [
    "🛡️ Admin Dashboard",
    "👥 User Management",
    "🗄️ Dataset Administration",
    "🤖 Model Administration",
    "⚙️ System Settings",
    "📜 Audit & Login Logs",
]


def _render_admin_banner(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div style="
            background: linear-gradient(125deg, #020617 0%, #0F172A 48%, #4C1D95 100%);
            color: #F8FAFC;
            padding: 1.5rem 1.85rem;
            border-radius: 16px;
            border: 1px solid rgba(167, 139, 250, 0.25);
            margin-bottom: 1.15rem;
            box-shadow: 0 12px 28px -12px rgba(15, 23, 42, 0.55);
        ">
            <span style="
                display:inline-block;
                background: rgba(124,58,237,0.32);
                color: #DDD6FE;
                font-size: 0.72rem;
                font-weight: 700;
                letter-spacing: 0.07em;
                text-transform: uppercase;
                padding: 0.24rem 0.68rem;
                border-radius: 999px;
                margin-bottom: 0.55rem;
            ">Secure Admin Console · RBAC Protected</span>
            <h2 style="margin:0 0 0.3rem 0; color:#FFFFFF; font-size:1.5rem;">{html.escape(title)}</h2>
            <p style="margin:0; color:#CBD5E1; font-size:0.9rem;">{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_access_denied(
    user: Optional[Dict[str, object]],
    required_permission: str,
    page_name: str,
) -> None:
    """Display a clear RBAC access-denied card."""
    role = user.get("role_name", "NONE") if user else "UNAUTHENTICATED"
    st.markdown(
        f"""
        <div style="
            background: #1E1B4B;
            color: #F8FAFC;
            border-left: 5px solid #E11D48;
            border-radius: 14px;
            padding: 1.4rem 1.6rem;
            margin: 1rem 0;
        ">
            <h3 style="margin:0 0 0.4rem 0; color:#FECDD3;">🚫 Access Denied</h3>
            <p style="margin:0; color:#E2E8F0; font-size:0.92rem;">
                Your current role (<strong>{html.escape(str(role))}</strong>) does not have permission
                to access <strong>{html.escape(page_name)}</strong>
                (requires <code>{html.escape(required_permission)}</code>).
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_login_page(auth_service: AuthService, repo: AdminRepository) -> None:
    """Render secure login screen; guides initial admin setup if none exists."""
    # Attempt safe bootstrap from env vars / Streamlit secrets (never hardcoded!)
    bootstrap_admin_from_env_or_secrets(repo)
    has_admin = auth_service.has_any_admin()

    st.markdown("<div style='height: 1.5rem;'></div>", unsafe_allow_html=True)
    _, center, _ = st.columns([1, 1.35, 1])

    with center:
        st.markdown(
            f"""
            <div style="
                background: linear-gradient(135deg, #020617 0%, #0F172A 55%, #5B21B6 100%);
                color: #FFFFFF;
                padding: 1.9rem 2rem;
                border-radius: 18px;
                margin-bottom: 1.15rem;
                box-shadow: 0 18px 36px -14px rgba(15, 23, 42, 0.5);
                text-align: center;
            ">
                <div style="font-size:2rem; margin-bottom:0.3rem;">🔐</div>
                <h2 style="margin:0 0 0.35rem 0; color:#FFFFFF; font-size:1.45rem;">Secure Platform Sign In</h2>
                <p style="margin:0; color:#DDD6FE; font-size:0.86rem;">
                    {html.escape(PROJECT_TITLE)}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        tab_signin, tab_signup = st.tabs(["🔐 Sign In", "📝 Sign Up"])

        with tab_signin:
            if not has_admin:
                st.warning(
                    "**Initial Admin Setup Required** — No active `ADMIN` account exists yet. "
                    "For security, this application never uses hardcoded default passwords."
                )
                with st.expander("How to configure the initial Admin account securely", expanded=True):
                    st.markdown(
                        """
                        **Option A — PowerShell Environment Variables (Recommended):**
                        ```powershell
                        $env:CBA_ADMIN_USERNAME = "admin"
                        $env:CBA_ADMIN_EMAIL = "admin@example.com"
                        $env:CBA_ADMIN_PASSWORD = "YourStrong!Password1"
                        streamlit run app.py
                        ```

                        **Option B — Interactive Hidden CLI Setup:**
                        ```powershell
                        python -m src.auth.setup_admin
                        ```

                        **Option C — Streamlit Secrets (`.streamlit/secrets.toml`, gitignored):**
                        Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and set your credentials.
                        """
                    )
            else:
                with st.form("login_form", clear_on_submit=True):
                    username = st.text_input("Username", placeholder="Enter your username")
                    password = st.text_input("Password", type="password", placeholder="Enter your password")
                    submitted = st.form_submit_button("Sign In", type="primary", width="stretch")

                if submitted:
                    user, err_msg = auth_service.authenticate(username, password)
                    if user is not None:
                        st.session_state["auth_user"] = user
                        st.session_state["app_mode"] = "Analytics Platform"
                        st.rerun()
                    else:
                        st.error(err_msg)

        with tab_signup:
            st.info(
                "Create a new account with read-only **VIEWER** access. "
                "Elevated roles (`ANALYST` / `ADMIN`) can only be assigned by an Administrator."
            )
            with st.form("signup_form", clear_on_submit=False):
                reg_full_name = st.text_input("Full Name *", placeholder="e.g. Priya Sharma", key="reg_full_name")
                reg_username = st.text_input("Username *", placeholder="3–32 chars (letters, numbers, _, ., -)", key="reg_username")
                reg_email = st.text_input("Email *", placeholder="you@example.com", key="reg_email")
                reg_password = st.text_input("Password *", type="password", placeholder="Min 8 chars, A-Z, a-z, 0-9, symbol", key="reg_password")
                reg_confirm = st.text_input("Confirm Password *", type="password", placeholder="Re-enter password", key="reg_confirm")
                reg_submitted = st.form_submit_button("Create Account", type="primary", width="stretch")

            if reg_submitted:
                try:
                    auth_service.register_user(
                        full_name=reg_full_name,
                        username=reg_username,
                        email=reg_email,
                        password=reg_password,
                        confirm_password=reg_confirm,
                    )
                    st.success(
                        f"Account **`{reg_username.strip().lower()}`** created with **`VIEWER`** access! "
                        "Switch to the **Sign In** tab to log in."
                    )
                except ValueError as exc:
                    st.error(str(exc))
                except Exception as exc:
                    logger.exception("Self-registration failed unexpectedly")
                    st.error(f"Could not create account: {exc}")

        st.caption("Protected with Argon2id password hashing · RBAC · Brute-force throttling · Audit logging")


def render_change_password_page(user: Dict[str, object], auth_service: AuthService) -> None:
    """Self-service password change screen available to every authenticated role."""
    _render_admin_banner(
        "Change Your Password",
        "Update your account password securely. Passwords are hashed with Argon2id and never logged.",
    )
    _, col, _ = st.columns([0.6, 1.8, 0.6])
    with col:
        if user.get("must_change_password"):
            st.warning("An administrator has requested that you update your password.")

        with st.form("self_change_password_form", clear_on_submit=True):
            cur_pw = st.text_input("Current Password *", type="password")
            new_pw = st.text_input("New Password *", type="password", help="Min 8 chars with uppercase, lowercase, number, and special character.")
            conf_pw = st.text_input("Confirm New Password *", type="password")
            submitted = st.form_submit_button("Update Password", type="primary", width="stretch")

        if submitted:
            try:
                auth_service.change_own_password(user, cur_pw, new_pw, conf_pw)
                user["must_change_password"] = False
                st.session_state["auth_user"] = user
                st.success("Your password has been updated securely.")
            except (ValueError, PermissionError) as exc:
                st.error(str(exc))

        if st.button("← Back to Dashboard", key="back_from_pw_btn"):
            st.session_state["show_change_password"] = False
            st.rerun()


def _backup_active_dataset(actor_username: str) -> str:
    """Create a timestamped backup of the active Parquet dataset & SQLite DB."""
    BACKUPS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    backup_paths = []
    if CLEANED_PARQUET_PATH.exists():
        dst = BACKUPS_DIR / f"cleaned_transactions_{ts}.parquet"
        shutil.copy2(CLEANED_PARQUET_PATH, dst)
        backup_paths.append(str(dst))
    if DB_PATH.exists():
        dst_db = BACKUPS_DIR / f"customer_behaviour_{ts}.db"
        shutil.copy2(DB_PATH, dst_db)
        backup_paths.append(str(dst_db))
    logger.info("Created dataset backup for %s: %s", actor_username, backup_paths)
    return "; ".join(backup_paths)


def render_admin_dashboard_page(
    user: Dict[str, object],
    df: Optional[pd.DataFrame],
    db: DatabaseManager,
    repo: AdminRepository,
    currency: str,
) -> None:
    if not has_permission(user, "admin:access"):
        render_access_denied(user, "admin:access", "Admin Dashboard")
        return

    _render_admin_banner(
        "Administrator Control Dashboard",
        "Real-time visibility into registered accounts, revenue health, ML model status, datasets, and audit activity.",
    )

    total_users = repo.count_users(active_only=False)
    active_users = repo.count_users(active_only=True)
    counts = db.get_table_counts()
    kpis = compute_kpis(df) if df is not None and not df.empty else {}

    r1 = st.columns(4)
    with r1[0]:
        render_kpi_card("Registered Users", f"{total_users:,}", f"{active_users:,} active accounts", "navy")
    with r1[1]:
        render_kpi_card("Total Customers", f"{counts.get('customers', 0):,}", "Verified SQLite records", "purple")
    with r1[2]:
        render_kpi_card("Total Transactions", f"{counts.get('transactions', 0):,}", f"{counts.get('dataset_imports', 0)} dataset import(s)", "navy")
    with r1[3]:
        rev = float(kpis.get("total_revenue", 0.0))
        render_kpi_card("Total Revenue", f"{currency}{rev:,.0f}", f"AOV: {currency}{float(kpis.get('avg_order_value', 0)):,.2f}", "purple")

    # Model & Dataset Status Grid
    st.markdown("#### Model & Dataset Health")
    m_cols = st.columns(4)
    model_specs = [
        ("K-Means Segmentation", KMEANS_MODEL_PATH),
        ("CLV Prediction", CLV_MODEL_PATH),
        ("Churn Prediction", CHURN_MODEL_PATH),
        ("Sales Forecasting", None),
    ]
    runs_df = db.get_model_runs(limit=100)
    for col, (m_name, m_path) in zip(m_cols, model_specs):
        with col:
            if m_path is not None and m_path.exists():
                sz = f"{m_path.stat().st_size / 1024:.1f} KB"
                render_kpi_card(m_name, "Trained", f"Artifact: {sz}", "navy")
            elif m_path is None:
                fc_runs = runs_df.loc[runs_df["model_name"].str.contains("Forecast", na=False)] if not runs_df.empty else pd.DataFrame()
                status_txt = f"{len(fc_runs)} runs" if not fc_runs.empty else "On-Demand"
                render_kpi_card(m_name, status_txt, "Chronological Ridge", "purple")
            else:
                render_kpi_card(m_name, "Not Trained", "Open Model Admin", "purple")

    # Charts Row
    c_left, c_right = st.columns(2, gap="medium")
    with c_left:
        users_df = repo.list_users_safe()
        if not users_df.empty:
            role_counts = users_df.groupby("role_name", as_index=False).size().rename(columns={"size": "count"})
            fig_roles = px.pie(
                role_counts,
                names="role_name",
                values="count",
                hole=0.55,
                color_discrete_sequence=["#1E3A8A", "#7C3AED", "#0D9488"],
                title="Users by Role",
            )
            fig_roles.update_layout(height=310, margin=dict(l=20, r=20, t=42, b=20))
            st.plotly_chart(fig_roles, width="stretch")

    with c_right:
        login_df = repo.get_login_history(limit=200)
        if not login_df.empty:
            login_df["outcome"] = login_df["success"].map({1: "Success", 0: "Failed"})
            lc = login_df.groupby("outcome", as_index=False).size().rename(columns={"size": "events"})
            fig_log = go.Figure(
                go.Bar(
                    x=lc["outcome"],
                    y=lc["events"],
                    marker_color=["#E11D48" if o == "Failed" else "#059669" for o in lc["outcome"]],
                    text=lc["events"],
                    textposition="outside",
                )
            )
            fig_log.update_layout(title="Recent Authentication Attempts", height=310, margin=dict(l=20, r=20, t=42, b=20))
            st.plotly_chart(fig_log, width="stretch")
        else:
            st.info("No login history recorded yet.")

    st.markdown("#### Recent Administrative Activity")
    audit_df = repo.get_audit_logs(limit=15)
    if not audit_df.empty:
        st.dataframe(
            audit_df[["created_at", "actor_username", "actor_role", "action", "resource", "status"]],
            width="stretch",
            hide_index=True,
        )
    else:
        st.info("No audit log entries yet.")


def render_user_management_page(
    user: Dict[str, object],
    auth_service: AuthService,
    repo: AdminRepository,
) -> None:
    if not has_permission(user, "users:manage"):
        render_access_denied(user, "users:manage", "User Management")
        return

    _render_admin_banner(
        "User & Role Management",
        "Create accounts, assign RBAC roles, toggle activation, and reset passwords with Argon2id hashing.",
    )

    tab_list, tab_create, tab_edit = st.tabs(["User Directory", "Create New User", "Edit / Manage Account"])

    with tab_list:
        f1, f2, f3 = st.columns([2, 1, 1])
        search = f1.text_input("Search username, email, or name", placeholder="e.g. alice")
        role_f = f2.selectbox("Role", ["ALL"] + ALL_ROLES)
        status_f_label = f3.selectbox("Status", ["ALL", "Active", "Inactive"])
        status_f = None if status_f_label == "ALL" else (status_f_label == "Active")

        users_df = repo.list_users_safe(search=search, role_filter=role_f, active_filter=status_f)
        if not users_df.empty:
            disp = users_df.copy()
            disp["status"] = disp["is_active"].map({1: "Active", 0: "Inactive"})
            st.dataframe(
                disp[["user_id", "username", "full_name", "email", "role_name", "status", "last_login_at", "created_at"]],
                width="stretch",
                hide_index=True,
            )
            st.caption(f"Showing {len(disp)} user account(s). Password hashes are never exposed.")
        else:
            st.info("No users match the selected filters.")

    with tab_create:
        with st.form("admin_create_user", clear_on_submit=True):
            c1, c2 = st.columns(2)
            new_username = c1.text_input("Username *")
            new_email = c2.text_input("Email *")
            new_full_name = c1.text_input("Full Name *")
            new_role = c2.selectbox("Assigned Role *", ALL_ROLES, index=1)
            new_pw = c1.text_input("Temporary Password *", type="password")
            new_pw2 = c2.text_input("Confirm Password *", type="password")
            new_active = st.checkbox("Account active immediately", value=True)
            create_submit = st.form_submit_button("Create User Account", type="primary")

        if create_submit:
            if new_pw != new_pw2:
                st.error("Passwords do not match.")
            else:
                try:
                    uid = auth_service.create_user(
                        actor=user,
                        username=new_username,
                        email=new_email,
                        full_name=new_full_name,
                        password=new_pw,
                        role_name=new_role,
                        is_active=new_active,
                    )
                    st.success(f"User '{new_username.strip().lower()}' created (ID #{uid}, role={new_role}).")
                except (PermissionError, ValueError) as exc:
                    st.error(str(exc))

    with tab_edit:
        all_users = repo.list_users_safe()
        if all_users.empty:
            st.info("No users available.")
            return

        options = {
            f"{r.username} ({r.role_name} · {'Active' if r.is_active else 'Inactive'})": int(r.user_id)
            for r in all_users.itertuples(index=False)
        }
        chosen_label = st.selectbox("Select User to Modify", list(options.keys()))
        target_id = options[chosen_label]
        target = repo.get_user_by_id(target_id)
        if not target:
            return

        with st.form("admin_edit_user"):
            ec1, ec2 = st.columns(2)
            ed_name = ec1.text_input("Full Name", value=str(target["full_name"]))
            ed_email = ec2.text_input("Email", value=str(target["email"]))
            cur_role_idx = ALL_ROLES.index(str(target["role_name"])) if str(target["role_name"]) in ALL_ROLES else 0
            ed_role = ec1.selectbox("Role", ALL_ROLES, index=cur_role_idx)
            ed_active = ec2.checkbox("Active", value=bool(target["is_active"]))
            reset_pw = st.text_input("Reset Password (leave blank to keep unchanged)", type="password")
            save_btn = st.form_submit_button("Save Account Changes", type="primary")

        if save_btn:
            try:
                auth_service.update_user(
                    actor=user,
                    target_user_id=target_id,
                    full_name=ed_name,
                    email=ed_email,
                    role_name=ed_role,
                    is_active=ed_active,
                    new_password=reset_pw if reset_pw else None,
                )
                st.success(f"Updated account '{target['username']}'.")
                st.rerun()
            except (PermissionError, ValueError) as exc:
                st.error(str(exc))


def render_dataset_admin_page(
    user: Dict[str, object],
    db: DatabaseManager,
    repo: AdminRepository,
    currency: str,
) -> None:
    if not has_permission(user, "dataset:admin"):
        render_access_denied(user, "dataset:admin", "Dataset Administration")
        return

    _render_admin_banner(
        "Dataset Administration & Backups",
        "Upload CSV/Excel files with column validation, automatic pre-replacement backups, and full upload history.",
    )

    uploaded = st.file_uploader("Upload CSV or Excel dataset", type=["csv", "xlsx", "xls"])
    settings = repo.get_settings()
    auto_backup = settings.get("backup_before_dataset_replace", "true").lower() == "true"

    if uploaded is not None:
        try:
            raw_df = load_dataset_from_bytes(uploaded.getvalue(), uploaded.name)
            missing_cells = int(raw_df.isna().sum().sum())
            mc1, mc2, mc3 = st.columns(3)
            mc1.metric("Rows", f"{len(raw_df):,}")
            mc2.metric("Columns", f"{raw_df.shape[1]}")
            mc3.metric("Missing Cells", f"{missing_cells:,}")

            with st.expander("Preview Raw Dataset & Missing Values", expanded=True):
                st.dataframe(raw_df.head(15), width="stretch")
                mv_df = pd.DataFrame({
                    "column": raw_df.columns,
                    "dtype": [str(d) for d in raw_df.dtypes],
                    "missing_count": [int(raw_df[c].isna().sum()) for c in raw_df.columns],
                })
                st.dataframe(mv_df, width="stretch", hide_index=True)

            mapping = auto_map_columns(list(raw_df.columns))
            none_opt = "— Not mapped —"
            choices = [none_opt] + list(raw_df.columns)
            user_map: Dict[str, Optional[str]] = {}
            map_cols = st.columns(4)
            for idx, col_name in enumerate(CANONICAL_COLUMNS):
                lbl = f"{col_name} *" if col_name in REQUIRED_COLUMNS else col_name
                src = mapping.get(col_name)
                def_idx = choices.index(src) if src in choices else 0
                picked = map_cols[idx % 4].selectbox(lbl, choices, index=def_idx, key=f"adm_map_{col_name}")
                user_map[col_name] = None if picked == none_opt else picked

            errs = validate_mapped_dataframe(raw_df, user_map)
            replace_active = st.checkbox("Replace active dataset (creates automatic backup first)", value=True)
            if errs:
                for e in errs:
                    st.error(e)
            elif st.button("Validate, Backup & Import Dataset", type="primary"):
                require_permission(user, "dataset:admin", action="dataset_replace")
                backup_info = ""
                if replace_active and auto_backup:
                    backup_info = _backup_active_dataset(str(user["username"]))

                cleaned, report = clean_transactions(
                    raw_df, column_mapping=user_map, dataset_name=uploaded.name
                )
                save_cleaned_dataset(cleaned)
                res = db.save_transactions(
                    cleaned,
                    dataset_name=uploaded.name,
                    source_attribution=f"Admin upload by {user['username']}",
                    replace_existing=replace_active,
                )
                st.session_state["active_df"] = cleaned
                for k in ["rfm_df", "seg_result", "clv_result", "churn_result", "mba_result", "cf_model"]:
                    st.session_state.pop(k, None)

                repo.log_dataset_event(
                    dataset_name=uploaded.name,
                    file_format=Path(uploaded.name).suffix.lower(),
                    row_count=len(cleaned),
                    column_count=cleaned.shape[1],
                    missing_cells=missing_cells,
                    uploaded_by=str(user["username"]),
                    action="REPLACE" if replace_active else "APPEND",
                    backup_path=backup_info,
                    notes=f"Raw={report.raw_rows}, Cleaned={report.cleaned_rows}",
                )
                repo.log_audit_event(
                    str(user["username"]), str(user["role_name"]), "DATASET_UPLOADED",
                    resource=uploaded.name, status="SUCCESS",
                    details={"cleaned_rows": report.cleaned_rows, "backup_created": bool(backup_info)},
                )
                st.success(res["message"])
                if backup_info:
                    st.info(f"Backup saved before replacement: `{backup_info}`")
        except Exception as exc:
            logger.exception("Admin dataset upload failed")
            st.error(f"Dataset upload error: {exc}")

    st.divider()
    st.markdown("#### Dataset Upload History")
    dh = repo.get_dataset_history(limit=50)
    if not dh.empty:
        st.dataframe(dh, width="stretch", hide_index=True)
    else:
        st.info("No admin upload events logged yet. Existing UCI dataset remains active in SQLite.")

    st.markdown("#### Existing Backups on Disk (`data/backups/`)")
    if BACKUPS_DIR.exists():
        b_files = sorted(BACKUPS_DIR.iterdir(), reverse=True)
        if b_files:
            st.dataframe(
                pd.DataFrame([{"backup": f.name, "size_mb": round(f.stat().st_size / (1024 * 1024), 2)} for f in b_files if f.is_file()]),
                width="stretch",
                hide_index=True,
            )
        else:
            st.caption("No backups created yet.")


def render_model_admin_page(
    user: Dict[str, object],
    df: Optional[pd.DataFrame],
    db: DatabaseManager,
    repo: AdminRepository,
) -> None:
    if not has_permission(user, "ml:retrain"):
        render_access_denied(user, "ml:retrain", "Model Administration")
        return

    _render_admin_banner(
        "Model Administration & Controlled Retraining",
        "Inspect live evaluation metrics, manage artifacts, and trigger audited model retraining.",
    )

    if df is None or df.empty:
        st.warning("No active transaction dataset found for retraining.")
        return

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        if st.button("Retrain K-Means", width="stretch", type="primary"):
            require_permission(user, "ml:retrain", "retrain_kmeans")
            with st.spinner("Retraining K-Means..."):
                rfm = compute_rfm(df)
                seg = run_kmeans_segmentation(rfm, save_model=True)
                st.session_state["seg_result"] = seg
                metrics = {"selected_k": seg.selected_k, "silhouette": seg.silhouette, "inertia": seg.inertia}
                db.log_model_run("Customer Segmentation", "clustering", "K-Means", metrics, {"k_max": 8}, len(rfm), str(KMEANS_MODEL_PATH), f"Admin retrain by {user['username']}")
                repo.log_model_event("Customer Segmentation", "K-Means", metrics, str(user["username"]), artifact_path=str(KMEANS_MODEL_PATH))
                repo.log_audit_event(str(user["username"]), str(user["role_name"]), "MODEL_RETRAINED", resource="K-Means", status="SUCCESS", details=metrics)
            st.success(f"K-Means retrained (k={seg.selected_k}, silhouette={seg.silhouette:.4f}).")

    with c2:
        if st.button("Retrain CLV Model", width="stretch", type="primary"):
            require_permission(user, "ml:retrain", "retrain_clv")
            with st.spinner("Retraining CLV models..."):
                clv = train_and_predict_clv(df, horizon_days=90, save_model=True)
                st.session_state["clv_result"] = clv
                db.log_model_run("CLV Prediction", "regression", clv.best_model_name, clv.metrics, {"horizon_days": 90}, len(clv.predictions_df), clv.model_artifact_path, f"Admin retrain by {user['username']}")
                repo.log_model_event("CLV Prediction", clv.best_model_name, clv.metrics, str(user["username"]), artifact_path=clv.model_artifact_path)
                repo.log_audit_event(str(user["username"]), str(user["role_name"]), "MODEL_RETRAINED", resource="CLV Prediction", status="SUCCESS", details=clv.metrics)
            st.success(f"CLV retrained ({clv.best_model_name}, MAE={clv.metrics['mae']:.2f}).")

    with c3:
        if st.button("Retrain Churn Model", width="stretch", type="primary"):
            require_permission(user, "ml:retrain", "retrain_churn")
            with st.spinner("Retraining Churn models..."):
                ch = train_and_predict_churn(df, inactivity_days=90, save_model=True)
                st.session_state["churn_result"] = ch
                db.log_model_run("Churn Prediction", "classification", ch.best_model_name, ch.metrics, {"inactivity_days": 90}, len(ch.predictions_df), ch.model_artifact_path, f"Admin retrain by {user['username']}")
                repo.log_model_event("Churn Prediction", ch.best_model_name, ch.metrics, str(user["username"]), artifact_path=ch.model_artifact_path)
                repo.log_audit_event(str(user["username"]), str(user["role_name"]), "MODEL_RETRAINED", resource="Churn Prediction", status="SUCCESS", details=ch.metrics)
            st.success(f"Churn retrained ({ch.best_model_name}, ROC-AUC={ch.metrics['roc_auc']:.4f}).")

    with c4:
        if st.button("Run Forecast Backtest", width="stretch", type="primary"):
            require_permission(user, "ml:retrain", "retrain_forecast")
            with st.spinner("Evaluating Daily/Weekly/Monthly forecasts..."):
                for f_code in ("D", "W", "M"):
                    fc = run_sales_forecast(df, frequency=f_code, horizon={"D": 28, "W": 8, "M": 3}[f_code])
                    db.log_model_run(f"Sales Forecast ({f_code})", "time_series", fc.model_name, fc.metrics, {"frequency": f_code}, len(fc.history_df), "", f"Admin retrain by {user['username']}")
                    repo.log_model_event(f"Sales Forecast ({f_code})", fc.model_name, fc.metrics, str(user["username"]))
                repo.log_audit_event(str(user["username"]), str(user["role_name"]), "MODEL_RETRAINED", resource="Sales Forecasting (D/W/M)", status="SUCCESS")
            st.success("Forecast backtests completed and logged.")

    st.divider()
    st.markdown("#### Latest Metrics (from SQLite `model_runs`)")
    runs_df = db.get_model_runs(limit=50)
    if not runs_df.empty:
        disp = runs_df.copy()
        disp["metrics"] = disp["metrics_json"].apply(lambda s: ", ".join(f"{k}={v}" for k, v in json.loads(s).items()) if s else "")
        st.dataframe(disp[["run_id", "model_name", "algorithm", "metrics", "trained_at", "notes"]], width="stretch", hide_index=True)

    st.markdown("#### Admin Retraining History (`model_history`)")
    mh = repo.get_model_history(limit=50)
    if not mh.empty:
        st.dataframe(mh, width="stretch", hide_index=True)
    else:
        st.caption("No manual admin retraining events recorded yet.")


def render_system_settings_page(
    user: Dict[str, object],
    auth_service: AuthService,
    repo: AdminRepository,
) -> None:
    if not has_permission(user, "settings:manage"):
        render_access_denied(user, "settings:manage", "System Settings")
        return

    _render_admin_banner(
        "System Configuration & Security Policies",
        "Manage session lifetime, brute-force lockout protection, backup policy, and display defaults.",
    )

    cur = repo.get_settings()
    with st.form("system_settings_form"):
        c1, c2 = st.columns(2)
        timeout = c1.number_input("Session Timeout (minutes)", min_value=5, max_value=480, value=int(cur.get("session_timeout_minutes", "60")))
        max_fails = c2.number_input("Max Failed Login Attempts", min_value=3, max_value=20, value=int(cur.get("max_failed_login_attempts", "5")))
        lock_win = c1.number_input("Lockout Window (minutes)", min_value=5, max_value=120, value=int(cur.get("lockout_window_minutes", "15")))
        currency_opts = ["£", "$", "€", "₹"]
        cur_curr = cur.get("default_currency", "£")
        def_curr = c2.selectbox("Default Currency Symbol", currency_opts, index=currency_opts.index(cur_curr) if cur_curr in currency_opts else 0)
        backup_flag = st.checkbox("Always backup active dataset before replacement", value=cur.get("backup_before_dataset_replace", "true").lower() == "true")
        save = st.form_submit_button("Save Settings", type="primary")

    if save:
        try:
            auth_service.update_setting(user, "session_timeout_minutes", str(int(timeout)))
            auth_service.update_setting(user, "max_failed_login_attempts", str(int(max_fails)))
            auth_service.update_setting(user, "lockout_window_minutes", str(int(lock_win)))
            auth_service.update_setting(user, "default_currency", str(def_curr))
            auth_service.update_setting(user, "backup_before_dataset_replace", "true" if backup_flag else "false")
            st.success("System settings saved and logged to Audit Logs.")
        except PermissionError as exc:
            st.error(str(exc))


def render_audit_logs_page(user: Dict[str, object], repo: AdminRepository) -> None:
    if not has_permission(user, "audit:read"):
        render_access_denied(user, "audit:read", "Audit & Login Logs")
        return

    _render_admin_banner(
        "Security Audit & Login History",
        "Tamper-evident record of logins, user/role edits, uploads, retraining, exports, and admin actions. Secrets are strictly redacted.",
    )

    tab_audit, tab_login = st.tabs(["Audit Trail", "Login History"])

    with tab_audit:
        f1, f2, f3 = st.columns(3)
        actor_f = f1.text_input("Filter by actor username")
        action_f = f2.selectbox(
            "Filter by action",
            ["ALL", "LOGIN_SUCCESS", "LOGIN_FAILURE", "LOGIN_BLOCKED", "LOGOUT", "USER_SELF_REGISTERED", "REGISTRATION_REJECTED", "USER_CREATED", "USER_UPDATED", "ROLE_CHANGED", "USER_ACTIVATED", "USER_DEACTIVATED", "PASSWORD_RESET", "SELF_PASSWORD_CHANGED", "PASSWORD_CHANGE_FAILED", "LAST_ADMIN_PROTECTION", "DATASET_UPLOADED", "MODEL_RETRAINED", "REPORT_EXPORTED", "SETTING_UPDATED", "AI_ASSISTANT_QUERY", "AI_GENERATOR_RUN", "AI_CUSTOMER_EXPLAIN", "INITIAL_ADMIN_CREATED"],
        )
        status_f = f3.selectbox("Filter by status", ["ALL", "SUCCESS", "FAILURE", "DENIED"])
        logs_df = repo.get_audit_logs(limit=300, action_filter=action_f, actor_filter=actor_f, status_filter=status_f)
        if not logs_df.empty:
            st.dataframe(logs_df, width="stretch", hide_index=True)
            st.download_button(
                "Download Audit Logs (CSV)",
                data=dataframe_to_csv_bytes(logs_df),
                file_name="audit_logs.csv",
                mime="text/csv",
            )
        else:
            st.info("No audit records match the active filters.")

    with tab_login:
        lh = repo.get_login_history(limit=250)
        if not lh.empty:
            lh_disp = lh.copy()
            lh_disp["outcome"] = lh_disp["success"].map({1: "Success", 0: "Failed"})
            st.dataframe(lh_disp[["login_id", "username", "role_name", "outcome", "failure_reason", "created_at"]], width="stretch", hide_index=True)
            st.download_button(
                "Download Login History (CSV)",
                data=dataframe_to_csv_bytes(lh_disp),
                file_name="login_history.csv",
                mime="text/csv",
            )
        else:
            st.info("No login history recorded yet.")
