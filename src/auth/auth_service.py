"""Authentication, RBAC enforcement, admin bootstrap & audited admin service."""

from datetime import datetime, timedelta, timezone
import os
import re
import sqlite3
from pathlib import Path
from typing import Dict, List, MutableMapping, Optional, Tuple

from src.auth.security import (
    generate_session_id,
    hash_password,
    needs_rehash,
    validate_password_strength,
    verify_password,
)
from src.database.admin_db import AdminRepository
from src.logger import get_logger

logger = get_logger("cba.auth")

ALL_ROLES = ["ADMIN", "ANALYST", "VIEWER"]

ROLE_PERMISSIONS: Dict[str, set[str]] = {
    "ADMIN": {
        "analytics:read",
        "ml:run",
        "ml:retrain",
        "reports:export",
        "bi:query",
        "dataset:upload",
        "dataset:admin",
        "users:manage",
        "settings:manage",
        "audit:read",
        "admin:access",
    },
    "ANALYST": {
        "analytics:read",
        "ml:run",
        "reports:export",
        "bi:query",
        "dataset:upload",
    },
    "VIEWER": {
        "analytics:read",
        "reports:export",
    },
}

# Explicit page access mapping across all 17 existing analytics pages.
PAGE_REQUIRED_PERMISSION: Dict[str, str] = {
    "🏠 Executive Overview": "analytics:read",
    "📈 Customer Analytics": "analytics:read",
    "🔁 Cohort & Retention": "analytics:read",
    "🧮 RFM Analysis": "analytics:read",
    "🎯 Customer Segmentation": "analytics:read",
    "💎 CLV Prediction": "ml:run",
    "⚠️ Churn Prediction": "ml:run",
    "🔮 Sales Forecasting": "ml:run",
    "🚨 Anomaly Detection": "ml:run",
    "🛒 Market Basket Analysis": "ml:run",
    "✨ AI Recommendations": "ml:run",
    "🧠 Customer Intelligence AI": "bi:query",
    "🤖 AI BI Assistant": "bi:query",
    "👤 Customer Drill-Down": "ml:run",
    "📡 Model Monitoring": "ml:run",
    "🗂️ Dataset Management": "dataset:upload",
    "📄 Reports & Exports": "reports:export",
    "ℹ️ About Project": "analytics:read",
}

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_USERNAME_RE = re.compile(r"^[a-zA-Z0-9_.-]{3,32}$")

# All user-specific session keys wiped on logout / expiry / deactivation.
USER_SESSION_KEYS: Tuple[str, ...] = (
    "auth_user",
    "app_mode",
    "workspace_mode_switch",
    "admin_nav_radio",
    "analytics_nav_radio",
    "show_change_password",
    "llm_chat_history",
    "llm_last_generator",
    "llm_cust_explain",
    "bi_chat_history",
    "active_df",
    "last_cleaning_report",
    "rfm_df",
    "seg_result",
    "clv_result",
    "churn_result",
    "mba_result",
    "anomaly_result",
    "cf_model",
    "latest_pdf_bytes",
)


def clear_user_session(session_state: MutableMapping[str, object]) -> None:
    """Remove all user-specific session data (auth, AI chat history, cached data & ML results)."""
    for key in USER_SESSION_KEYS:
        session_state.pop(key, None)


def has_permission(user: Optional[Dict[str, object]], permission: str) -> bool:
    """Return True if the authenticated active user holds the requested permission."""
    if not user or not user.get("is_active", False):
        return False
    role = str(user.get("role_name", "")).upper()
    return permission in ROLE_PERMISSIONS.get(role, set())


def require_permission(user: Optional[Dict[str, object]], permission: str, action: str = "") -> None:
    """Enforce RBAC server-side; raises PermissionError on unauthorized actions."""
    if not has_permission(user, permission):
        actor = user.get("username", "anonymous") if user else "anonymous"
        role = user.get("role_name", "NONE") if user else "NONE"
        desc = f" ({action})" if action else ""
        logger.warning("RBAC DENIED: user=%s role=%s perm=%s%s", actor, role, permission, desc)
        raise PermissionError(
            f"Access denied: role '{role}' does not have permission '{permission}'{desc}."
        )


def get_allowed_pages(user: Optional[Dict[str, object]], all_pages: List[str]) -> List[str]:
    """Return only pages the current user role is permitted to access."""
    return [
        p for p in all_pages if has_permission(user, PAGE_REQUIRED_PERMISSION.get(p, "analytics:read"))
    ]


class AuthService:
    """Secure authentication, RBAC-enforced user management, settings, and audit logging."""

    def __init__(self, repo: AdminRepository) -> None:
        self.repo = repo

    def has_any_admin(self) -> bool:
        return self.repo.count_users(active_only=True, role_name="ADMIN") > 0

    def authenticate(self, username: str, password: str) -> Tuple[Optional[Dict[str, object]], str]:
        """Verify credentials with brute-force throttling, Argon2id check & audit logging."""
        clean_user = (username or "").strip().lower()
        if not clean_user or not password:
            return None, "Please enter both username and password."

        settings = self.repo.get_settings()
        max_attempts = int(settings.get("max_failed_login_attempts", "5"))
        lockout_mins = int(settings.get("lockout_window_minutes", "15"))

        recent_fails = self.repo.count_recent_failed_logins(clean_user, window_minutes=lockout_mins)
        if recent_fails >= max_attempts:
            self.repo.log_login_event(clean_user, False, failure_reason="account_locked_throttled")
            self.repo.log_audit_event(
                clean_user,
                "UNKNOWN",
                "LOGIN_BLOCKED",
                resource="auth",
                status="DENIED",
                details={"reason": "Too many failed attempts", "window_minutes": lockout_mins},
            )
            return None, f"Too many failed attempts. Please wait {lockout_mins} minutes and try again."

        user_row = self.repo.get_user_by_username(clean_user)
        if user_row is None:
            self.repo.log_login_event(clean_user, False, failure_reason="user_not_found")
            self.repo.log_audit_event(
                clean_user, "UNKNOWN", "LOGIN_FAILURE", resource="auth", status="FAILURE",
                details={"reason": "Invalid credentials"},
            )
            return None, "Invalid username or password."

        if not bool(user_row.get("is_active", 0)):
            self.repo.log_login_event(clean_user, False, role_name=str(user_row["role_name"]), failure_reason="inactive_account")
            self.repo.log_audit_event(
                clean_user, str(user_row["role_name"]), "LOGIN_FAILURE", resource="auth",
                status="DENIED", details={"reason": "Account deactivated"},
            )
            return None, "This account has been deactivated. Contact an administrator."

        if not verify_password(password, str(user_row["password_hash"])):
            self.repo.log_login_event(clean_user, False, role_name=str(user_row["role_name"]), failure_reason="bad_password")
            self.repo.log_audit_event(
                clean_user, str(user_row["role_name"]), "LOGIN_FAILURE", resource="auth",
                status="FAILURE", details={"reason": "Invalid credentials"},
            )
            return None, "Invalid username or password."

        # Upgrade Argon2id hash transparently if parameters strengthened.
        if needs_rehash(str(user_row["password_hash"])):
            self.repo.update_user_record(int(user_row["user_id"]), password_hash=hash_password(password))

        session_id = generate_session_id()
        self.repo.record_last_login(int(user_row["user_id"]))
        self.repo.log_login_event(clean_user, True, role_name=str(user_row["role_name"]), session_id=session_id)
        self.repo.log_audit_event(
            clean_user, str(user_row["role_name"]), "LOGIN_SUCCESS", resource="auth",
            status="SUCCESS", details={"session_prefix": session_id[:8]},
        )

        # Build safe session user dictionary WITHOUT password_hash.
        session_user: Dict[str, object] = {
            "user_id": int(user_row["user_id"]),
            "username": str(user_row["username"]),
            "email": str(user_row["email"]),
            "full_name": str(user_row["full_name"]),
            "role_name": str(user_row["role_name"]),
            "is_active": bool(user_row["is_active"]),
            "must_change_password": bool(user_row["must_change_password"]),
            "session_id": session_id,
            "authenticated_at": datetime.now(timezone.utc).isoformat(),
            "last_activity_at": datetime.now(timezone.utc).isoformat(),
        }
        return session_user, ""

    def logout(self, user: Optional[Dict[str, object]]) -> None:
        if user:
            self.repo.log_audit_event(
                str(user.get("username", "unknown")),
                str(user.get("role_name", "UNKNOWN")),
                "LOGOUT",
                resource="auth",
                status="SUCCESS",
            )

    def is_session_expired(self, user: Optional[Dict[str, object]]) -> bool:
        if not user:
            return True
        timeout_mins = int(self.repo.get_settings().get("session_timeout_minutes", "60"))
        last_str = user.get("last_activity_at") or user.get("authenticated_at")
        if not last_str:
            return False
        try:
            last_dt = datetime.fromisoformat(str(last_str))
            return datetime.now(timezone.utc) - last_dt > timedelta(minutes=timeout_mins)
        except ValueError:
            return False

    def create_user(
        self,
        actor: Dict[str, object],
        username: str,
        email: str,
        full_name: str,
        password: str,
        role_name: str,
        is_active: bool = True,
    ) -> int:
        require_permission(actor, "users:manage", action="create_user")
        clean_username = username.strip().lower()
        clean_email = email.strip().lower()
        clean_role = role_name.strip().upper()

        if not _USERNAME_RE.match(clean_username):
            raise ValueError("Username must be 3–32 chars (letters, numbers, _, ., -).")
        if not _EMAIL_RE.match(clean_email):
            raise ValueError("Please provide a valid email address.")
        if clean_role not in ALL_ROLES:
            raise ValueError(f"Invalid role '{clean_role}'. Choose from {ALL_ROLES}.")
        pw_errors = validate_password_strength(password)
        if pw_errors:
            raise ValueError("Weak password: " + " ".join(pw_errors))

        if self.repo.get_user_by_username(clean_username) is not None:
            raise ValueError(f"Username '{clean_username}' already exists.")
        if self.repo.get_user_by_email(clean_email) is not None:
            raise ValueError(f"Email '{clean_email}' is already registered.")

        try:
            user_id = self.repo.create_user_record(
                username=clean_username,
                email=clean_email,
                full_name=full_name.strip() or clean_username,
                password_hash=hash_password(password),
                role_name=clean_role,
                is_active=is_active,
            )
        except sqlite3.IntegrityError as exc:
            raise ValueError("Username or email address is already registered.") from exc
        self.repo.log_audit_event(
            str(actor["username"]),
            str(actor["role_name"]),
            "USER_CREATED",
            resource=f"user:{clean_username}",
            status="SUCCESS",
            details={"email": clean_email, "role": clean_role, "is_active": is_active},
        )
        return user_id

    def register_user(
        self,
        full_name: str,
        username: str,
        email: str,
        password: str,
        confirm_password: str,
    ) -> int:
        """Public self-service user registration.

        Security guarantees:
        - Accepts NO role argument; ALWAYS assigns least-privilege role 'VIEWER'.
        - Validates full name, username, email, confirmation, and password complexity.
        - Rejects duplicate usernames and emails (case-insensitive).
        - Hashes password with Argon2id and never records plaintext passwords in audit logs.
        """
        clean_full_name = (full_name or "").strip()
        clean_username = (username or "").strip().lower()
        clean_email = (email or "").strip().lower()

        if len(clean_full_name) < 2 or len(clean_full_name) > 80:
            raise ValueError("Full name must be between 2 and 80 characters.")
        if not _USERNAME_RE.match(clean_username):
            raise ValueError("Username must be 3–32 characters (letters, numbers, _, ., -).")
        if not _EMAIL_RE.match(clean_email):
            raise ValueError("Please enter a valid email address.")
        if not password or not confirm_password:
            raise ValueError("Password and confirm password are required.")
        if password != confirm_password:
            raise ValueError("Password and confirm password do not match.")
        pw_errors = validate_password_strength(password)
        if pw_errors:
            raise ValueError("Weak password: " + " ".join(pw_errors))

        if self.repo.get_user_by_username(clean_username) is not None:
            self.repo.log_audit_event(
                clean_username, "ANONYMOUS", "REGISTRATION_REJECTED",
                resource=f"user:{clean_username}", status="FAILURE",
                details={"reason": "duplicate_username"},
            )
            raise ValueError(f"Username '{clean_username}' is already taken.")
        if self.repo.get_user_by_email(clean_email) is not None:
            self.repo.log_audit_event(
                clean_username, "ANONYMOUS", "REGISTRATION_REJECTED",
                resource=f"email:{clean_email}", status="FAILURE",
                details={"reason": "duplicate_email"},
            )
            raise ValueError(f"Email '{clean_email}' is already registered.")

        # Hardcoded least-privilege role prevents any role escalation during self-registration.
        assigned_role = "VIEWER"
        try:
            user_id = self.repo.create_user_record(
                username=clean_username,
                email=clean_email,
                full_name=clean_full_name,
                password_hash=hash_password(password),
                role_name=assigned_role,
                is_active=True,
                must_change_password=False,
            )
        except sqlite3.IntegrityError as exc:
            raise ValueError("Username or email address is already registered.") from exc

        self.repo.log_audit_event(
            actor_username=clean_username,
            actor_role=assigned_role,
            action="USER_SELF_REGISTERED",
            resource=f"user:{clean_username}",
            status="SUCCESS",
            details={"email": clean_email, "assigned_role": assigned_role},
        )
        logger.info("New user self-registered: username=%s role=%s", clean_username, assigned_role)
        return user_id

    def change_own_password(
        self,
        actor: Dict[str, object],
        current_password: str,
        new_password: str,
        confirm_password: str,
    ) -> None:
        """Allow any active authenticated user to securely change their own password."""
        if not actor or not actor.get("user_id") or not actor.get("is_active", False):
            raise PermissionError("You must be signed in as an active user to change your password.")

        user_row = self.repo.get_user_by_id(int(actor["user_id"]))
        if user_row is None or not bool(user_row.get("is_active", 0)):
            raise PermissionError("Account not found or deactivated.")

        if not current_password:
            raise ValueError("Please enter your current password.")
        if not verify_password(current_password, str(user_row["password_hash"])):
            self.repo.log_audit_event(
                str(user_row["username"]),
                str(user_row["role_name"]),
                "PASSWORD_CHANGE_FAILED",
                resource=f"user:{user_row['username']}",
                status="FAILURE",
                details={"reason": "incorrect_current_password"},
            )
            raise ValueError("Current password is incorrect.")
        if new_password != confirm_password:
            raise ValueError("New password and confirmation do not match.")
        if new_password == current_password:
            raise ValueError("New password must be different from your current password.")
        pw_errors = validate_password_strength(new_password)
        if pw_errors:
            raise ValueError("Weak password: " + " ".join(pw_errors))

        self.repo.update_user_record(
            user_id=int(user_row["user_id"]),
            password_hash=hash_password(new_password),
            must_change_password=False,
        )
        self.repo.log_audit_event(
            str(user_row["username"]),
            str(user_row["role_name"]),
            "SELF_PASSWORD_CHANGED",
            resource=f"user:{user_row['username']}",
            status="SUCCESS",
        )
        logger.info("User changed own password: username=%s", user_row["username"])

    def update_user(
        self,
        actor: Dict[str, object],
        target_user_id: int,
        full_name: Optional[str] = None,
        email: Optional[str] = None,
        role_name: Optional[str] = None,
        is_active: Optional[bool] = None,
        new_password: Optional[str] = None,
    ) -> None:
        """Update user with RBAC, role-escalation & last-active-admin protection."""
        require_permission(actor, "users:manage", action="update_user")
        target = self.repo.get_user_by_id(target_user_id)
        if target is None:
            raise ValueError(f"User ID {target_user_id} not found.")

        new_role = role_name.strip().upper() if role_name is not None else str(target["role_name"])
        new_active = bool(is_active) if is_active is not None else bool(target["is_active"])

        if new_role not in ALL_ROLES:
            raise ValueError(f"Invalid role '{new_role}'.")
        if email is not None:
            clean_email = email.strip().lower()
            if not _EMAIL_RE.match(clean_email):
                raise ValueError("Invalid email address.")
            existing_email = self.repo.get_user_by_email(clean_email)
            if existing_email is not None and int(existing_email["user_id"]) != int(target_user_id):
                raise ValueError(f"Email '{clean_email}' is already registered to another account.")

        # Protect the last active administrator from demotion or deactivation.
        is_target_active_admin = str(target["role_name"]) == "ADMIN" and bool(target["is_active"])
        removing_admin_power = (new_role != "ADMIN") or (not new_active)
        if is_target_active_admin and removing_admin_power:
            active_admins = self.repo.count_users(active_only=True, role_name="ADMIN")
            if active_admins <= 1:
                self.repo.log_audit_event(
                    str(actor["username"]),
                    str(actor["role_name"]),
                    "LAST_ADMIN_PROTECTION",
                    resource=f"user:{target['username']}",
                    status="DENIED",
                    details={"attempted_role": new_role, "attempted_active": new_active},
                )
                raise ValueError(
                    "Operation blocked: cannot deactivate or demote the last active ADMIN account."
                )

        pw_hash = None
        if new_password:
            pw_errors = validate_password_strength(new_password)
            if pw_errors:
                raise ValueError("Weak password: " + " ".join(pw_errors))
            pw_hash = hash_password(new_password)

        old_role = str(target["role_name"])
        self.repo.update_user_record(
            user_id=target_user_id,
            full_name=full_name,
            email=email,
            role_name=new_role if role_name is not None else None,
            is_active=is_active,
            password_hash=pw_hash,
        )

        # Log distinct audit events for clarity
        if new_role != old_role:
            self.repo.log_audit_event(
                str(actor["username"]), str(actor["role_name"]), "ROLE_CHANGED",
                resource=f"user:{target['username']}", status="SUCCESS",
                details={"old_role": old_role, "new_role": new_role},
            )
        if is_active is not None and bool(is_active) != bool(target["is_active"]):
            self.repo.log_audit_event(
                str(actor["username"]), str(actor["role_name"]),
                "USER_ACTIVATED" if new_active else "USER_DEACTIVATED",
                resource=f"user:{target['username']}", status="SUCCESS",
            )
        if pw_hash is not None:
            self.repo.log_audit_event(
                str(actor["username"]), str(actor["role_name"]), "PASSWORD_RESET",
                resource=f"user:{target['username']}", status="SUCCESS",
            )
        if full_name is not None or email is not None:
            self.repo.log_audit_event(
                str(actor["username"]), str(actor["role_name"]), "USER_UPDATED",
                resource=f"user:{target['username']}", status="SUCCESS",
                details={"full_name": full_name, "email": email},
            )

    def update_setting(self, actor: Dict[str, object], key: str, value: str) -> None:
        require_permission(actor, "settings:manage", action=f"update_setting:{key}")
        self.repo.update_setting(key, value, updated_by=str(actor["username"]))
        self.repo.log_audit_event(
            str(actor["username"]), str(actor["role_name"]), "SETTING_UPDATED",
            resource=f"setting:{key}", status="SUCCESS",
            details={"new_value": value},
        )

    def log_report_export(self, actor: Dict[str, object], report_type: str, filename: str) -> None:
        self.repo.log_audit_event(
            str(actor.get("username", "unknown")),
            str(actor.get("role_name", "UNKNOWN")),
            "REPORT_EXPORTED",
            resource=filename,
            status="SUCCESS",
            details={"report_type": report_type},
        )


def _read_secrets_admin_config() -> Dict[str, str]:
    """Read optional initial admin config from environment variables or Streamlit secrets."""
    cfg = {
        "username": os.environ.get("CBA_ADMIN_USERNAME", "").strip(),
        "email": os.environ.get("CBA_ADMIN_EMAIL", "").strip(),
        "password": os.environ.get("CBA_ADMIN_PASSWORD", ""),
        "full_name": os.environ.get("CBA_ADMIN_FULL_NAME", "System Administrator").strip(),
    }
    if cfg["username"] and cfg["email"] and cfg["password"]:
        return cfg

    try:
        import streamlit as st

        if "admin" in st.secrets:
            sec = st.secrets["admin"]
            cfg["username"] = cfg["username"] or str(sec.get("username", "")).strip()
            cfg["email"] = cfg["email"] or str(sec.get("email", "")).strip()
            cfg["password"] = cfg["password"] or str(sec.get("password", ""))
            cfg["full_name"] = str(sec.get("full_name", cfg["full_name"])).strip()
    except Exception:
        # Secrets file may not exist yet — safe to ignore.
        pass
    return cfg


def bootstrap_admin_from_env_or_secrets(repo: AdminRepository) -> Tuple[bool, str]:
    """Create the initial ADMIN account strictly from env vars or Streamlit secrets.

    NEVER uses hardcoded default credentials.
    """
    if repo.count_users(active_only=True, role_name="ADMIN") > 0:
        return False, "Admin account already exists."

    cfg = _read_secrets_admin_config()
    if not (cfg["username"] and cfg["email"] and cfg["password"]):
        return False, "No initial admin credentials configured in environment variables or Streamlit secrets."

    pw_errors = validate_password_strength(cfg["password"])
    if pw_errors:
        return False, "Configured initial admin password does not meet policy: " + " ".join(pw_errors)

    username = cfg["username"].lower()
    if repo.get_user_by_username(username) is not None:
        return False, f"Username '{username}' already exists."

    repo.create_user_record(
        username=username,
        email=cfg["email"].lower(),
        full_name=cfg["full_name"] or "System Administrator",
        password_hash=hash_password(cfg["password"]),
        role_name="ADMIN",
        is_active=True,
    )
    repo.log_audit_event(
        actor_username="system_bootstrap",
        actor_role="SYSTEM",
        action="INITIAL_ADMIN_CREATED",
        resource=f"user:{username}",
        status="SUCCESS",
        details={"source": "env_or_secrets"},
    )
    logger.info("Initial ADMIN account '%s' bootstrapped securely.", username)
    return True, f"Initial ADMIN account '{username}' created."
