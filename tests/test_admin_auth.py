"""Security, Authentication (Argon2id), RBAC, User Mgmt & Audit Log Tests."""

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

from src.auth import (
    AuthService,
    bootstrap_admin_from_env_or_secrets,
    get_allowed_pages,
    has_permission,
    hash_password,
    require_permission,
    sanitize_audit_details,
    validate_password_strength,
    verify_password,
)
from src.database import DatabaseManager
from src.database.admin_db import AdminRepository
from src.preprocessing import auto_map_columns, validate_mapped_dataframe


@pytest.fixture()
def admin_env(tmp_path: Path, monkeypatch):
    """Isolated SQLite database with one env-bootstrapped ADMIN account."""
    db_file = tmp_path / "admin_test.db"
    # Seed a transaction row to verify migrations preserve existing data untouched.
    data_db = DatabaseManager(db_path=db_file)
    sample_tx = pd.DataFrame(
        [("INV1", "P1", "ITEM A", 2, pd.Timestamp("2025-01-10"), 10.0, 20.0, "C1", "UK")],
        columns=["invoice_no", "stock_code", "description", "quantity", "invoice_date", "unit_price", "total_price", "customer_id", "country"],
    )
    data_db.save_transactions(sample_tx, dataset_name="keep_me")

    repo = AdminRepository(db_path=db_file)
    monkeypatch.setenv("CBA_ADMIN_USERNAME", "rootadmin")
    monkeypatch.setenv("CBA_ADMIN_EMAIL", "root@example.com")
    monkeypatch.setenv("CBA_ADMIN_PASSWORD", "Str0ng!AdminPass")
    created, msg = bootstrap_admin_from_env_or_secrets(repo)
    assert created is True, msg
    auth = AuthService(repo)
    return data_db, repo, auth


def test_argon2_password_hashing_and_policy() -> None:
    pw = "My$ecurePass99"
    h1 = hash_password(pw)
    h2 = hash_password(pw)
    assert h1.startswith("$argon2id$")
    assert h1 != h2  # unique random salt per hash
    assert verify_password(pw, h1) is True
    assert verify_password("WrongPass!", h1) is False
    assert verify_password("", h1) is False

    # Weak passwords rejected
    assert len(validate_password_strength("short")) > 0
    assert len(validate_password_strength("alllowercase1!")) > 0
    assert validate_password_strength(pw) == []


def test_audit_sanitizer_redacts_secrets() -> None:
    raw = {
        "username": "alice",
        "password": "SuperSecretValue",
        "api_token": "tok_12345",
        "nested": {"secret_key": "xyz", "role": "ANALYST"},
    }
    clean = sanitize_audit_details(raw)
    assert clean["username"] == "alice"
    assert clean["password"] == "[REDACTED]"
    assert clean["api_token"] == "[REDACTED]"
    assert clean["nested"]["secret_key"] == "[REDACTED]"
    assert clean["nested"]["role"] == "ANALYST"


def test_admin_migration_preserves_existing_transactions(admin_env) -> None:
    data_db, repo, _ = admin_env
    counts = data_db.get_table_counts()
    assert counts["transactions"] == 1
    assert counts["customers"] == 1
    # Ensure all required admin tables exist
    roles = repo.get_roles()
    assert set(roles["role_name"]) == {"ADMIN", "ANALYST", "VIEWER"}


def test_admin_login_logout_and_failure_throttling(admin_env) -> None:
    _, repo, auth = admin_env

    # Failed login logged
    bad_user, err = auth.authenticate("rootadmin", "WrongPassword!1")
    assert bad_user is None
    assert "Invalid" in err

    # Successful login
    user, err = auth.authenticate("rootadmin", "Str0ng!AdminPass")
    assert user is not None and err == ""
    assert user["role_name"] == "ADMIN"
    assert "password_hash" not in user

    # Session expiry check
    assert auth.is_session_expired(user) is False
    expired_user = dict(user)
    expired_user["last_activity_at"] = (datetime.now(timezone.utc) - timedelta(hours=3)).isoformat()
    assert auth.is_session_expired(expired_user) is True

    auth.logout(user)
    actions = set(repo.get_audit_logs()["action"])
    assert {"LOGIN_FAILURE", "LOGIN_SUCCESS", "LOGOUT"}.issubset(actions)

    # Brute-force throttling
    for _ in range(5):
        auth.authenticate("rootadmin", "BadPass!1")
    locked, lock_msg = auth.authenticate("rootadmin", "Str0ng!AdminPass")
    assert locked is None
    assert "Too many failed attempts" in lock_msg


def test_user_management_and_last_admin_protection(admin_env) -> None:
    _, repo, auth = admin_env
    admin, _ = auth.authenticate("rootadmin", "Str0ng!AdminPass")
    assert admin is not None

    # Create Analyst & Viewer
    analyst_id = auth.create_user(admin, "analyst1", "a1@example.com", "Alice Analyst", "Ana!ystPass1", "ANALYST")
    viewer_id = auth.create_user(admin, "viewer1", "v1@example.com", "Bob Viewer", "Vi3wer!Pass1", "VIEWER")
    assert analyst_id > 0 and viewer_id > 0

    # Password hashes must NEVER appear in safe directory listing
    users_df = repo.list_users_safe()
    assert "password_hash" not in users_df.columns
    assert len(users_df) == 3

    # Protect last active ADMIN from deactivation or demotion
    with pytest.raises(ValueError, match="last active ADMIN"):
        auth.update_user(admin, int(admin["user_id"]), is_active=False)
    with pytest.raises(ValueError, match="last active ADMIN"):
        auth.update_user(admin, int(admin["user_id"]), role_name="ANALYST")

    # Promoting another user allows safe role management
    auth.update_user(admin, analyst_id, role_name="ADMIN")
    assert "ROLE_CHANGED" in set(repo.get_audit_logs()["action"])

    # Deactivating Viewer blocks login
    auth.update_user(admin, viewer_id, is_active=False)
    v_user, v_err = auth.authenticate("viewer1", "Vi3wer!Pass1")
    assert v_user is None
    assert "deactivated" in v_err.lower()


def test_rbac_restrictions_analyst_viewer_and_unauth(admin_env) -> None:
    _, repo, auth = admin_env
    admin, _ = auth.authenticate("rootadmin", "Str0ng!AdminPass")
    auth.create_user(admin, "ana", "ana@example.com", "Ana", "Ana!Pass123", "ANALYST")
    auth.create_user(admin, "vie", "vie@example.com", "Vie", "Vie!Pass123", "VIEWER")

    analyst, _ = auth.authenticate("ana", "Ana!Pass123")
    viewer, _ = auth.authenticate("vie", "Vie!Pass123")

    # ANALYST allowed analytics/ML/reports but blocked from admin/users/settings/audit/retrain
    assert has_permission(analyst, "analytics:read") is True
    assert has_permission(analyst, "ml:run") is True
    assert has_permission(analyst, "reports:export") is True
    assert has_permission(analyst, "users:manage") is False
    assert has_permission(analyst, "settings:manage") is False
    assert has_permission(analyst, "audit:read") is False
    assert has_permission(analyst, "dataset:admin") is False
    assert has_permission(analyst, "ml:retrain") is False

    with pytest.raises(PermissionError):
        auth.create_user(analyst, "hacker", "h@x.com", "H", "Hack!Pass123", "ADMIN")
    with pytest.raises(PermissionError):
        auth.update_setting(analyst, "session_timeout_minutes", "999")
    with pytest.raises(PermissionError):
        require_permission(analyst, "admin:access", "open_admin_dashboard")

    # VIEWER strictly read-only on approved analytics & exports
    assert has_permission(viewer, "analytics:read") is True
    assert has_permission(viewer, "reports:export") is True
    assert has_permission(viewer, "ml:run") is False
    assert has_permission(viewer, "dataset:upload") is False
    assert has_permission(viewer, "bi:query") is False
    assert has_permission(viewer, "admin:access") is False

    sample_pages = [
        "🏠 Executive Overview",
        "📈 Customer Analytics",
        "💎 CLV Prediction",
        "🗂️ Dataset Management",
        "📄 Reports & Exports",
    ]
    viewer_pages = get_allowed_pages(viewer, sample_pages)
    assert "🏠 Executive Overview" in viewer_pages
    assert "📄 Reports & Exports" in viewer_pages
    assert "💎 CLV Prediction" not in viewer_pages
    assert "🗂️ Dataset Management" not in viewer_pages

    # Audit log must never contain plaintext passwords
    all_logs_str = repo.get_audit_logs().to_string()
    assert "Str0ng!AdminPass" not in all_logs_str
    assert "Ana!Pass123" not in all_logs_str
    assert "Vie!Pass123" not in all_logs_str


def test_dataset_validation_and_audit_events(admin_env) -> None:
    _, repo, auth = admin_env
    admin, _ = auth.authenticate("rootadmin", "Str0ng!AdminPass")

    bad_df = pd.DataFrame({"foo": [1, 2], "bar": ["a", "b"]})
    bad_map = auto_map_columns(list(bad_df.columns))
    errs = validate_mapped_dataframe(bad_df, bad_map)
    assert len(errs) >= 1

    repo.log_dataset_event("sales.csv", ".csv", 100, 9, 0, str(admin["username"]), "REPLACE", "backup.parquet")
    repo.log_model_event("CLV Prediction", "Random Forest", {"mae": 100.0}, str(admin["username"]))
    auth.log_report_export(admin, "PDF", "exec_report.pdf")

    assert len(repo.get_dataset_history()) == 1
    assert len(repo.get_model_history()) == 1
    assert "REPORT_EXPORTED" in set(repo.get_audit_logs()["action"])
