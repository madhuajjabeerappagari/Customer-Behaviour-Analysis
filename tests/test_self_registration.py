"""Tests for self-service registration, password change, role-escalation & logout isolation."""

import inspect
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

from src.auth import (
    USER_SESSION_KEYS,
    AuthService,
    bootstrap_admin_from_env_or_secrets,
    clear_user_session,
    get_allowed_pages,
    has_permission,
    verify_password,
)
from src.database import DatabaseManager
from src.database.admin_db import AdminRepository


@pytest.fixture()
def auth_ctx(tmp_path: Path, monkeypatch):
    db_file = tmp_path / "reg_test.db"
    data_db = DatabaseManager(db_path=db_file)
    tx = pd.DataFrame(
        [("INV1", "P1", "ITEM A", 1, pd.Timestamp("2025-01-01"), 10.0, 10.0, "C1", "UK")],
        columns=["invoice_no", "stock_code", "description", "quantity", "invoice_date", "unit_price", "total_price", "customer_id", "country"],
    )
    data_db.save_transactions(tx, dataset_name="keep_tx")

    repo = AdminRepository(db_path=db_file)
    monkeypatch.setenv("CBA_ADMIN_USERNAME", "rootadmin")
    monkeypatch.setenv("CBA_ADMIN_EMAIL", "root@example.com")
    monkeypatch.setenv("CBA_ADMIN_PASSWORD", "Str0ng!Admin99")
    created, _ = bootstrap_admin_from_env_or_secrets(repo)
    assert created is True
    return data_db, repo, AuthService(repo)


def test_self_registration_assigns_viewer_and_hashes_argon2(auth_ctx) -> None:
    data_db, repo, auth = auth_ctx

    uid = auth.register_user(
        full_name="Priya Sharma",
        username="Priya.S",
        email="Priya@Example.com",
        password="NewUser!Pass1",
        confirm_password="NewUser!Pass1",
    )
    assert uid > 0

    stored = repo.get_user_by_username("priya.s")
    assert stored is not None
    assert stored["role_name"] == "VIEWER"
    assert stored["email"] == "priya@example.com"
    assert stored["is_active"] == 1
    assert str(stored["password_hash"]).startswith("$argon2id$")
    assert verify_password("NewUser!Pass1", str(stored["password_hash"])) is True
    assert "NewUser!Pass1" not in str(stored["password_hash"])

    # Registered user can immediately log in independently
    user, err = auth.authenticate("priya.s", "NewUser!Pass1")
    assert user is not None and err == ""
    assert user["role_name"] == "VIEWER"

    # Existing SQLite transaction data untouched
    assert data_db.get_table_counts()["transactions"] == 1

    # Audit log records registration without exposing password
    logs = repo.get_audit_logs()
    assert "USER_SELF_REGISTERED" in set(logs["action"])
    assert "NewUser!Pass1" not in logs.to_string()


def test_registration_validation_and_duplicates(auth_ctx) -> None:
    _, repo, auth = auth_ctx

    # Input validation
    with pytest.raises(ValueError, match="Full name"):
        auth.register_user("A", "validuser", "v@example.com", "Valid!Pass1", "Valid!Pass1")
    with pytest.raises(ValueError, match="Username"):
        auth.register_user("Valid User", "x", "v@example.com", "Valid!Pass1", "Valid!Pass1")
    with pytest.raises(ValueError, match="email"):
        auth.register_user("Valid User", "validuser", "not-an-email", "Valid!Pass1", "Valid!Pass1")
    with pytest.raises(ValueError, match="do not match"):
        auth.register_user("Valid User", "validuser", "v@example.com", "Valid!Pass1", "Other!Pass2")
    with pytest.raises(ValueError, match="Weak password"):
        auth.register_user("Valid User", "validuser", "v@example.com", "weak", "weak")

    # Seed one self-registered user
    auth.register_user("Alice One", "alice1", "alice@example.com", "Alice!Pass1", "Alice!Pass1")

    # Duplicate username (case-insensitive)
    with pytest.raises(ValueError, match="already taken"):
        auth.register_user("Alice Two", "ALICE1", "alice2@example.com", "Alice!Pass1", "Alice!Pass1")

    # Duplicate email (case-insensitive)
    with pytest.raises(ValueError, match="already registered"):
        auth.register_user("Alice Three", "alice3", "ALICE@example.com", "Alice!Pass1", "Alice!Pass1")

    # Duplicate email against Admin-created account also blocked cleanly
    admin, _ = auth.authenticate("rootadmin", "Str0ng!Admin99")
    with pytest.raises(ValueError, match="already registered"):
        auth.create_user(admin, "bob1", "alice@example.com", "Bob", "Bob!Pass123", "ANALYST")

    assert "REGISTRATION_REJECTED" in set(repo.get_audit_logs()["action"])


def test_role_escalation_impossible_via_registration(auth_ctx) -> None:
    _, _, auth = auth_ctx

    # Method signature MUST NOT accept role/role_name/is_admin parameters
    sig_params = set(inspect.signature(auth.register_user).parameters.keys())
    assert "role" not in sig_params
    assert "role_name" not in sig_params
    assert "is_admin" not in sig_params

    with pytest.raises(TypeError):
        auth.register_user("Bad Actor", "bad1", "b@ex.com", "Bad!Pass123", "Bad!Pass123", role_name="ADMIN")

    auth.register_user("Normal User", "norm1", "norm@ex.com", "Norm!Pass123", "Norm!Pass123")
    viewer, _ = auth.authenticate("norm1", "Norm!Pass123")
    assert viewer["role_name"] == "VIEWER"

    # Strictly blocked from ADMIN & ANALYST capabilities
    for forbidden in ("admin:access", "users:manage", "settings:manage", "audit:read", "dataset:admin", "dataset:upload", "ml:run", "ml:retrain", "bi:query"):
        assert has_permission(viewer, forbidden) is False

    # Cannot see Gemini AI Assistant or Dataset Management
    pages = ["🏠 Executive Overview", "🧠 Customer Intelligence AI", "🗂️ Dataset Management", "📄 Reports & Exports"]
    allowed = get_allowed_pages(viewer, pages)
    assert allowed == ["🏠 Executive Overview", "📄 Reports & Exports"]

    # Cannot escalate own role via Admin create_user
    with pytest.raises(PermissionError):
        auth.create_user(viewer, "escalate", "e@ex.com", "Esc", "Esc!Pass123", "ADMIN")


def test_self_service_password_change_and_audit(auth_ctx) -> None:
    _, repo, auth = auth_ctx

    auth.register_user("Sam User", "sam1", "sam@example.com", "Sam!Pass123", "Sam!Pass123")
    repo.update_user_record(repo.get_user_by_username("sam1")["user_id"], must_change_password=True)
    user, _ = auth.authenticate("sam1", "Sam!Pass123")
    assert user["must_change_password"] is True

    # Wrong current password rejected
    with pytest.raises(ValueError, match="incorrect"):
        auth.change_own_password(user, "Wrong!Pass1", "New!Pass456", "New!Pass456")

    # Mismatch rejected
    with pytest.raises(ValueError, match="do not match"):
        auth.change_own_password(user, "Sam!Pass123", "New!Pass456", "Diff!Pass789")

    # Reusing same password rejected
    with pytest.raises(ValueError, match="different"):
        auth.change_own_password(user, "Sam!Pass123", "Sam!Pass123", "Sam!Pass123")

    # Weak password rejected
    with pytest.raises(ValueError, match="Weak password"):
        auth.change_own_password(user, "Sam!Pass123", "tiny", "tiny")

    # Valid update succeeds & clears must_change_password
    auth.change_own_password(user, "Sam!Pass123", "BrandNew!999", "BrandNew!999")
    assert repo.get_user_by_username("sam1")["must_change_password"] == 0

    # Old password stops working; new password works
    old_try, _ = auth.authenticate("sam1", "Sam!Pass123")
    assert old_try is None
    new_try, err = auth.authenticate("sam1", "BrandNew!999")
    assert new_try is not None and err == ""

    logs = repo.get_audit_logs()
    assert "SELF_PASSWORD_CHANGED" in set(logs["action"])
    assert "PASSWORD_CHANGE_FAILED" in set(logs["action"])
    logs_str = logs.to_string()
    assert "Sam!Pass123" not in logs_str
    assert "BrandNew!999" not in logs_str


def test_logout_session_isolation_clears_user_and_ai_state() -> None:
    fake_state = {key: f"sensitive_{key}" for key in USER_SESSION_KEYS}
    fake_state["llm_chat_history"] = [{"role": "user", "content": "secret customer query"}]
    fake_state["bi_chat_history"] = [{"question": "top secret"}]
    fake_state["active_df"] = pd.DataFrame({"x": [1, 2]})

    clear_user_session(fake_state)

    for key in USER_SESSION_KEYS:
        assert key not in fake_state, f"Session key '{key}' leaked across logout!"


def test_existing_admin_created_accounts_preserved(auth_ctx) -> None:
    _, repo, auth = auth_ctx
    admin, _ = auth.authenticate("rootadmin", "Str0ng!Admin99")
    assert admin is not None and admin["role_name"] == "ADMIN"

    auth.create_user(admin, "ana_keep", "ana_keep@ex.com", "Ana Keep", "Ana!Keep123", "ANALYST")
    ana, _ = auth.authenticate("ana_keep", "Ana!Keep123")
    assert ana is not None and ana["role_name"] == "ANALYST"
    assert has_permission(ana, "bi:query") is True
    assert has_permission(ana, "ml:run") is True
    assert has_permission(ana, "admin:access") is False


def test_ui_signup_tab_and_change_password_render(auth_ctx, tmp_path: Path) -> None:
    from streamlit.testing.v1 import AppTest

    _, repo, auth = auth_ctx
    db_path = repo.db_path
    orig_init = AdminRepository.__init__

    def patched_init(self, db_path_arg=db_path):
        return orig_init(self, db_path)

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    with patch.object(AdminRepository, "__init__", patched_init):
        # 1. Unauthenticated Sign In / Sign Up screen
        at = AppTest.from_file(str(app_path), default_timeout=60)
        at.run()
        assert not at.exception, f"Login/Signup error: {at.exception}"
        tab_labels = [t.label for t in at.tabs]
        assert any("Sign In" in lbl for lbl in tab_labels)
        assert any("Sign Up" in lbl for lbl in tab_labels)

        # 2. Signed-in Change Password screen
        user, _ = auth.authenticate("rootadmin", "Str0ng!Admin99")
        at2 = AppTest.from_file(str(app_path), default_timeout=60)
        at2.session_state["auth_user"] = user
        at2.session_state["show_change_password"] = True
        at2.run()
        assert not at2.exception, f"Change Password error: {at2.exception}"
