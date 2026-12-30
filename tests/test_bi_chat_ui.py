"""Streamlit AppTest coverage for AI BI Assistant & Gemini AI Assistant chat UX."""

from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.auth import AuthService, bootstrap_admin_from_env_or_secrets
from src.database import DatabaseManager
from src.database.admin_db import AdminRepository

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.fixture()
def app_env(tmp_path: Path, monkeypatch):
    db_file = tmp_path / "chat_ui_test.db"
    data_db = DatabaseManager(db_path=db_file)
    tx = pd.DataFrame(
        [
            ("INV1", "P1", "COFFEE BEANS", 3, pd.Timestamp("2025-01-10"), 12.0, 36.0, "C100", "United Kingdom"),
            ("INV2", "P2", "CERAMIC MUG", 2, pd.Timestamp("2025-02-14"), 8.0, 16.0, "C200", "France"),
        ],
        columns=["invoice_no", "stock_code", "description", "quantity", "invoice_date", "unit_price", "total_price", "customer_id", "country"],
    )
    data_db.save_transactions(tx, dataset_name="chat_fixture")

    repo = AdminRepository(db_path=db_file)
    monkeypatch.setenv("CBA_ADMIN_USERNAME", "chatadmin")
    monkeypatch.setenv("CBA_ADMIN_EMAIL", "chat@example.com")
    monkeypatch.setenv("CBA_ADMIN_PASSWORD", "Chat!Admin123")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    bootstrap_admin_from_env_or_secrets(repo)
    auth = AuthService(repo)
    admin_user, _ = auth.authenticate("chatadmin", "Chat!Admin123")
    return db_file, tx, admin_user


def _patch_dbs(db_file: Path):
    orig_admin_init = AdminRepository.__init__
    orig_db_init = DatabaseManager.__init__

    def _p_admin(self, db_path=db_file):
        return orig_admin_init(self, db_file)

    def _p_db(self, db_path=db_file):
        return orig_db_init(self, db_file)

    return patch.object(AdminRepository, "__init__", _p_admin), patch.object(DatabaseManager, "__init__", _p_db)


def test_bi_assistant_chat_input_suggestions_and_messages(app_env) -> None:
    db_file, tx, admin_user = app_env
    p_adm, p_db = _patch_dbs(db_file)

    with p_adm, p_db:
        at = AppTest.from_file(APP_PATH, default_timeout=60)
        at.session_state["auth_user"] = admin_user
        at.session_state["active_df"] = tx
        at.run()
        at.sidebar.radio[1].set_value("🤖 AI BI Assistant").run()
        assert not at.exception

        # 1. Both inline form input AND bottom chat_input MUST be present
        assert len(at.chat_input) == 1
        inline_inputs = [ti for ti in at.text_input if ti.key == "bi_inline_question_input"]
        assert len(inline_inputs) == 1

        # 2. Click a Quick Question Suggestion -> renders user + assistant messages & keeps input
        preset_btn = next(b for b in at.button if "total revenue" in b.label.lower())
        preset_btn.click().run()
        assert not at.exception
        assert len(at.chat_message) == 2
        assert len(at.chat_input) == 1
        assert len([ti for ti in at.text_input if ti.key == "bi_inline_question_input"]) == 1

        # 3. Submit via bottom st.chat_input() -> history grows & input stays visible
        at.chat_input[0].set_value("Show top 5 products").run()
        assert not at.exception
        assert len(at.chat_message) == 4
        assert len(at.chat_input) == 1

        # 4. Submit arbitrary SQL -> blocked cleanly with error message
        at.chat_input[0].set_value("DROP TABLE transactions;").run()
        assert not at.exception
        assert len(at.chat_message) == 6
        assert any("arbitrary SQL" in e.value for e in at.error)

        # 5. Switch to Gemini mode without API key -> clear configuration error
        engine_radio = next(r for r in at.radio if r.key == "bi_engine_mode")
        engine_radio.set_value("Gemini LLM (Grounded AI)").run()
        assert not at.exception
        assert any("API key" in e.value for e in at.error)

        # 6. Clear Conversation removes messages while keeping inputs visible
        clear_btn = next(b for b in at.button if b.key == "bi_clear_btn")
        clear_btn.click().run()
        assert not at.exception
        assert len(at.chat_message) == 0
        assert len(at.chat_input) == 1


def test_gemini_assistant_chat_input_visible_and_missing_key_error(app_env) -> None:
    db_file, tx, admin_user = app_env
    p_adm, p_db = _patch_dbs(db_file)

    with p_adm, p_db:
        at = AppTest.from_file(APP_PATH, default_timeout=60)
        at.session_state["auth_user"] = admin_user
        at.session_state["active_df"] = tx
        at.run()
        at.sidebar.radio[1].set_value("🧠 Customer Intelligence AI").run()
        assert not at.exception

        # Top-level bottom chat_input + inline input must both exist
        assert len(at.chat_input) == 1
        assert len([ti for ti in at.text_input if ti.key == "llm_text_input"]) == 1

        # Submit a message without Gemini API key -> shows clear config error & keeps input
        at.chat_input[0].set_value("Summarize monthly sales").run()
        assert not at.exception
        assert len(at.chat_message) == 2
        assert len(at.chat_input) == 1
        assert any("API key" in e.value or "secrets.toml" in e.value for e in at.error)
