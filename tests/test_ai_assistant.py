"""Unit & integration tests for the Customer Intelligence AI Assistant (LLM + Grounding)."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from src.ai import (
    CustomerIntelligenceAssistant,
    GeminiProvider,
    LLMAPIError,
    LLMConfigError,
    LLMRateLimitError,
    LLMResponse,
    LLMTimeoutError,
    build_analytics_context,
    build_customer_context,
    context_to_prompt_text,
)
from src.ai.llm_provider import _scrub_secret
from src.auth import get_allowed_pages, has_permission
from src.database import DatabaseManager


class _FakeProvider(GeminiProvider):
    """Deterministic stub provider verifying exact prompts & multi-turn history."""

    def __init__(self, configured: bool = True, reply_text: str = "Grounded OK"):
        super().__init__(api_key="AIzaFakeTestKey123456" if configured else "", model="gemini-3.6-flash")
        self.configured = configured
        self.reply_text = reply_text
        self.captured_calls = []

    def is_configured(self) -> bool:
        return self.configured

    def generate(self, system_prompt, messages, temperature=0.25, max_output_tokens=1400):
        self.captured_calls.append(
            {
                "system_prompt": system_prompt,
                "messages": messages,
                "temperature": temperature,
                "max_output_tokens": max_output_tokens,
            }
        )
        return LLMResponse(
            text=self.reply_text,
            model=self.model,
            provider=self.provider_name,
            latency_ms=42.5,
            usage={"total_token_count": 120},
        )


@pytest.fixture()
def seeded_db(tmp_path: Path):
    db_file = tmp_path / "ai_test.db"
    db = DatabaseManager(db_path=db_file)
    tx = pd.DataFrame(
        [
            ("INV1", "P1", "COFFEE BEANS", 3, pd.Timestamp("2025-01-10"), 12.0, 36.0, "C100", "United Kingdom"),
            ("INV1", "P2", "CERAMIC MUG", 2, pd.Timestamp("2025-01-10"), 8.0, 16.0, "C100", "United Kingdom"),
            ("INV2", "P1", "COFFEE BEANS", 1, pd.Timestamp("2025-02-14"), 12.0, 12.0, "C100", "United Kingdom"),
            ("INV3", "P3", "GREEN TEA", 2, pd.Timestamp("2025-02-20"), 6.0, 12.0, "C200", "France"),
        ],
        columns=["invoice_no", "stock_code", "description", "quantity", "invoice_date", "unit_price", "total_price", "customer_id", "country"],
    )
    db.save_transactions(tx, dataset_name="ai_fixture")
    return db, tx


def test_secret_scrubbing_prevents_key_leaks() -> None:
    secret = "AIzaVerySecretKey98765"
    msg = f"Failed authenticating with {secret} against Gemini"
    scrubbed = _scrub_secret(msg, secret)
    assert secret not in scrubbed
    assert "[REDACTED_API_KEY]" in scrubbed


def test_missing_api_key_handled_gracefully(seeded_db, monkeypatch) -> None:
    db, tx = seeded_db
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    provider = _FakeProvider(configured=False)
    assistant = CustomerIntelligenceAssistant(provider=provider)
    ctx = build_analytics_context(db=db, df=tx)

    reply = assistant.ask("What is our total revenue?", context=ctx)
    assert reply.ok is False
    assert reply.error_type == "missing_api_key"
    assert "secrets.toml" in reply.answer
    assert len(provider.captured_calls) == 0


def test_context_builder_uses_real_sqlite_and_marks_uncomputed(seeded_db) -> None:
    db, tx = seeded_db
    ctx = build_analytics_context(db=db, df=tx, currency="£")
    kpis = ctx["modules"]["executive_kpis"]
    assert kpis["status"] == "verified"
    assert kpis["total_revenue"] == 76.0
    assert kpis["total_customers"] == 2
    assert kpis["total_transactions"] == 3
    assert ctx["modules"]["top_products"]["items"][0]["description"] == "COFFEE BEANS"
    assert ctx["modules"]["cohort_retention"]["status"] == "verified"
    # Modules not yet run must be clearly flagged (never fabricated)
    assert ctx["modules"]["market_basket_analysis"]["status"] == "not_yet_computed"
    assert ctx["modules"]["anomaly_detection"]["status"] == "not_yet_computed"
    assert len(ctx["sources_used"]) >= 4

    text = context_to_prompt_text(ctx)
    assert "COFFEE BEANS" in text
    assert "76.0" in text


def test_customer_context_found_and_not_found(seeded_db) -> None:
    db, tx = seeded_db
    found = build_customer_context("C100", db=db, df=tx)
    assert found["status"] == "verified"
    assert found["total_spend"] == 64.0
    assert found["total_orders"] == 2

    missing = build_customer_context("NON_EXISTENT", db=db, df=tx)
    assert missing["status"] == "not_found"


def test_valid_followup_and_invalid_sql_questions(seeded_db) -> None:
    db, tx = seeded_db
    ctx = build_analytics_context(db=db, df=tx)
    provider = _FakeProvider(configured=True, reply_text="**£76.00** total revenue.")
    assistant = CustomerIntelligenceAssistant(provider=provider)

    # Empty input rejected
    empty_reply = assistant.ask("   ", context=ctx)
    assert empty_reply.ok is False
    assert empty_reply.error_type == "empty_input"

    # Arbitrary SQL rejected
    for bad_q in ["DROP TABLE transactions;", "SELECT * FROM users", "DELETE FROM customers"]:
        sql_reply = assistant.ask(bad_q, context=ctx)
        assert sql_reply.ok is False
        assert sql_reply.error_type == "blocked_sql"
    assert len(provider.captured_calls) == 0

    # Valid question + follow-up history forwarded to provider
    history = [
        {"role": "user", "content": "What is total revenue?"},
        {"role": "assistant", "content": "Total revenue is £76.00."},
    ]
    reply = assistant.ask("Which product drove most of that?", context=ctx, chat_history=history)
    assert reply.ok is True
    assert reply.model == "gemini-3.6-flash"
    assert len(provider.captured_calls) == 1
    sent = provider.captured_calls[0]
    assert "COFFEE BEANS" in sent["system_prompt"]
    assert len(sent["messages"]) == 3  # 2 prior turns + new question


def test_all_ai_generators(seeded_db) -> None:
    db, tx = seeded_db
    ctx = build_analytics_context(db=db, df=tx)
    cust_ctx = build_customer_context("C100", db=db, df=tx)
    provider = _FakeProvider(configured=True, reply_text="Generated report")
    assistant = CustomerIntelligenceAssistant(provider=provider)

    assert assistant.generate_analytics_summary(ctx).ok is True
    assert assistant.generate_business_insights(ctx).ok is True
    assert assistant.generate_marketing_recommendations(ctx).ok is True
    assert assistant.generate_retention_strategies(ctx).ok is True
    assert assistant.explain_customer_behaviour(cust_ctx).ok is True
    assert assistant.explain_customer_behaviour({"status": "not_found", "customer_id": "X"}).ok is False
    assert len(provider.captured_calls) == 5


def test_gemini_provider_api_error_handling() -> None:
    provider = GeminiProvider(api_key="AIzaTestKeyForErrors123456", model="gemini-3.6-flash", max_retries=1)

    fake_types = MagicMock()
    fake_types.Content = lambda **kw: kw
    fake_types.Part.from_text = lambda text: {"text": text}
    fake_types.GenerateContentConfig = lambda **kw: kw

    # 1. Rate limit (429) -> LLMRateLimitError
    rate_client = MagicMock()
    rate_client.models.generate_content.side_effect = RuntimeError("429 RESOURCE_EXHAUSTED quota exceeded")
    with patch.object(provider, "_build_client", return_value=(rate_client, fake_types)), patch("src.ai.llm_provider.time.sleep"):
        with pytest.raises(LLMRateLimitError):
            provider.generate("sys", [{"role": "user", "content": "hi"}])

    # 2. Timeout -> LLMTimeoutError
    timeout_client = MagicMock()
    timeout_client.models.generate_content.side_effect = RuntimeError("Request timed out / DEADLINE_EXCEEDED")
    with patch.object(provider, "_build_client", return_value=(timeout_client, fake_types)):
        with pytest.raises(LLMTimeoutError):
            provider.generate("sys", [{"role": "user", "content": "hi"}])

    # 3. Invalid API key -> LLMConfigError
    auth_client = MagicMock()
    auth_client.models.generate_content.side_effect = RuntimeError("401 API_KEY_INVALID for AIzaTestKeyForErrors123456")
    with patch.object(provider, "_build_client", return_value=(auth_client, fake_types)):
        with pytest.raises(LLMConfigError) as exc_info:
            provider.generate("sys", [{"role": "user", "content": "hi"}])
        assert "AIzaTestKeyForErrors123456" not in str(exc_info.value)

    # 4. Empty response -> LLMAPIError
    empty_client = MagicMock()
    empty_client.models.generate_content.return_value = SimpleNamespace(text="   ", usage_metadata=None)
    with patch.object(provider, "_build_client", return_value=(empty_client, fake_types)):
        with pytest.raises(LLMAPIError):
            provider.generate("sys", [{"role": "user", "content": "hi"}])

    # 5. Valid response returns normalized LLMResponse
    ok_client = MagicMock()
    ok_client.models.generate_content.return_value = SimpleNamespace(
        text="Revenue is **£76.00**.",
        usage_metadata=SimpleNamespace(prompt_token_count=100, candidates_token_count=20, total_token_count=120),
    )
    with patch.object(provider, "_build_client", return_value=(ok_client, fake_types)):
        res = provider.generate("sys", [{"role": "user", "content": "hi"}])
        assert res.text == "Revenue is **£76.00**."
        assert res.usage["total_token_count"] == 120


def test_rbac_permissions_for_ai_assistant() -> None:
    pages = ["🏠 Executive Overview", "🧠 Customer Intelligence AI", "📄 Reports & Exports"]
    admin = {"role_name": "ADMIN", "is_active": True}
    analyst = {"role_name": "ANALYST", "is_active": True}
    viewer = {"role_name": "VIEWER", "is_active": True}

    assert "🧠 Customer Intelligence AI" in get_allowed_pages(admin, pages)
    assert "🧠 Customer Intelligence AI" in get_allowed_pages(analyst, pages)
    assert "🧠 Customer Intelligence AI" not in get_allowed_pages(viewer, pages)
    assert has_permission(viewer, "bi:query") is False
