"""Customer Intelligence AI Assistant Service.

Coordinates the Analytics Context Builder and the modular LLM Provider.
Enforces strict grounding rules so the LLM NEVER fabricates customer records,
sales numbers, model accuracy, or business results.
"""

from dataclasses import dataclass, field
import re
from typing import Any, Dict, List, Optional

from src.ai.context_builder import context_to_prompt_text
from src.ai.llm_provider import (
    LLMConfigError,
    LLMError,
    LLMProvider,
    GeminiProvider,
)
from src.logger import get_logger

logger = get_logger("cba.ai.assistant")

SUGGESTED_QUESTIONS = [
    "Which customer segment generates the highest revenue?",
    "Who are our most valuable customers?",
    "What are the major purchasing trends?",
    "Which products are frequently purchased together?",
    "What are the customer retention patterns?",
    "Explain customer churn insights and limitations.",
    "Summarize monthly sales performance.",
    "Which customers or days have unusual purchasing patterns?",
    "Suggest strategies to improve customer retention.",
    "Provide prioritized business recommendations based on actual analytics.",
]

_SQL_MUTATION_RE = re.compile(
    r"^\s*(select|drop|delete|insert|update|alter|create|truncate|pragma|attach|detach)\b",
    re.IGNORECASE,
)

GROUNDING_SYSTEM_PROMPT = """You are the **Customer Intelligence AI Assistant** for a Customer Behaviour Analysis platform powered by genuine UCI Online Retail data, SQLite, and Scikit-learn / MLxtend models.

STRICT GROUNDING & SAFETY RULES (MUST FOLLOW):
1. Use ONLY the verified numbers, customer IDs, products, segments, metrics, dates, and rules present in the **VERIFIED ANALYTICS CONTEXT** below.
2. NEVER invent, estimate, or hallucinate customer records, dollar/pound amounts, percentages, model accuracy, or product pairings that are not in the context.
3. If a module shows `"status": "not_yet_computed"` or lacks the requested detail, state clearly which page/module to run first (e.g., "Run **Market Basket Analysis** first to populate association rules") instead of guessing.
4. Clearly separate:
   - **Verified Data / ML Outputs** (exact historical metrics & model predictions from Python/SQLite)
   - **AI Explanation & Strategic Recommendations** (your interpretation and actionable advice)
5. Mention model limitations honestly when discussing CLV, churn (non-contractual inactivity proxy), or sales forecasts (probabilistic estimates, never guaranteed outcomes).
6. Refuse any request to execute raw SQL, modify the database, reveal API keys/secrets, or bypass access controls.
7. Format responses cleanly using concise Markdown: bullet points, short tables when comparing segments/months/models, and **bold** key metrics using the provided `currency_symbol`.
8. Maintain awareness of earlier turns in the conversation for natural follow-up questions.
"""


@dataclass
class AssistantReply:
    """Structured response from CustomerIntelligenceAssistant."""

    ok: bool
    answer: str
    provider: str = "Google Gemini"
    model: str = ""
    latency_ms: float = 0.0
    sources_used: List[str] = field(default_factory=list)
    usage: Dict[str, int] = field(default_factory=dict)
    error_type: str = ""


class CustomerIntelligenceAssistant:
    """Orchestrates grounded LLM Q&A and executive intelligence generators."""

    def __init__(self, provider: Optional[LLMProvider] = None) -> None:
        self.provider: LLMProvider = provider if provider is not None else GeminiProvider()

    def is_ready(self) -> bool:
        return self.provider.is_configured()

    def _build_system_prompt(self, context: Dict[str, Any], task_instruction: str = "") -> str:
        ctx_json = context_to_prompt_text(context)
        parts = [
            GROUNDING_SYSTEM_PROMPT,
            "\n---\n### VERIFIED ANALYTICS CONTEXT (JSON)\n```json\n" + ctx_json + "\n```",
        ]
        if task_instruction:
            parts.append("\n---\n### SPECIFIC TASK\n" + task_instruction)
        return "\n".join(parts)

    def _call_provider(
        self,
        system_prompt: str,
        messages: List[Dict[str, str]],
        sources_used: List[str],
        temperature: float = 0.25,
        max_output_tokens: int = 1400,
    ) -> AssistantReply:
        if not self.provider.is_configured():
            return AssistantReply(
                ok=False,
                answer=(
                    "Google Gemini API key is not configured yet. Add your key in "
                    "`.streamlit/secrets.toml` (local) or **App Settings → Secrets** on "
                    "Streamlit Community Cloud under:\n\n"
                    "```toml\n[gemini]\napi_key = \"YOUR_GOOGLE_GEMINI_API_KEY\"\n"
                    "model = \"gemini-3.6-flash\"\n```"
                ),
                provider=self.provider.provider_name,
                error_type="missing_api_key",
                sources_used=sources_used,
            )

        try:
            resp = self.provider.generate(
                system_prompt=system_prompt,
                messages=messages,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
            )
            return AssistantReply(
                ok=True,
                answer=resp.text,
                provider=resp.provider,
                model=resp.model,
                latency_ms=resp.latency_ms,
                sources_used=sources_used,
                usage=resp.usage,
            )
        except LLMConfigError as exc:
            return AssistantReply(
                ok=False,
                answer=str(exc),
                provider=self.provider.provider_name,
                error_type="config_error",
                sources_used=sources_used,
            )
        except LLMError as exc:
            return AssistantReply(
                ok=False,
                answer=str(exc),
                provider=self.provider.provider_name,
                error_type="api_error",
                sources_used=sources_used,
            )
        except Exception as exc:
            logger.exception("Unexpected error in CustomerIntelligenceAssistant")
            return AssistantReply(
                ok=False,
                answer=f"Unexpected assistant error: {exc}",
                provider=self.provider.provider_name,
                error_type="unexpected_error",
                sources_used=sources_used,
            )

    def ask(
        self,
        question: str,
        context: Dict[str, Any],
        chat_history: Optional[List[Dict[str, str]]] = None,
        max_history_turns: int = 8,
    ) -> AssistantReply:
        """Answer a natural-language question grounded in verified analytics context."""
        q_clean = (question or "").strip()
        if not q_clean:
            return AssistantReply(
                ok=False,
                answer="Please enter a question for the Customer Intelligence AI Assistant.",
                error_type="empty_input",
            )

        # Explicitly guard against arbitrary SQL execution attempts.
        if _SQL_MUTATION_RE.match(q_clean):
            logger.warning("Blocked raw SQL attempt in LLM assistant: %s", q_clean[:80])
            return AssistantReply(
                ok=False,
                answer=(
                    "For security, arbitrary SQL queries or database modifications are not allowed. "
                    "Please ask your question in plain English (for example: *'Which customer segment "
                    "generates the highest revenue?'*)."
                ),
                error_type="blocked_sql",
                sources_used=["Security Guard"],
            )

        messages: List[Dict[str, str]] = []
        if chat_history:
            for turn in chat_history[-max_history_turns:]:
                role = str(turn.get("role", "user"))
                content = str(turn.get("content", "")).strip()
                if role in {"user", "assistant", "model"} and content:
                    messages.append({"role": role, "content": content})
        messages.append({"role": "user", "content": q_clean})

        system_prompt = self._build_system_prompt(context)
        sources = list(context.get("sources_used", []))
        return self._call_provider(system_prompt, messages, sources_used=sources)

    def generate_analytics_summary(self, context: Dict[str, Any]) -> AssistantReply:
        """Generate an executive automatic summary of all verified analytics modules."""
        task = (
            "Write a concise, boardroom-ready **Executive Analytics Summary** covering: "
            "(1) Headline KPIs & Date Coverage, (2) Sales Trends & Best/Lowest Months, "
            "(3) Customer Segments & Retention, (4) Predictive Model Highlights (CLV, Churn, Forecasting), "
            "(5) Key Anomalies & Market Basket Findings, and (6) Top 3 Immediate Priorities. "
            "Clearly label any module that is `not_yet_computed`."
        )
        return self._call_provider(
            self._build_system_prompt(context, task),
            [{"role": "user", "content": "Generate the automatic executive analytics summary."}],
            sources_used=list(context.get("sources_used", [])),
            temperature=0.2,
            max_output_tokens=1600,
        )

    def generate_business_insights(self, context: Dict[str, Any]) -> AssistantReply:
        """Generate structured, data-backed business insights separating facts from interpretations."""
        task = (
            "Generate 6 to 8 high-impact **Business Insights**. For each insight, provide: "
            "**Insight Title**, **Verified Evidence** (exact figures from context), and "
            "**Business Implication**. Do not fabricate numbers or cover uncomputed modules as factual."
        )
        return self._call_provider(
            self._build_system_prompt(context, task),
            [{"role": "user", "content": "Generate key business insights from our verified customer analytics."}],
            sources_used=list(context.get("sources_used", [])),
            temperature=0.25,
            max_output_tokens=1500,
        )

    def generate_marketing_recommendations(self, context: Dict[str, Any]) -> AssistantReply:
        """Generate targeted AI marketing and cross-selling recommendations."""
        task = (
            "Create a practical **AI Marketing & Cross-Selling Plan** tied directly to the verified "
            "RFM segments, K-Means clusters, top products, countries, and Market Basket association rules "
            "(if available). Include target segment, campaign idea, recommended product/bundle, and KPI to track."
        )
        return self._call_provider(
            self._build_system_prompt(context, task),
            [{"role": "user", "content": "Provide data-driven marketing and cross-selling recommendations."}],
            sources_used=list(context.get("sources_used", [])),
            temperature=0.35,
            max_output_tokens=1500,
        )

    def generate_retention_strategies(self, context: Dict[str, Any]) -> AssistantReply:
        """Generate customer retention strategies grounded in cohort, RFM & churn metrics."""
        task = (
            "Develop a tiered **Customer Retention Playbook** using the verified Cohort retention, "
            "repeat purchase rate, median order gap, RFM segments, and Churn risk predictions (noting "
            "non-contractual inactivity proxy limitations). Break down actions for **High Risk**, "
            "**Medium Risk**, **Champions / Low Risk**, and **New Single-Order Buyers**."
        )
        return self._call_provider(
            self._build_system_prompt(context, task),
            [{"role": "user", "content": "Suggest prioritized strategies to improve customer retention."}],
            sources_used=list(context.get("sources_used", [])),
            temperature=0.3,
            max_output_tokens=1500,
        )

    def explain_customer_behaviour(self, customer_context: Dict[str, Any]) -> AssistantReply:
        """Explain an individual real customer's purchasing behaviour, value, and risk."""
        if customer_context.get("status") != "verified":
            return AssistantReply(
                ok=False,
                answer=f"Customer `{customer_context.get('customer_id', 'unknown')}` was not found in the database.",
                error_type="not_found",
            )
        task = (
            "Provide a crisp **Customer Behaviour Explanation** for this specific customer covering: "
            "(1) Purchase Profile & Cadence (citing exact spend, orders, dates, country), "
            "(2) Product Preferences, (3) RFM / Segment & Predictive Risk/CLV Interpretation (only if present in JSON), "
            "and (4) 3 Personalized Next-Best-Actions. Keep ML predictions strictly separated from your narrative advice."
        )
        return self._call_provider(
            self._build_system_prompt(customer_context, task),
            [{"role": "user", "content": f"Explain purchasing behaviour for Customer ID {customer_context['customer_id']}."}],
            sources_used=[f"SQLite: customer {customer_context['customer_id']} transaction history"],
            temperature=0.25,
            max_output_tokens=1200,
        )
