"""Customer Intelligence AI Assistant package (Modular LLM + Grounded Analytics)."""

from src.ai.assistant_service import (
    SUGGESTED_QUESTIONS,
    AssistantReply,
    CustomerIntelligenceAssistant,
)
from src.ai.context_builder import (
    build_analytics_context,
    build_customer_context,
    context_to_prompt_text,
)
from src.ai.llm_provider import (
    DEFAULT_GEMINI_MODEL,
    SUPPORTED_GEMINI_MODELS,
    GeminiProvider,
    LLMAPIError,
    LLMConfigError,
    LLMProvider,
    LLMRateLimitError,
    LLMResponse,
    LLMTimeoutError,
    get_gemini_config,
)

__all__ = [
    "AssistantReply",
    "CustomerIntelligenceAssistant",
    "DEFAULT_GEMINI_MODEL",
    "GeminiProvider",
    "LLMAPIError",
    "LLMConfigError",
    "LLMProvider",
    "LLMRateLimitError",
    "LLMResponse",
    "LLMTimeoutError",
    "SUGGESTED_QUESTIONS",
    "SUPPORTED_GEMINI_MODELS",
    "build_analytics_context",
    "build_customer_context",
    "context_to_prompt_text",
    "get_gemini_config",
]
