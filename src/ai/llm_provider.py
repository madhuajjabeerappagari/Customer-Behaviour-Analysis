"""Modular LLM Provider layer using the official Google Gemini SDK (google-genai).

Security & Reliability Design:
- Reads API keys strictly from Streamlit Secrets or environment variables.
- Never hardcodes API keys or logs/returns secret values in error messages.
- Enforces API timeouts and bounded exponential backoff for rate-limit (429) errors.
- Abstract LLMProvider interface allows adding other providers cleanly later.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import os
import time
from typing import Dict, List, Optional

from src.logger import get_logger

logger = get_logger("cba.llm")

DEFAULT_GEMINI_MODEL = "gemini-3.6-flash"
SUPPORTED_GEMINI_MODELS = [
    "gemini-3.6-flash",
    "gemini-3.8-flash",
    "gemini-3.1-flash-lite",
    "gemini-4-hydrogen",
    "gemini-2.5-flash",
]


class LLMError(RuntimeError):
    """Base error for LLM provider failures."""


class LLMConfigError(LLMError):
    """Raised when an API key or SDK dependency is missing/invalid."""


class LLMRateLimitError(LLMError):
    """Raised when the LLM API returns rate-limit / quota exhaustion (HTTP 429)."""


class LLMTimeoutError(LLMError):
    """Raised when an LLM request exceeds the configured timeout."""


class LLMAPIError(LLMError):
    """Raised for unexpected remote API errors."""


@dataclass
class LLMResponse:
    """Normalized LLM generation result across providers."""

    text: str
    model: str
    provider: str
    latency_ms: float = 0.0
    usage: Dict[str, int] = field(default_factory=dict)


def _scrub_secret(message: str, secret: str) -> str:
    """Ensure API keys never leak into exception text or logs."""
    cleaned = str(message)
    if secret and len(secret) >= 6:
        cleaned = cleaned.replace(secret, "[REDACTED_API_KEY]")
    return cleaned


def get_gemini_config() -> Dict[str, object]:
    """Read Gemini configuration safely from Streamlit Secrets or environment variables.

    Supported Streamlit Secrets layouts:
        [gemini]
        api_key = "..."
        model = "gemini-3.6-flash"
        timeout_seconds = 30
        max_retries = 2

    Or top-level:
        GEMINI_API_KEY = "..."
    """
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    model = os.environ.get("GEMINI_MODEL", "").strip() or DEFAULT_GEMINI_MODEL
    timeout_s = int(os.environ.get("GEMINI_TIMEOUT_SECONDS", "30"))
    max_retries = int(os.environ.get("GEMINI_MAX_RETRIES", "2"))

    try:
        import streamlit as st

        if "gemini" in st.secrets:
            sec = st.secrets["gemini"]
            api_key = api_key or str(sec.get("api_key", "")).strip()
            sec_model = str(sec.get("model", "")).strip()
            if sec_model:
                model = sec_model
            if sec.get("timeout_seconds") is not None:
                timeout_s = int(sec.get("timeout_seconds"))
            if sec.get("max_retries") is not None:
                max_retries = int(sec.get("max_retries"))
        elif "GEMINI_API_KEY" in st.secrets:
            api_key = api_key or str(st.secrets["GEMINI_API_KEY"]).strip()
    except Exception:
        # Streamlit secrets.toml may not exist locally — fall through safely.
        pass

    return {
        "api_key": api_key,
        "model": model,
        "timeout_seconds": max(5, min(timeout_s, 120)),
        "max_retries": max(0, min(max_retries, 4)),
    }


class LLMProvider(ABC):
    """Abstract interface for interchangeable LLM providers."""

    provider_name: str = "abstract"

    @abstractmethod
    def is_configured(self) -> bool:
        """Return True if credentials and SDK are ready to call the API."""

    @abstractmethod
    def generate(
        self,
        system_prompt: str,
        messages: List[Dict[str, str]],
        temperature: float = 0.25,
        max_output_tokens: int = 1400,
    ) -> LLMResponse:
        """Send system instructions and conversation messages, returning LLMResponse."""

    def test_connection(self) -> Dict[str, object]:
        """Run a minimal live ping to verify API key & model reachability."""
        if not self.is_configured():
            return {"ok": False, "message": "API key is not configured."}
        try:
            resp = self.generate(
                system_prompt="Reply strictly with the single word: CONNECTED",
                messages=[{"role": "user", "content": "Ping"}],
                temperature=0.0,
                max_output_tokens=16,
            )
            return {
                "ok": True,
                "model": resp.model,
                "latency_ms": round(resp.latency_ms, 1),
                "message": f"Connected to {resp.model} in {resp.latency_ms:.0f} ms.",
            }
        except LLMError as exc:
            return {"ok": False, "message": str(exc)}


class GeminiProvider(LLMProvider):
    """Google Gemini API provider powered by the official google-genai SDK."""

    provider_name = "Google Gemini"

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        timeout_seconds: Optional[int] = None,
        max_retries: Optional[int] = None,
    ) -> None:
        cfg = get_gemini_config()
        self._api_key = (api_key if api_key is not None else str(cfg["api_key"])).strip()
        self.model = (model if model is not None else str(cfg["model"])).strip() or DEFAULT_GEMINI_MODEL
        self.timeout_seconds = int(timeout_seconds if timeout_seconds is not None else cfg["timeout_seconds"])
        self.max_retries = int(max_retries if max_retries is not None else cfg["max_retries"])

    def is_configured(self) -> bool:
        return bool(self._api_key)

    def _build_client(self):
        if not self._api_key:
            raise LLMConfigError(
                "Google Gemini API key is not configured. Add `[gemini] api_key = \"...\"` "
                "to `.streamlit/secrets.toml` (local) or App Settings → Secrets (Streamlit Cloud)."
            )
        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise LLMConfigError(
                "The `google-genai` package is not installed. Run `pip install google-genai` "
                "or add `google-genai>=1.0.0` to `requirements.txt`."
            ) from exc

        http_opts = types.HttpOptions(timeout=self.timeout_seconds * 1000)
        return genai.Client(api_key=self._api_key, http_options=http_opts), types

    def list_available_models(self) -> List[str]:
        """Discover generateContent-capable Gemini models visible to this API key."""
        client, _ = self._build_client()
        models: List[str] = []
        try:
            for m in client.models.list():
                name = str(getattr(m, "name", "")).replace("models/", "")
                if not name or "gemini" not in name.lower():
                    continue
                if any(skip in name.lower() for skip in ("embedding", "imagen", "veo", "tts", "live", "audio", "transcribe")):
                    continue
                models.append(name)
        except Exception as exc:
            safe_err = _scrub_secret(str(exc), self._api_key)
            logger.warning("Failed to list Gemini models: %s", safe_err)
            raise LLMAPIError(f"Could not list Gemini models: {safe_err}") from exc
        return sorted(set(models))

    def generate(
        self,
        system_prompt: str,
        messages: List[Dict[str, str]],
        temperature: float = 0.25,
        max_output_tokens: int = 1400,
    ) -> LLMResponse:
        if not messages:
            raise ValueError("Cannot call Gemini with an empty message list.")

        client, types = self._build_client()

        contents = []
        for msg in messages:
            role_raw = str(msg.get("role", "user")).lower()
            role = "model" if role_raw in {"assistant", "model"} else "user"
            text = str(msg.get("content", "")).strip()
            if not text:
                continue
            contents.append(types.Content(role=role, parts=[types.Part.from_text(text=text)]))

        if not contents:
            raise ValueError("All chat messages were empty.")

        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=float(temperature),
            max_output_tokens=int(max_output_tokens),
        )

        last_err: Optional[Exception] = None
        start = time.perf_counter()

        for attempt in range(self.max_retries + 1):
            try:
                response = client.models.generate_content(
                    model=self.model,
                    contents=contents,
                    config=config,
                )
                latency_ms = (time.perf_counter() - start) * 1000.0
                text = getattr(response, "text", None) or ""
                if not text.strip():
                    raise LLMAPIError(
                        "Gemini returned an empty response. Try rephrasing your question or checking safety filters."
                    )

                usage: Dict[str, int] = {}
                usage_meta = getattr(response, "usage_metadata", None)
                if usage_meta is not None:
                    for key in ("prompt_token_count", "candidates_token_count", "total_token_count"):
                        val = getattr(usage_meta, key, None)
                        if isinstance(val, int):
                            usage[key] = val

                logger.info(
                    "Gemini response OK: model=%s latency=%.0fms tokens=%s",
                    self.model,
                    latency_ms,
                    usage.get("total_token_count", "n/a"),
                )
                return LLMResponse(
                    text=text.strip(),
                    model=self.model,
                    provider=self.provider_name,
                    latency_ms=latency_ms,
                    usage=usage,
                )
            except Exception as exc:
                last_err = exc
                err_str = _scrub_secret(str(exc), self._api_key)
                low = err_str.lower()

                # Rate limit / transient overload -> retry with bounded backoff
                is_rate_limit = any(tok in low for tok in ("429", "resource_exhausted", "rate limit", "quota"))
                is_timeout = any(tok in low for tok in ("timeout", "timed out", "deadline_exceeded"))
                is_transient = any(tok in low for tok in ("503", "unavailable", "internal error", "connection reset"))

                if (is_rate_limit or is_transient) and attempt < self.max_retries:
                    delay = min(1.5 * (2 ** attempt), 6.0)
                    logger.warning(
                        "Gemini transient error (attempt %d/%d): %s — retrying in %.1fs",
                        attempt + 1,
                        self.max_retries + 1,
                        err_str[:180],
                        delay,
                    )
                    time.sleep(delay)
                    continue

                if is_rate_limit:
                    logger.error("Gemini rate limit reached: %s", err_str[:220])
                    raise LLMRateLimitError(
                        "Gemini API rate limit or quota reached. Please wait a moment and try again, "
                        "or switch to a lighter model (e.g., `gemini-3.1-flash-lite`)."
                    ) from exc
                if is_timeout:
                    logger.error("Gemini request timed out after %ds", self.timeout_seconds)
                    raise LLMTimeoutError(
                        f"Gemini API request timed out after {self.timeout_seconds}s. "
                        "Please try again or ask a more concise question."
                    ) from exc
                if any(tok in low for tok in ("api_key_invalid", "401", "403", "permission_denied", "unauthenticated")):
                    logger.error("Gemini authentication error: %s", err_str[:220])
                    raise LLMConfigError(
                        "Gemini API key appears invalid or lacks permission. Verify `api_key` in Streamlit Secrets."
                    ) from exc
                if isinstance(exc, LLMError):
                    raise
                logger.error("Gemini API error: %s", err_str[:240])
                raise LLMAPIError(f"Gemini API error: {err_str[:300]}") from exc

        raise LLMAPIError(f"Gemini API failed after retries: {_scrub_secret(str(last_err), self._api_key)[:300]}")
