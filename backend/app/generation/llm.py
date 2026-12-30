"""Stage-specific LLM clients with process-wide, per-provider request limits."""

from __future__ import annotations

import threading
import time
from copy import copy
from typing import Any, Literal, Protocol, get_args

import httpx

from app.core.config import GROQ_GPT_OSS_20B, GROQ_GPT_OSS_120B, settings
from app.core.exceptions import LLMConfigError, LLMError, ProviderError
from app.core.json_utils import extract_json_object
from app.core.logging import get_logger
from app.generation.rate_limit import EvaluationCooldown, ProviderLimiter, parse_retry_delay_seconds

logger = get_logger(__name__)

Stage = Literal["relevance", "rewriting", "generation", "verification", "ragas"]

_REQUEST_TIMEOUT_SECONDS = 60.0
_GROQ_DEFAULT_BASE_URL = "https://api.groq.com/openai/v1"
_GPT_OSS_MAX_COMPLETION_TOKENS = 65_536
_OPENAI_DEFAULT_BASE_URL = "https://api.openai.com/v1"
_OLLAMA_DEFAULT_BASE_URL = "http://localhost:11434/v1"
_ANTHROPIC_BASE_URL = "https://api.anthropic.com"
_GEMINI_DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"


class LLMClient(Protocol):
    """Generates a completion for a single prompt."""

    def complete(self, prompt: str, *, max_tokens: int = 512) -> str:
        """Return the text completion for ``prompt``. Raises ``LLMError``."""
        ...


# Tests inject one fake for every stage. Production never replaces a global
# client during an evaluation. Only the provider's scheduler needs shared state.
_client: LLMClient | None = None
_limiters: dict[str, ProviderLimiter] = {}
_lock = threading.Lock()


def _limiter(provider: str) -> ProviderLimiter:
    with _lock:
        if provider not in _limiters:
            _limiters[provider] = ProviderLimiter(
                max_concurrency=settings.llm_max_concurrency,
                min_interval_seconds=settings.llm_request_delay_seconds,
                max_retries=settings.llm_max_retries,
                base_delay_seconds=settings.llm_retry_base_delay_seconds,
                max_delay_seconds=settings.llm_retry_max_delay_seconds,
            )
        return _limiters[provider]


def _http_error(provider: str, exc: httpx.HTTPStatusError, api_key: str) -> ProviderError:
    response = exc.response
    status = response.status_code
    try:
        error = response.json().get("error", {})
        if not isinstance(error, dict):
            error = {}
    except (ValueError, AttributeError):
        error = {}
    # Don't echo provider errors containing prompts, completions or credentials.
    message = f"{provider} API error (HTTP {status})"
    if provider == "gemini" and status == 401:
        message += f" {error.get('status', '')}: {error.get('message', '')}"
        if api_key:
            message = message.replace(api_key, "[redacted]")
    unavailable = error.get("code") in ("model_decommissioned", "model_not_found")
    if unavailable:
        message += " Model unavailable. Check configured model IDs and account access."
    return ProviderError(
        message,
        transient=status in (408, 429, 500, 502, 503, 504),
        unavailable=unavailable,
        retry_after=parse_retry_delay_seconds(
            str(error.get("message", "")), retry_after_header=response.headers.get("Retry-After"),
        ),
    )


class _HTTPClient:
    """The configured provider owns the retry loop, including transport failures."""

    def __init__(
        self, *, model: str, api_key: str, base_url: str, provider: str,
        structured: bool = False, limiter: ProviderLimiter | None = None,
        retry_cap: int = 5,
    ) -> None:
        self.model = model
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.provider = provider
        self.structured = structured
        self.limiter = limiter
        self.retry_cap = retry_cap

    def _post(
        self, path: str, payload: dict[str, Any], headers: dict[str, str],
        *, read_timeout: float = _REQUEST_TIMEOUT_SECONDS,
    ) -> Any:
        timeout = httpx.Timeout(_REQUEST_TIMEOUT_SECONDS, read=read_timeout)

        def send() -> httpx.Response:
            try:
                response = httpx.post(
                    self.base_url + path, json=payload, headers=headers, timeout=timeout,
                )
                response.raise_for_status()
                return response
            except httpx.HTTPStatusError as exc:
                raise _http_error(self.provider, exc, self.api_key) from exc
            except httpx.HTTPError as exc:
                raise ProviderError(
                    f"{self.provider} request failed ({type(exc).__name__}).",
                    transient=isinstance(exc, (httpx.TimeoutException, httpx.NetworkError,
                                               httpx.RemoteProtocolError)),
                ) from exc

        if self.limiter is not None:
            response = self.limiter.run(send, retry_cap=self.retry_cap)
        else:
            # Preserve the original standalone Gemini adapter contract for
            # direct callers outside the configured application factory.
            try:
                response = send()
            except ProviderError as exc:
                cause = exc.__cause__
                if self.provider != "gemini" or exc.retry_after is not None:
                    raise
                if isinstance(cause, (httpx.RemoteProtocolError, httpx.ReadTimeout)):
                    time.sleep(0.25)
                elif isinstance(cause, httpx.HTTPStatusError) and cause.response.status_code == 503:
                    time.sleep(1.0)
                else:
                    raise
                try:
                    response = send()
                except ProviderError as retry:
                    raise LLMError(f"{retry} Failed after one retry.") from retry.__cause__
        try:
            return response.json()
        except ValueError as exc:
            raise LLMError("Invalid provider response JSON.") from exc

    def _text(self, text: str) -> str:
        if not text.strip():
            raise LLMError("LLM returned no usable text.")
        if self.structured and extract_json_object(text) is None:
            raise LLMError("LLM returned an invalid JSON object.")
        return text.strip()


class OpenAICompatibleClient(_HTTPClient):
    """OpenAI chat completions, including Groq and Ollama."""

    def __init__(self, *, model: str, api_key: str, base_url: str,
                 provider: str = "openai", **kwargs: Any) -> None:
        super().__init__(model=model, api_key=api_key, base_url=base_url,
                         provider=provider, **kwargs)

    def complete(self, prompt: str, *, max_tokens: int = 512) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_completion_tokens" if self.provider == "groq" else "max_tokens": max_tokens,
        }
        if self.provider == "groq" and self.model in (GROQ_GPT_OSS_20B, GROQ_GPT_OSS_120B):
            if not 1 <= max_tokens <= _GPT_OSS_MAX_COMPLETION_TOKENS:
                raise LLMConfigError(
                    f"Groq GPT-OSS max_completion_tokens must be between 1 and {_GPT_OSS_MAX_COMPLETION_TOKENS}."
                )
            # Reasoning shares the completion budget. GPT-OSS does not accept reasoning_format.
            payload.update(reasoning_effort="low", include_reasoning=False)
        if self.structured:
            payload["response_format"] = {"type": "json_object"}
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        data = self._post("/chat/completions", payload, headers)
        try:
            choice = data["choices"][0]
            if choice.get("finish_reason") == "length":
                raise LLMError("LLM reached the output token limit.")
            return self._text(choice["message"]["content"])
        except (KeyError, IndexError, TypeError, AttributeError) as exc:
            raise LLMError("Unexpected LLM response shape.") from exc


class AnthropicClient(_HTTPClient):
    """Client for the Anthropic Messages API."""

    def __init__(self, *, model: str, api_key: str, limiter: ProviderLimiter | None = None) -> None:
        super().__init__(model=model, api_key=api_key, base_url=_ANTHROPIC_BASE_URL,
                         provider="anthropic", limiter=limiter)

    def complete(self, prompt: str, *, max_tokens: int = 512) -> str:
        payload = {
            "model": self.model,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        headers = {
            "Content-Type": "application/json",
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
        }
        data = self._post("/v1/messages", payload, headers)
        try:
            return self._text(data["content"][0]["text"])
        except (KeyError, IndexError, TypeError, AttributeError) as exc:
            raise LLMError("Unexpected LLM response shape.") from exc


class GeminiClient(_HTTPClient):
    """Gemini generateContent, with header-only authentication."""

    def __init__(self, *, model: str, api_key: str, base_url: str, **kwargs: Any) -> None:
        super().__init__(model=model, api_key=api_key, base_url=base_url,
                         provider="gemini", **kwargs)

    def complete(self, prompt: str, *, max_tokens: int = 512) -> str:
        config: dict[str, Any] = {"maxOutputTokens": max_tokens}
        if self.structured:
            config["responseMimeType"] = "application/json"
        payload = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": config,
        }
        data = self._post(
            f"/models/{self.model}:generateContent", payload,
            {"Content-Type": "application/json", "x-goog-api-key": self.api_key},
            read_timeout=settings.gemini_read_timeout_seconds,
        )
        try:
            candidate = data["candidates"][0]
            if candidate.get("finishReason") == "MAX_TOKENS":
                raise LLMError("Gemini reached the output token limit before completing its response.")
            parts = candidate["content"]["parts"]
            # A JSON verdict or rewrite may span several visible text parts.
            return self._text("".join(
                part["text"] for part in parts
                if isinstance(part, dict) and "text" in part and not part.get("thought")
            ))
        except (KeyError, IndexError, TypeError, AttributeError) as exc:
            raise LLMError("Unexpected LLM response shape from Gemini.") from exc


class _FallbackClient:
    def __init__(self, primary: LLMClient, fallback: LLMClient) -> None:
        self.primary = primary
        self.fallback = fallback

    def complete(self, prompt: str, *, max_tokens: int = 512) -> str:
        fallback = self.fallback
        try:
            return self.primary.complete(prompt, max_tokens=max_tokens)
        except ProviderError as exc:
            if not (exc.transient or exc.unavailable):
                raise
            if isinstance(exc, EvaluationCooldown) and isinstance(fallback, GeminiClient):
                # Keep the shared provider limiter. The unused allowance is
                # local to this completion, even when callers share a client.
                fallback = copy(fallback)
                fallback.retry_cap = exc.remaining_retries
            logger.warning("llm failover primary=groq fallback=gemini")
        return fallback.complete(prompt, max_tokens=max_tokens)


def configured_models() -> dict[str, str]:
    provider = settings.llm_provider.strip().lower()
    if provider == "groq":
        return {stage: getattr(settings, f"groq_{stage}_model").strip() for stage in get_args(Stage)}
    model = settings.llm_model
    if provider == "gemini":
        model = settings.gemini_model or model
    return dict.fromkeys(get_args(Stage), model.strip())


def _gemini(stage: Stage, *, fallback: bool) -> GeminiClient:
    # The primary provider's key, model and URL must never leak into fallback.
    key = settings.gemini_api_key or ("" if fallback else settings.llm_api_key)
    model = settings.gemini_model or ("" if fallback else settings.llm_model)
    if not key.strip() or not model.strip():
        raise LLMConfigError("GEMINI_API_KEY and GEMINI_MODEL are required for Gemini.")
    return GeminiClient(
        model=model.strip(), api_key=key.strip(), structured=stage != "generation",
        base_url=(_GEMINI_DEFAULT_BASE_URL if fallback else settings.llm_base_url or _GEMINI_DEFAULT_BASE_URL),
        limiter=_limiter("gemini"), retry_cap=0 if fallback else 5,
    )


def _build_client_from_settings(stage: Stage = "generation") -> LLMClient:
    provider = settings.llm_provider.strip().lower()
    fallback = settings.llm_fallback_provider.strip().lower()
    if fallback and (provider != "groq" or fallback != "gemini"):
        raise LLMConfigError("Only Groq with LLM_FALLBACK_PROVIDER=gemini is supported.")
    if provider == "gemini":
        return _gemini(stage, fallback=False)
    model = configured_models()[stage]
    if provider == "groq":
        if not settings.groq_api_key.strip():
            raise LLMConfigError("GROQ_API_KEY is required for Groq.")
        if not model:
            raise LLMConfigError(f"GROQ_{stage.upper()}_MODEL is required for Groq.")
        primary = OpenAICompatibleClient(
            model=model, api_key=settings.groq_api_key.strip(), provider="groq",
            base_url=settings.llm_base_url or _GROQ_DEFAULT_BASE_URL,
            structured=stage != "generation", limiter=_limiter("groq"),
            # Reserve the sixth and final HTTP attempt for optional failover.
            retry_cap=4 if fallback else 5,
        )
        if fallback:
            return _FallbackClient(primary, _gemini(stage, fallback=True))
        return primary
    if provider not in ("openai", "ollama", "anthropic"):
        raise LLMConfigError("Unsupported or missing LLM_PROVIDER.")
    if not model:
        raise LLMConfigError(f"LLM_MODEL is required for provider '{provider}'")
    if provider != "ollama" and not settings.llm_api_key:
        raise LLMConfigError(f"LLM_API_KEY is required for provider '{provider}'")
    if provider == "anthropic":
        return AnthropicClient(model=model, api_key=settings.llm_api_key, limiter=_limiter(provider))
    return OpenAICompatibleClient(
        model=model, api_key="" if provider == "ollama" else settings.llm_api_key,
        base_url=settings.llm_base_url or (
            _OLLAMA_DEFAULT_BASE_URL if provider == "ollama" else _OPENAI_DEFAULT_BASE_URL
        ),
        provider=provider, limiter=_limiter(provider),
    )


def get_llm_client(stage: Stage = "generation") -> LLMClient:
    """Resolve a stage without modifying any other request's provider or model."""
    return _client if _client is not None else _build_client_from_settings(stage)
