"""Unified local and cloud LLM clients with cost estimation and transient retries."""

from __future__ import annotations

import asyncio
import logging
import os
import random
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import httpx

from daemon.routing.privacy import LeakageGateAbortError, LocalOnlyEgressError

logger = logging.getLogger(__name__)

CloudAsyncCall = Callable[[str, str], Awaitable["LLMResponse | str"]]

_DEFAULT_CLOUD_PRICING_PER_M: tuple[float, float] = (3.0, 15.0)

# Ordered from most specific to least specific substring match.
_CLOUD_PRICING_TABLE: tuple[tuple[str, tuple[float, float]], ...] = (
    ("claude-opus", (15.0, 75.0)),
    ("claude-sonnet", (3.0, 15.0)),
    ("claude-haiku", (0.80, 4.0)),
    ("gpt-4o-mini", (0.15, 0.60)),
    ("gpt-4o", (2.50, 10.0)),
    ("gpt-4.1-mini", (0.40, 1.60)),
    ("gpt-4.1-nano", (0.10, 0.40)),
    ("gpt-4.1", (2.0, 8.0)),
    ("o3-mini", (1.10, 4.40)),
    ("o1-mini", (1.10, 4.40)),
    ("o1", (15.0, 60.0)),
    ("gemini-2.5-pro", (1.25, 10.0)),
    ("gemini-2.5-flash", (0.15, 0.60)),
    ("gemini-2.0-flash", (0.10, 0.40)),
    ("gemini-1.5-pro", (1.25, 5.0)),
    ("gemini-1.5-flash", (0.075, 0.30)),
)

_LOCAL_MODEL_PREFIXES: tuple[str, ...] = (
    "qwen",
    "llama",
    "mistral",
    "mixtral",
    "gemma",
    "phi",
    "deepseek",
    "codellama",
    "ollama",
    "local",
    "extractive",
)

_PROVIDER_API_KEY_ENV: dict[str, str] = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "gemini": "GEMINI_API_KEY",
}

_PROVIDER_DEFAULT_BASE_URLS: dict[str, str] = {
    "anthropic": "https://api.anthropic.com",
    "openai": "https://api.openai.com/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta",
}

_CITATION_HEADER_RE = re.compile(r"^\[([^\[\]\n]+)\]\s*$")
_NON_CITATION_TAGS: frozenset[str] = frozenset(
    {"SUPERSEDED", "NOTE", "INFO", "WARNING", "TODO", "CONTEXT"}
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


class LLMTransientError(RuntimeError):
    """Raised on transient LLM failures (HTTP 429, 5xx, timeout, network error)."""


@dataclass(frozen=True)
class LLMResponse:
    """Normalized response returned by local and cloud LLM clients."""

    text: str
    model_name: str
    tokens_in: int = 0
    tokens_out: int = 0
    est_cost_usd: float = 0.0
    ttft_ms: float | None = None


@runtime_checkable
class BaseLLMClient(Protocol):
    """Structural interface implemented by Kestrel LLM clients."""

    model_name: str

    async def generate(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        """Generate a response from system and user prompts."""
        ...


def estimate_cloud_cost_usd(model_name: str, tokens_in: int, tokens_out: int) -> float:
    """Estimate request cost in USD using a transparent per-million-token table.

    Returns ``0.0`` for local models (Ollama-style ``model:tag`` identifiers or
    known local model families). Unrecognized cloud models default to Sonnet-class
    pricing ($3/M input, $15/M output).
    """
    normalized = model_name.strip().lower()
    if ":" in normalized or normalized.startswith(_LOCAL_MODEL_PREFIXES):
        return 0.0

    in_tokens = max(0, int(tokens_in))
    out_tokens = max(0, int(tokens_out))

    in_price, out_price = _DEFAULT_CLOUD_PRICING_PER_M
    for prefix, pricing in _CLOUD_PRICING_TABLE:
        if prefix in normalized:
            in_price, out_price = pricing
            break

    return (in_tokens / 1_000_000.0) * in_price + (out_tokens / 1_000_000.0) * out_price


def _estimate_token_count(text: str) -> int:
    """Lightweight whitespace/length token estimate for offline fallback telemetry."""
    if not text:
        return 0
    return max(1, len(text) // 4)


def _summarize_snippet(text: str, max_chars: int = 240) -> str:
    """Extract the first 1-2 concise sentences from a context chunk."""
    collapsed = " ".join(text.split())
    if not collapsed:
        return ""
    sentences = _SENTENCE_SPLIT_RE.split(collapsed)
    snippet = " ".join(sentences[:2]).strip()
    if len(snippet) > max_chars:
        snippet = snippet[: max_chars - 3].rstrip() + "..."
    return snippet


def _extractive_fallback_summary(user_prompt: str) -> str:
    """Build a grounded extractive summary with exact citations from prompt context."""
    context_section = user_prompt
    for marker in ("\nContext:\n", "Context:\n"):
        if marker in user_prompt:
            context_section = user_prompt.split(marker, 1)[1]
            break

    blocks: list[tuple[str | None, list[str]]] = []
    current_citation: str | None = None
    current_lines: list[str] = []

    for raw_line in context_section.splitlines():
        stripped = raw_line.strip()
        match = _CITATION_HEADER_RE.match(stripped)
        if match:
            tag = match.group(1).strip()
            if tag.upper() not in _NON_CITATION_TAGS:
                if current_citation is not None or current_lines:
                    blocks.append((current_citation, current_lines))
                current_citation = tag
                current_lines = []
                continue
        if stripped:
            current_lines.append(stripped)

    if current_citation is not None or current_lines:
        blocks.append((current_citation, current_lines))

    bullets: list[str] = []
    for citation, lines in blocks[:6]:
        snippet = _summarize_snippet(" ".join(lines))
        if not snippet:
            continue
        if citation:
            bullets.append(f"- {snippet} [{citation}]")
        else:
            bullets.append(f"- {snippet}")

    if bullets:
        return "Offline extractive summary from local context:\n" + "\n".join(bullets)

    fallback_snippet = _summarize_snippet(context_section, max_chars=400)
    if fallback_snippet:
        return f"Offline extractive summary:\n- {fallback_snippet}"
    return "Offline extractive summary: no context blocks were available."


def _is_transient_status(status_code: int) -> bool:
    return status_code == 429 or 500 <= status_code < 600


class OpenAICompatibleLocalClient:
    """Client for local OpenAI-compatible servers (Ollama, llama.cpp, vLLM)."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434/v1",
        model_name: str = "qwen3:8b",
        *,
        timeout_s: float = 60.0,
        fallback_extractive: bool = True,
        temperature: float = 0.1,
        api_key: str | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.timeout_s = timeout_s
        self.fallback_extractive = fallback_extractive
        self.temperature = temperature
        self.api_key = api_key
        self._http_client = http_client

    def _build_extractive_response(
        self,
        system_prompt: str,
        user_prompt: str,
        elapsed_ms: float,
    ) -> LLMResponse:
        summary = _extractive_fallback_summary(user_prompt)
        return LLMResponse(
            text=summary,
            model_name=self.model_name,
            tokens_in=_estimate_token_count(system_prompt) + _estimate_token_count(user_prompt),
            tokens_out=_estimate_token_count(summary),
            est_cost_usd=0.0,
            ttft_ms=elapsed_ms,
        )

    async def _post_chat_completions(
        self,
        payload: dict[str, Any],
        headers: dict[str, str],
    ) -> httpx.Response:
        url = f"{self.base_url}/chat/completions"
        if self._http_client is not None:
            return await self._http_client.post(
                url,
                json=payload,
                headers=headers,
                timeout=self.timeout_s,
            )
        async with httpx.AsyncClient(timeout=self.timeout_s) as client:
            return await client.post(url, json=payload, headers=headers)

    async def generate(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        """Send a chat completion request to the local server with optional fallback."""
        start_ns = time.perf_counter_ns()
        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.temperature,
        }
        headers: dict[str, str] = {"content-type": "application/json"}
        if self.api_key:
            headers["authorization"] = f"Bearer {self.api_key}"

        try:
            response = await self._post_chat_completions(payload, headers)
        except (
            httpx.TimeoutException,
            httpx.ConnectError,
            httpx.NetworkError,
            httpx.TransportError,
        ) as exc:
            elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
            if self.fallback_extractive:
                logger.warning(
                    "Local LLM server unreachable at %s (%s); using extractive fallback",
                    self.base_url,
                    exc,
                )
                return self._build_extractive_response(system_prompt, user_prompt, elapsed_ms)
            raise LLMTransientError(f"Local LLM server error at {self.base_url}: {exc}") from exc

        elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0

        if _is_transient_status(response.status_code):
            if self.fallback_extractive:
                logger.warning(
                    "Local LLM server returned HTTP %s at %s; using extractive fallback",
                    response.status_code,
                    self.base_url,
                )
                return self._build_extractive_response(system_prompt, user_prompt, elapsed_ms)
            raise LLMTransientError(
                f"Local LLM server returned transient HTTP {response.status_code}: {response.text}"
            )

        if response.status_code >= 400:
            raise RuntimeError(
                f"Local LLM server returned HTTP {response.status_code}: {response.text}"
            )

        data = response.json()
        choices = data.get("choices") or []
        message = choices[0].get("message", {}) if choices else {}
        text = str(message.get("content", ""))
        usage = data.get("usage") or {}
        tokens_in = int(usage.get("prompt_tokens", 0) or 0)
        tokens_out = int(usage.get("completion_tokens", 0) or 0)

        return LLMResponse(
            text=text,
            model_name=str(data.get("model") or self.model_name),
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            est_cost_usd=0.0,
            ttft_ms=elapsed_ms,
        )


class CloudLLMClient:
    """Unified cloud LLM client supporting Anthropic, OpenAI, and Gemini.

    Supports an injected ``async_call`` hook for deterministic testing and
    applies retry-with-jitter strictly for transient failures (HTTP 429, 5xx,
    timeouts, network errors). Privacy and leakage exceptions are never retried.
    """

    def __init__(
        self,
        provider: str = "anthropic",
        model_name: str = "claude-sonnet-4-5",
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout_s: float = 60.0,
        max_tokens: int = 1024,
        max_retries: int = 2,
        base_backoff_s: float = 0.05,
        async_call: CloudAsyncCall | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        normalized_provider = provider.strip().lower()
        if normalized_provider not in _PROVIDER_API_KEY_ENV:
            supported = ", ".join(sorted(_PROVIDER_API_KEY_ENV))
            raise ValueError(
                f"Unsupported cloud provider {provider!r}; expected one of: {supported}"
            )
        if max_retries < 0:
            raise ValueError(f"max_retries must be >= 0, got {max_retries}")

        self.provider = normalized_provider
        self.model_name = model_name
        self._explicit_api_key = api_key
        self.base_url = (base_url or _PROVIDER_DEFAULT_BASE_URLS[normalized_provider]).rstrip("/")
        self.timeout_s = timeout_s
        self.max_tokens = max_tokens
        self.max_retries = max_retries
        self.base_backoff_s = max(0.0, base_backoff_s)
        self._async_call = async_call
        self._http_client = http_client

    def _resolve_api_key(self) -> str:
        if self._explicit_api_key:
            return self._explicit_api_key
        env_var = _PROVIDER_API_KEY_ENV[self.provider]
        api_key = os.environ.get(env_var, "").strip()
        if not api_key:
            raise RuntimeError(
                f"Missing API key environment variable {env_var!r} for provider {self.provider!r}"
            )
        return api_key

    async def _post_json(
        self,
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str],
    ) -> httpx.Response:
        if self._http_client is not None:
            return await self._http_client.post(
                url,
                json=payload,
                headers=headers,
                timeout=self.timeout_s,
            )
        async with httpx.AsyncClient(timeout=self.timeout_s) as client:
            return await client.post(url, json=payload, headers=headers)

    async def _call_anthropic(
        self,
        system_prompt: str,
        user_prompt: str,
        api_key: str,
    ) -> tuple[str, int, int]:
        url = f"{self.base_url}/v1/messages"
        headers = {
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        payload: dict[str, Any] = {
            "model": self.model_name,
            "max_tokens": self.max_tokens,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
        }
        response = await self._post_json(url, payload, headers)
        self._check_response_status(response)
        data = response.json()
        content_blocks = data.get("content") or []
        parts = [
            str(block.get("text", ""))
            for block in content_blocks
            if isinstance(block, dict) and block.get("type") == "text"
        ]
        usage = data.get("usage") or {}
        return (
            "".join(parts),
            int(usage.get("input_tokens", 0) or 0),
            int(usage.get("output_tokens", 0) or 0),
        )

    async def _call_openai(
        self,
        system_prompt: str,
        user_prompt: str,
        api_key: str,
    ) -> tuple[str, int, int]:
        url = f"{self.base_url}/chat/completions"
        headers = {
            "authorization": f"Bearer {api_key}",
            "content-type": "application/json",
        }
        payload: dict[str, Any] = {
            "model": self.model_name,
            "max_tokens": self.max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        response = await self._post_json(url, payload, headers)
        self._check_response_status(response)
        data = response.json()
        choices = data.get("choices") or []
        message = choices[0].get("message", {}) if choices else {}
        usage = data.get("usage") or {}
        return (
            str(message.get("content", "")),
            int(usage.get("prompt_tokens", 0) or 0),
            int(usage.get("completion_tokens", 0) or 0),
        )

    async def _call_gemini(
        self,
        system_prompt: str,
        user_prompt: str,
        api_key: str,
    ) -> tuple[str, int, int]:
        url = f"{self.base_url}/models/{self.model_name}:generateContent"
        headers = {
            "x-goog-api-key": api_key,
            "content-type": "application/json",
        }
        payload: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {"maxOutputTokens": self.max_tokens},
        }
        response = await self._post_json(url, payload, headers)
        self._check_response_status(response)
        data = response.json()
        candidates = data.get("candidates") or []
        parts: list[str] = []
        if candidates:
            content = candidates[0].get("content") or {}
            for part in content.get("parts") or []:
                if isinstance(part, dict) and "text" in part:
                    parts.append(str(part["text"]))
        usage = data.get("usageMetadata") or {}
        return (
            "".join(parts),
            int(usage.get("promptTokenCount", 0) or 0),
            int(usage.get("candidatesTokenCount", 0) or 0),
        )

    def _check_response_status(self, response: httpx.Response) -> None:
        if _is_transient_status(response.status_code):
            raise LLMTransientError(
                f"Cloud provider {self.provider!r} returned transient HTTP "
                f"{response.status_code}: {response.text}"
            )
        if response.status_code >= 400:
            raise RuntimeError(
                f"Cloud provider {self.provider!r} returned HTTP "
                f"{response.status_code}: {response.text}"
            )

    async def _invoke_once(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        start_ns = time.perf_counter_ns()
        if self._async_call is not None:
            result = await self._async_call(system_prompt, user_prompt)
            elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
            if isinstance(result, LLMResponse):
                if result.ttft_ms is not None:
                    return result
                return LLMResponse(
                    text=result.text,
                    model_name=result.model_name,
                    tokens_in=result.tokens_in,
                    tokens_out=result.tokens_out,
                    est_cost_usd=result.est_cost_usd,
                    ttft_ms=elapsed_ms,
                )
            text = str(result)
            tokens_in = _estimate_token_count(system_prompt) + _estimate_token_count(user_prompt)
            tokens_out = _estimate_token_count(text)
            return LLMResponse(
                text=text,
                model_name=self.model_name,
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                est_cost_usd=estimate_cloud_cost_usd(self.model_name, tokens_in, tokens_out),
                ttft_ms=elapsed_ms,
            )

        api_key = self._resolve_api_key()
        if self.provider == "anthropic":
            text, tokens_in, tokens_out = await self._call_anthropic(
                system_prompt,
                user_prompt,
                api_key,
            )
        elif self.provider == "openai":
            text, tokens_in, tokens_out = await self._call_openai(
                system_prompt,
                user_prompt,
                api_key,
            )
        else:
            text, tokens_in, tokens_out = await self._call_gemini(
                system_prompt,
                user_prompt,
                api_key,
            )

        elapsed_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
        return LLMResponse(
            text=text,
            model_name=self.model_name,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            est_cost_usd=estimate_cloud_cost_usd(self.model_name, tokens_in, tokens_out),
            ttft_ms=elapsed_ms,
        )

    async def generate(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        """Generate a cloud LLM response, retrying strictly on transient errors."""
        total_attempts = self.max_retries + 1
        last_error: BaseException | None = None

        for attempt in range(total_attempts):
            try:
                return await self._invoke_once(system_prompt, user_prompt)
            except (LocalOnlyEgressError, LeakageGateAbortError):
                raise
            except LLMTransientError as exc:
                last_error = exc
            except (httpx.TimeoutException, httpx.ConnectError, httpx.NetworkError) as exc:
                last_error = LLMTransientError(
                    f"Cloud provider {self.provider!r} network failure: {exc}"
                )
            except httpx.HTTPStatusError as exc:
                if _is_transient_status(exc.response.status_code):
                    last_error = LLMTransientError(
                        f"Cloud provider {self.provider!r} returned transient HTTP "
                        f"{exc.response.status_code}"
                    )
                else:
                    raise

            if attempt < self.max_retries:
                delay = self.base_backoff_s * (2**attempt) + random.uniform(
                    0.0,
                    self.base_backoff_s,
                )
                logger.warning(
                    "Transient cloud LLM failure on attempt %d/%d (%s); retrying in %.3fs",
                    attempt + 1,
                    total_attempts,
                    last_error,
                    delay,
                )
                await asyncio.sleep(delay)

        if isinstance(last_error, LLMTransientError):
            raise last_error
        raise LLMTransientError(
            f"Cloud provider {self.provider!r} failed after {total_attempts} attempts: {last_error}"
        )
