"""OpenTelemetry + OpenInference span tracing for Kestrel (PRD FR-6.1).

Exports OTLP spans to a localhost Arize Phoenix instance when the optional
observability extras (``opentelemetry-sdk`` and the OTLP HTTP exporter) are
installed and tracing is enabled. When the SDK, exporter, or Phoenix server is
absent, tracing degrades gracefully: spans are still created with the
OpenTelemetry API and recorded into an in-memory recorder for deterministic
unit-test verification. Non-loopback OTLP endpoints are rejected to preserve
the local-only telemetry guarantee (PRD Section 8.3).
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from typing import Any, Literal
from urllib.parse import urlparse

from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode

from daemon.config import ObservabilityConfig

logger = logging.getLogger(__name__)

PIPELINE_STAGES: tuple[str, ...] = (
    "ingest.parse",
    "ingest.embed",
    "retrieve.bm25",
    "retrieve.vector",
    "retrieve.rerank",
    "retrieve.graph",
    "route.uncertainty",
    "privacy.pseudonymize",
    "llm.generate",
)

# OpenInference semantic convention attribute keys.
SPAN_KIND = "openinference.span.kind"
LLM_MODEL_NAME = "llm.model_name"
LLM_TOKEN_COUNT_PROMPT = "llm.token_count.prompt"
LLM_TOKEN_COUNT_COMPLETION = "llm.token_count.completion"
KESTREL_ROUTE_TARGET = "kestrel.route_target"
KESTREL_PRIVACY_MODE = "kestrel.privacy_mode"
KESTREL_UNCERTAINTY_SCORE = "kestrel.uncertainty_score"
KESTREL_CACHE_HIT = "kestrel.cache_hit"
KESTREL_LATENCY_MS = "kestrel.latency_ms"

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

# Fallback (trace_id, span_id) stack used when no real OTel tracer provider is
# active, so nested spans still share a trace ID and parent/child linkage.
_fallback_context: ContextVar[tuple[str, str] | None] = ContextVar(
    "kestrel_fallback_span_context", default=None
)


@dataclass(frozen=True)
class RecordedSpan:
    """Immutable snapshot of a completed span for deterministic inspection."""

    name: str
    trace_id: str
    span_id: str
    parent_span_id: str | None
    attributes: dict[str, Any] = field(default_factory=dict)
    duration_ms: float = 0.0
    status: Literal["ok", "error"] = "ok"


class InMemorySpanRecorder:
    """Thread-safe recorder of completed spans."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._spans: list[RecordedSpan] = []

    def record(self, span: RecordedSpan) -> None:
        """Append a completed span."""
        with self._lock:
            self._spans.append(span)

    @property
    def spans(self) -> list[RecordedSpan]:
        """Return a snapshot of all recorded spans in completion order."""
        with self._lock:
            return list(self._spans)

    def clear(self) -> None:
        """Remove all recorded spans."""
        with self._lock:
            self._spans.clear()

    def stage_names(self) -> list[str]:
        """Return recorded span names in completion order."""
        with self._lock:
            return [span.name for span in self._spans]


def _is_loopback_endpoint(endpoint: str) -> bool:
    parsed = urlparse(endpoint)
    host = parsed.hostname
    if host is None:
        return False
    return host.lower() in _LOOPBACK_HOSTS


def _set_otel_attributes(span: Any, attributes: dict[str, Any]) -> None:
    for key, value in attributes.items():
        if value is None:
            continue
        if isinstance(value, (str, bool, int, float)):
            safe_value: Any = value
        elif isinstance(value, (list, tuple)):
            safe_value = [
                item if isinstance(item, (str, bool, int, float)) else str(item)
                for item in value
            ]
        else:
            safe_value = str(value)
        try:
            span.set_attribute(key, safe_value)
        except Exception:  # pragma: no cover - defensive against exporter quirks
            logger.debug("Failed to set span attribute %s", key, exc_info=True)


class KestrelTracer:
    """Span factory coordinating OTel export and in-memory recording."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        otlp_endpoint: str = "http://127.0.0.1:6006/v1/traces",
        service_name: str = "kestrel-ke",
        recorder: InMemorySpanRecorder | None = None,
    ) -> None:
        self.enabled = enabled
        self.otlp_endpoint = otlp_endpoint
        self.service_name = service_name
        self.recorder = recorder
        self._provider: Any = None
        self._export_enabled = False

        self._tracer: Any = trace.get_tracer(service_name)

        if enabled:
            if not _is_loopback_endpoint(otlp_endpoint):
                logger.warning(
                    "Refusing to export telemetry to non-loopback OTLP endpoint %r; "
                    "Kestrel only exports traces to localhost (PRD Section 8.3).",
                    otlp_endpoint,
                )
            else:
                self._configure_otel()

    def _configure_otel(self) -> None:
        """Attach an OTLP exporter when the optional SDK is available."""
        try:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
                OTLPSpanExporter,
            )
            from opentelemetry.sdk.resources import Resource
            from opentelemetry.sdk.trace import TracerProvider
            from opentelemetry.sdk.trace.export import BatchSpanProcessor
        except Exception:
            # Observability extras are optional; degrade to API-only spans.
            logger.debug("OpenTelemetry SDK/OTLP exporter unavailable; tracing is local-only.")
            return

        try:
            provider = TracerProvider(
                resource=Resource.create({"service.name": self.service_name})
            )
            exporter = OTLPSpanExporter(endpoint=self.otlp_endpoint)
            provider.add_span_processor(BatchSpanProcessor(exporter))
            trace.set_tracer_provider(provider)
            self._provider = provider
            self._export_enabled = True
            self._tracer = trace.get_tracer(self.service_name)
        except Exception:
            logger.warning("Failed to configure OpenTelemetry OTLP exporter.", exc_info=True)

    def shutdown(self) -> None:
        """Flush and shut down the tracer provider if one was created."""
        if self._provider is not None:
            try:
                self._provider.shutdown()
            except Exception:  # pragma: no cover - defensive cleanup
                logger.debug("Failed to shut down tracer provider.", exc_info=True)
            self._provider = None
            self._export_enabled = False

    def current_trace_id(self) -> str:
        """Return the active OTel trace ID hex, or a generated UUID hex fallback."""
        span_context = trace.get_current_span().get_span_context()
        if span_context.is_valid and span_context.trace_id != 0:
            return format(span_context.trace_id, "032x")
        fallback = _fallback_context.get()
        if fallback is not None:
            return fallback[0]
        return uuid.uuid4().hex

    @contextmanager
    def span(
        self,
        name: str,
        *,
        kind: str = "CHAIN",
        attributes: dict[str, Any] | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Start a span, yield mutable attributes, and record on exit."""
        span_attrs: dict[str, Any] = {SPAN_KIND: kind}
        if attributes:
            span_attrs.update(attributes)

        start = time.perf_counter()
        status: Literal["ok", "error"] = "ok"

        # Capture parent and determine fallback context before starting.
        parent_otel = trace.get_current_span().get_span_context()
        parent_span_id: str | None = None
        if parent_otel.is_valid and parent_otel.span_id != 0:
            parent_span_id = format(parent_otel.span_id, "016x")
        fallback = _fallback_context.get()
        if parent_span_id is None and fallback is not None:
            parent_span_id = fallback[1]

        fallback_token: Token[tuple[str, str] | None] | None = None
        otel_span: Any = None
        try:
            with self._tracer.start_as_current_span(name) as otel_span:
                _set_otel_attributes(otel_span, span_attrs)

                otel_ctx = otel_span.get_span_context()
                if otel_ctx.is_valid and otel_ctx.trace_id != 0:
                    trace_id = format(otel_ctx.trace_id, "032x")
                    span_id = format(otel_ctx.span_id, "016x")
                else:
                    trace_id = fallback[0] if fallback is not None else uuid.uuid4().hex
                    span_id = uuid.uuid4().hex[:16]
                    fallback_token = _fallback_context.set((trace_id, span_id))

                try:
                    yield span_attrs
                except BaseException as exc:
                    status = "error"
                    try:
                        otel_span.set_status(Status(StatusCode.ERROR, str(exc)))
                        otel_span.record_exception(exc)
                    except Exception:  # pragma: no cover - defensive
                        logger.debug("Failed to mark span error.", exc_info=True)
                    raise
                finally:
                    _set_otel_attributes(otel_span, span_attrs)
                    duration_ms = (time.perf_counter() - start) * 1000.0
                    if self.recorder is not None:
                        self.recorder.record(
                            RecordedSpan(
                                name=name,
                                trace_id=trace_id,
                                span_id=span_id,
                                parent_span_id=parent_span_id,
                                attributes=dict(span_attrs),
                                duration_ms=duration_ms,
                                status=status,
                            )
                        )
                    if fallback_token is not None:
                        _fallback_context.reset(fallback_token)
                        fallback_token = None
        except BaseException:
            # Ensure fallback context is reset if entering the span failed.
            if fallback_token is not None:
                _fallback_context.reset(fallback_token)
            raise


_default_tracer: KestrelTracer | None = None


def configure_tracer(
    config: ObservabilityConfig,
    *,
    recorder: InMemorySpanRecorder | None = None,
) -> KestrelTracer:
    """Create and install the module-level tracer from observability config."""
    global _default_tracer
    tracer = KestrelTracer(
        enabled=config.otel_enabled,
        otlp_endpoint=config.otlp_endpoint,
        recorder=recorder,
    )
    _default_tracer = tracer
    return tracer


def get_tracer() -> KestrelTracer:
    """Return the configured module-level tracer, creating a default if needed."""
    global _default_tracer
    if _default_tracer is None:
        _default_tracer = KestrelTracer()
    return _default_tracer
