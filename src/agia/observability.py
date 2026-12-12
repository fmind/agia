"""Zero-payload structured JSON audit logging and opt-in OpenTelemetry helpers."""

from __future__ import annotations

import importlib
import sys
import threading
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from typing import Any, TextIO

import structlog

from agia.models import GuardResult

logger = structlog.get_logger("agia.audit")
_ALLOWED_METADATA_KEYS: frozenset[str] = frozenset({"harness", "hook_event", "tenant_id", "agent_id", "environment"})
_OTEL_INSTRUMENTS: dict[str, Any] | None = None
_OTEL_LOCK = threading.Lock()


def configure_logging(*, json_output: bool = True, stream: TextIO | None = None) -> None:
    """Configure structlog for deterministic zero-payload audit output on stderr by default."""
    processors: list[Any] = [
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        structlog.processors.add_log_level,
        structlog.processors.StackInfoRenderer(),
        structlog.processors.JSONRenderer() if json_output else structlog.dev.ConsoleRenderer(),
    ]
    structlog.configure(
        processors=processors,
        wrapper_class=structlog.BoundLogger,
        logger_factory=structlog.PrintLoggerFactory(file=stream if stream is not None else sys.stderr),
        cache_logger_on_first_use=False,
    )


def ensure_stderr_logging(*, json_output: bool = True) -> None:
    """Ensure structlog writes to stderr rather than stdout so CLI/MCP JSON streams stay clean."""
    if not structlog.is_configured():
        configure_logging(json_output=json_output, stream=sys.stderr)


def emit_audit_event(
    result: GuardResult,
    *,
    input_bytes: int,
    attachment_count: int,
    estimated_tokens: int,
    metadata: Mapping[str, str] | None = None,
) -> None:
    """Emit a zero-payload audit log entry for a completed guardrail evaluation.

    Never emits raw user prompts, tool arguments, tool outputs, attachment bytes, or API keys.
    """
    ensure_stderr_logging(json_output=True)
    flagged_checks = [check.check_id for check in result.checks if check.detected_verdict == "flag"]
    blocked_checks = [check.check_id for check in result.checks if check.detected_verdict == "block"]
    safe_meta = (
        {k: v[:128] for k, v in metadata.items() if k in _ALLOWED_METADATA_KEYS and isinstance(v, str)}
        if metadata
        else {}
    )

    logger.info(
        "agia.guard.evaluate",
        request_id=result.request_id,
        verdict=result.verdict,
        detected_verdict=result.detected_verdict,
        enforcement_mode=result.enforcement_mode,
        shadow=result.shadow,
        degraded=result.degraded,
        reason=result.reason,
        upstream_safety_code=result.upstream_safety_code,
        provider=result.provider,
        model=result.model,
        profile=result.profile,
        policy_digest=result.policy_digest,
        latency_ms=result.latency_ms,
        input_bytes=input_bytes,
        attachment_count=attachment_count,
        estimated_tokens=estimated_tokens,
        total_input_tokens=result.usage.total_input_tokens,
        estimated_cost_usd=result.usage.estimated_cost_usd,
        api_calls=result.usage.api_calls,
        check_count=len(result.checks),
        flagged_checks=flagged_checks,
        blocked_checks=blocked_checks,
        **safe_meta,
    )


@contextmanager
def start_guard_span(
    enabled: bool,
    *,
    request_id: str,
    profile: str,
    provider: str,
    model: str,
) -> Generator[Any]:
    """Start an opt-in OpenTelemetry span with zero-payload scalar attributes."""
    if not enabled:
        yield None
        return

    try:
        trace = importlib.import_module("opentelemetry.trace")
    except ImportError:
        yield None
        return

    tracer = trace.get_tracer("agia")
    with tracer.start_as_current_span("agia.evaluate") as span:
        span.set_attribute("agia.request_id", request_id)
        span.set_attribute("agia.profile", profile)
        span.set_attribute("agia.provider", provider)
        span.set_attribute("agia.model", model)
        yield span


def record_span_result(span: Any, result: GuardResult) -> None:
    """Attach safe scalar verdict and usage attributes to an active OpenTelemetry span."""
    if span is None:
        return
    span.set_attribute("agia.verdict", result.verdict)
    span.set_attribute("agia.detected_verdict", result.detected_verdict)
    span.set_attribute("agia.enforcement_mode", result.enforcement_mode)
    span.set_attribute("agia.shadow", result.shadow)
    span.set_attribute("agia.degraded", result.degraded)
    span.set_attribute("agia.latency_ms", result.latency_ms)
    span.set_attribute("agia.usage.input_tokens", result.usage.total_input_tokens)
    span.set_attribute("agia.usage.api_calls", result.usage.api_calls)
    if result.policy_digest is not None:
        span.set_attribute("agia.policy_digest", result.policy_digest)
    if result.upstream_safety_code is not None:
        span.set_attribute("agia.upstream_safety_code", result.upstream_safety_code)


def record_metrics(enabled: bool, result: GuardResult) -> None:
    """Emit standard opt-in OpenTelemetry counters and latency histogram with zero payload data."""
    global _OTEL_INSTRUMENTS  # noqa: PLW0603
    if not enabled:
        return
    try:
        metrics_mod = importlib.import_module("opentelemetry.metrics")
    except ImportError:
        return
    instruments = _OTEL_INSTRUMENTS
    if instruments is None:
        with _OTEL_LOCK:
            instruments = _OTEL_INSTRUMENTS
            if instruments is None:
                meter = metrics_mod.get_meter("agia")
                created: dict[str, Any] = {
                    "evaluations": meter.create_counter(
                        "agia.evaluations", unit="1", description="Total AGIA guardrail evaluations"
                    ),
                    "latency_ms": meter.create_histogram(
                        "agia.latency_ms", unit="ms", description="AGIA guardrail evaluation latency"
                    ),
                    "cost_usd": meter.create_counter(
                        "agia.estimated_cost_usd", unit="USD", description="Estimated AGIA Decisions API spend"
                    ),
                }
                _OTEL_INSTRUMENTS = created
                instruments = created
    attrs = {
        "agia.profile": result.profile,
        "agia.verdict": result.verdict,
        "agia.detected_verdict": result.detected_verdict,
        "agia.shadow": result.shadow,
        "agia.degraded": result.degraded,
    }
    instruments["evaluations"].add(1, attributes=attrs)
    instruments["latency_ms"].record(result.latency_ms, attributes=attrs)
    if result.usage.estimated_cost_usd > 0.0:
        instruments["cost_usd"].add(result.usage.estimated_cost_usd, attributes=attrs)
