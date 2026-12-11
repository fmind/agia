"""Zero-payload structured JSON audit logging and opt-in OpenTelemetry helpers."""

from __future__ import annotations

import importlib
from collections.abc import Generator
from contextlib import contextmanager
from typing import Any

import structlog

from agia.models import GuardResult

logger = structlog.get_logger("agia.audit")


def configure_logging(*, json_output: bool = True) -> None:
    """Configure structlog for deterministic zero-payload audit output."""
    processors: list[Any] = [
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        structlog.processors.add_log_level,
        structlog.processors.StackInfoRenderer(),
        structlog.processors.JSONRenderer() if json_output else structlog.dev.ConsoleRenderer(),
    ]
    structlog.configure(
        processors=processors,
        wrapper_class=structlog.BoundLogger,
        cache_logger_on_first_use=True,
    )


def emit_audit_event(
    result: GuardResult,
    *,
    input_bytes: int,
    attachment_count: int,
    estimated_tokens: int,
) -> None:
    """Emit a zero-payload audit log entry for a completed guardrail evaluation.

    Never emits raw user prompts, tool arguments, tool outputs, attachment bytes, or API keys.
    """
    flagged_checks = [check.check_id for check in result.checks if check.detected_verdict == "flag"]
    blocked_checks = [check.check_id for check in result.checks if check.detected_verdict == "block"]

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
    if result.upstream_safety_code is not None:
        span.set_attribute("agia.upstream_safety_code", result.upstream_safety_code)
