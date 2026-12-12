"""Async Google GenAI adapter for Gemini Decision 1 (AI Studio + Vertex AI ADC)."""

from __future__ import annotations

import asyncio
import json
import math
import os
import random
import re
import time
from collections.abc import Collection, Mapping, Sequence
from typing import Any

import structlog
from google import genai
from google.genai.types import HttpOptions, HttpRetryOptions
from pydantic import ValidationError

from agia.backend.base import UPSTREAM_SAFETY_CODES, calculate_input_cost_usd
from agia.config import ProviderConfig
from agia.exceptions import BackendUnavailableError, PolicyConfigError, UpstreamSafetyBlockError
from agia.models import DecisionAnswer, DecisionQuestion, DecisionResponse, UsageSummary
from agia.observability import ensure_stderr_logging

logger = structlog.get_logger(__name__)

_RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({408, 429, 500, 502, 503, 504})
_NON_BLOCKING_REASONS: frozenset[str] = frozenset({"", "none", "unspecified", "block_reason_unspecified"})
_SAFETY_CODE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (code, re.compile(rf"(?<![a-z0-9_]){re.escape(code)}(?![a-z0-9_])"))
    for code in sorted(UPSTREAM_SAFETY_CODES, key=len, reverse=True)
)


def _extract_status_code(exc: BaseException) -> int | None:
    for attr in ("status_code", "code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int):
            return val
    raw_response = getattr(exc, "raw_response", None)
    if raw_response is not None:
        status = getattr(raw_response, "status_code", None)
        if isinstance(status, int):
            return status
    return None


def _extract_error_body(exc: BaseException) -> Any:
    for attr in ("response_json", "body", "details"):
        val = getattr(exc, attr, None)
        if val is not None:
            return val
    raw_response = getattr(exc, "raw_response", None)
    if raw_response is not None:
        text = getattr(raw_response, "text", None)
        if isinstance(text, str) and text:
            return text
    return str(exc)


def _walk_strings(payload: Any) -> list[str]:
    found: list[str] = []
    if isinstance(payload, str):
        found.append(payload)
    elif isinstance(payload, Mapping):
        for value in payload.values():
            found.extend(_walk_strings(value))
    elif isinstance(payload, list | tuple):
        for item in payload:
            found.extend(_walk_strings(item))
    return found


def _extract_structured_codes(payload: Any) -> list[str]:
    found: list[str] = []
    if isinstance(payload, Mapping):
        for key, value in payload.items():
            if key in ("code", "reason", "status", "block_reason", "finish_reason") and isinstance(value, str):
                found.append(value)
            else:
                found.extend(_extract_structured_codes(value))
    elif isinstance(payload, list | tuple):
        for item in payload:
            found.extend(_extract_structured_codes(item))
    return found


def _match_upstream_safety_code(exc: BaseException, status_code: int | None) -> str | None:
    """Inspect an upstream HTTP 400 exception for Decisions API safety block codes."""
    if status_code != 400:
        return None

    body = _extract_error_body(exc)
    parsed: Any = body
    if isinstance(body, str):
        try:
            parsed = json.loads(body)
        except ValueError:
            parsed = body

    for text in _extract_structured_codes(parsed):
        normalized = text.strip().lower()
        if normalized in UPSTREAM_SAFETY_CODES:
            return normalized

    for text in _walk_strings(parsed):
        lowered = text.lower()
        for code, pattern in _SAFETY_CODE_PATTERNS:
            if pattern.search(lowered):
                return code
    return None


def _is_retryable_exception(exc: BaseException, status_code: int | None) -> bool:
    if status_code in _RETRYABLE_STATUS_CODES:
        return True
    if isinstance(exc, TimeoutError | ConnectionError | OSError):
        return True
    exc_name = type(exc).__name__.lower()
    return any(token in exc_name for token in ("timeout", "transport", "connect", "network", "remoteprotocol"))


def _extract_retry_after_seconds(exc: BaseException) -> float | None:
    raw_response = getattr(exc, "raw_response", None)
    headers = getattr(raw_response, "headers", None) if raw_response is not None else getattr(exc, "headers", None)
    if not isinstance(headers, Mapping):
        return None
    for key, val in headers.items():
        if str(key).lower() == "retry-after":
            try:
                parsed = float(val)
                return parsed if math.isfinite(parsed) and parsed >= 0.0 else None
            except TypeError, ValueError:
                return None
    return None


def _compute_backoff_seconds(attempt: int, base: float, maximum: float) -> float:
    exp_delay = min(maximum, base * (2**attempt))
    if exp_delay <= 0.0:
        return 0.0
    # Full jitter in [0.5 * exp_delay, exp_delay] for bounded retry pacing.
    return exp_delay * (0.5 + 0.5 * random.SystemRandom().random())


def _parse_usage(raw_usage: Any) -> UsageSummary:
    if raw_usage is None:
        return UsageSummary(api_calls=1)
    total_input = int(getattr(raw_usage, "total_input_tokens", None) or 0)
    total_output = int(getattr(raw_usage, "total_output_tokens", None) or 0)
    total_tokens = int(getattr(raw_usage, "total_tokens", None) or (total_input + total_output))
    tokens_by_modality: dict[str, int] = {}
    modality_entries = getattr(raw_usage, "input_tokens_by_modality", None) or []
    for entry in modality_entries:
        modality = getattr(entry, "modality", None)
        tokens = getattr(entry, "tokens", None)
        if modality is not None and isinstance(tokens, int):
            tokens_by_modality[str(modality).lower()] = tokens
    return UsageSummary(
        total_input_tokens=total_input,
        total_output_tokens=total_output,
        total_tokens=total_tokens,
        tokens_by_modality=tokens_by_modality,
        estimated_cost_usd=calculate_input_cost_usd(total_input),
        api_calls=1,
    )


def _get_field(obj: Any, name: str, default: Any = None) -> Any:
    value = obj.get(name, default) if isinstance(obj, Mapping) else getattr(obj, name, default)
    return default if value is None else value


def _to_finite_float(raw: Any, *, field_name: str, minimum: float = 0.0, maximum: float | None = None) -> float:
    if isinstance(raw, bool) or not isinstance(raw, int | float | str):
        msg = f"Invalid float value for {field_name}: {raw!r}"
        raise TypeError(msg)
    val = float(raw)
    if not math.isfinite(val):
        msg = f"Non-finite float value for {field_name}: {raw!r}"
        raise ValueError(msg)
    if val < minimum:
        return minimum
    if maximum is not None and val > maximum:
        return maximum
    return val


def _parse_single_answer(key: str, ans: Any, *, required: bool = True) -> DecisionAnswer | None:
    ans_type = _get_field(ans, "type")
    if ans_type not in ("noul", "choice", "score"):
        if required:
            msg = f"Unsupported decision answer type for check {key!r}: {ans_type!r}"
            raise ValueError(msg)
        return None
    confidence = _to_finite_float(_get_field(ans, "confidence", 0.0), field_name="confidence", maximum=1.0)
    if ans_type == "noul":
        noul_raw = _get_field(ans, "noul")
        if noul_raw is None:
            msg = f"Missing noul probability for check {key!r}"
            raise ValueError(msg)
        return DecisionAnswer(
            type="noul",
            confidence=confidence,
            noul=_to_finite_float(noul_raw, field_name="noul", maximum=1.0),
        )
    if ans_type == "choice":
        choice_raw = _get_field(ans, "choice")
        if choice_raw is None:
            msg = f"Missing choice value for check {key!r}"
            raise ValueError(msg)
        probs = dict(_get_field(ans, "probabilities", {}))
        return DecisionAnswer(
            type="choice",
            confidence=confidence,
            choice=str(choice_raw),
            probabilities={
                str(k): _to_finite_float(v, field_name=f"probabilities[{k!r}]", maximum=1.0) for k, v in probs.items()
            },
        )
    score_raw = _get_field(ans, "score")
    if score_raw is None:
        msg = f"Missing score value for check {key!r}"
        raise ValueError(msg)
    probs = dict(_get_field(ans, "probabilities", {}))
    legend = dict(_get_field(ans, "legend", {}))
    return DecisionAnswer(
        type="score",
        confidence=confidence,
        score=_to_finite_float(score_raw, field_name="score"),
        probabilities={
            str(k): _to_finite_float(v, field_name=f"probabilities[{k!r}]", maximum=1.0) for k, v in probs.items()
        },
        legend={str(k): str(v) for k, v in legend.items()},
    )


def _parse_answers(
    raw_answers: Mapping[str, Any] | None,
    *,
    requested_keys: Collection[str] | None = None,
) -> dict[str, DecisionAnswer]:
    parsed: dict[str, DecisionAnswer] = {}
    if not raw_answers:
        return parsed
    try:
        for key, ans in raw_answers.items():
            is_required = requested_keys is None or key in requested_keys
            item = _parse_single_answer(key, ans, required=is_required)
            if item is not None:
                parsed[key] = item
    except (TypeError, ValueError, KeyError, ValidationError) as exc:
        raise BackendUnavailableError(
            f"Malformed decision response payload: {exc}",
            retryable=False,
        ) from exc
    return parsed


class GoogleGenAIDecisionBackend:
    """Async Gemini Decision 1 backend supporting AI Studio (`v1beta`) and Vertex AI (`v1beta1` ADC)."""

    def __init__(
        self,
        config: ProviderConfig,
        *,
        client: Any | None = None,
    ) -> None:
        self._config = config
        self.provider_name: str = config.provider
        self.model_name: str = config.model
        self._client: Any | None = client
        self._owns_client: bool = client is None

    def has_credentials(self) -> bool:
        """Return True if an injected client or required provider credentials are configured."""
        if self._client is not None:
            return True
        if self._config.provider == "vertex":
            return bool(self._config.project or os.environ.get("GOOGLE_CLOUD_PROJECT") or os.environ.get("GCP_PROJECT"))
        return bool(
            (self._config.api_key is not None and self._config.api_key.get_secret_value())
            or os.environ.get("GEMINI_API_KEY")
            or os.environ.get("GOOGLE_API_KEY")
        )

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client

        api_version = self._config.resolved_api_version
        # Disable internal SDK retries so AGIA owns the single bounded retry/deadline loop.
        http_options = HttpOptions(api_version=api_version, retry_options=HttpRetryOptions(attempts=1))
        if self._config.provider == "vertex":
            project = self._config.project or os.environ.get("GOOGLE_CLOUD_PROJECT") or os.environ.get("GCP_PROJECT")
            if not project:
                msg = "Vertex AI provider requires ProviderConfig.project or GOOGLE_CLOUD_PROJECT"
                raise PolicyConfigError(msg)
            self._client = genai.Client(
                enterprise=True,
                project=project,
                location=self._config.location,
                http_options=http_options,
            )
        else:
            api_key = (
                self._config.api_key.get_secret_value()
                if self._config.api_key is not None
                else (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))
            )
            if not api_key:
                msg = "AI Studio provider requires ProviderConfig.api_key or GEMINI_API_KEY"
                raise PolicyConfigError(msg)
            self._client = genai.Client(
                enterprise=False,
                api_key=api_key,
                http_options=http_options,
            )
        return self._client

    async def evaluate(
        self,
        *,
        input_blocks: Sequence[dict[str, Any]],
        questions: Mapping[str, DecisionQuestion],
        timeout_seconds: float | None = None,
    ) -> DecisionResponse:
        """Evaluate a batch of decision questions in one upstream `decisions.create` call."""
        client = self._get_client()
        wire_questions = {key: question.to_wire_dict() for key, question in questions.items()}
        effective_timeout = timeout_seconds if timeout_seconds is not None else self._config.timeout_seconds
        max_attempts = self._config.max_retries + 1
        started = time.perf_counter()
        deadline = time.monotonic() + effective_timeout

        last_exc: BaseException | None = None
        last_status: int | None = None
        for attempt in range(max_attempts):
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                raise BackendUnavailableError(
                    f"Decision backend deadline exceeded (provider={self.provider_name}, status={last_status})",
                    status_code=last_status or 408,
                    retryable=True,
                ) from last_exc
            try:
                raw_response = await asyncio.wait_for(
                    client.aio.decisions.create(
                        model=self._config.model,
                        input=list(input_blocks),
                        questions=wire_questions,
                    ),
                    timeout=remaining,
                )
            except Exception as exc:
                status_code = _extract_status_code(exc)
                safety_code = _match_upstream_safety_code(exc, status_code)
                if safety_code is not None:
                    raise UpstreamSafetyBlockError(safety_code) from exc

                last_exc = exc
                last_status = status_code
                retryable = _is_retryable_exception(exc, status_code)
                remaining_after = deadline - time.monotonic()
                if not retryable or attempt + 1 >= max_attempts or remaining_after <= 0.0:
                    raise BackendUnavailableError(
                        f"Decision backend request failed (provider={self.provider_name}, status={status_code})",
                        status_code=status_code,
                        retryable=retryable,
                    ) from exc

                retry_after = _extract_retry_after_seconds(exc)
                backoff = _compute_backoff_seconds(
                    attempt,
                    self._config.retry_base_delay_seconds,
                    self._config.retry_max_delay_seconds,
                )
                delay = max(backoff, retry_after or 0.0)
                if delay >= remaining_after:
                    raise BackendUnavailableError(
                        f"Decision backend retry backoff ({delay:.2f}s) exceeds remaining deadline "
                        f"({remaining_after:.2f}s; provider={self.provider_name}, status={status_code})",
                        status_code=status_code,
                        retryable=True,
                    ) from exc
                ensure_stderr_logging(json_output=True)
                logger.warning(
                    "agia.backend.retry",
                    provider=self.provider_name,
                    model=self.model_name,
                    attempt=attempt + 1,
                    max_attempts=max_attempts,
                    status_code=status_code,
                    delay_seconds=round(delay, 3),
                )
                await asyncio.sleep(delay)
                continue

            prompt_feedback = getattr(raw_response, "prompt_feedback", None)
            if prompt_feedback is not None:
                raw_reason = getattr(prompt_feedback, "block_reason", None)
                if raw_reason is not None:
                    normalized_reason = str(getattr(raw_reason, "value", raw_reason)).strip().lower()
                    if normalized_reason not in _NON_BLOCKING_REASONS:
                        block_msg = getattr(prompt_feedback, "block_reason_message", None)
                        raise UpstreamSafetyBlockError(
                            normalized_reason,
                            detail=str(block_msg) if block_msg is not None else None,
                        )

            latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
            answers = _parse_answers(getattr(raw_response, "answers", None), requested_keys=questions.keys())
            usage = _parse_usage(getattr(raw_response, "usage", None))
            return DecisionResponse(
                answers=answers,
                usage=usage,
                latency_ms=latency_ms,
                model=self.model_name,
                provider=self.provider_name,
            )

        raise BackendUnavailableError(
            f"Decision backend request exhausted retries (provider={self.provider_name}, status={last_status})",
            status_code=last_status,
            retryable=True,
        ) from last_exc

    async def aclose(self) -> None:
        """Close the underlying async SDK client if owned by this backend."""
        if not self._owns_client or self._client is None:
            return
        client = self._client
        try:
            aio_client = getattr(client, "aio", None)
            aclose_fn = getattr(aio_client, "aclose", None)
            if callable(aclose_fn):
                await aclose_fn()
        finally:
            self._client = None
