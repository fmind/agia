"""Async Google GenAI adapter for Gemini Decision 1 (AI Studio + Vertex AI ADC)."""

from __future__ import annotations

import asyncio
import json
import os
import random
import time
from collections.abc import Mapping, Sequence
from typing import Any

import structlog
from google import genai

from agia.backend.base import UPSTREAM_SAFETY_CODES, calculate_input_cost_usd
from agia.config import ProviderConfig
from agia.exceptions import BackendUnavailableError, PolicyConfigError, UpstreamSafetyBlockError
from agia.models import DecisionAnswer, DecisionQuestion, DecisionResponse, UsageSummary

logger = structlog.get_logger(__name__)

_RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({408, 429, 500, 502, 503, 504})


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


def _match_upstream_safety_code(exc: BaseException, status_code: int | None) -> tuple[str | None, str | None]:
    """Inspect an upstream exception for Decisions API HTTP 400 safety block codes."""
    if status_code not in (400, None):
        return None, None

    body = _extract_error_body(exc)
    parsed: Any = body
    if isinstance(body, str):
        try:
            parsed = json.loads(body)
        except ValueError:
            parsed = body

    candidates = _walk_strings(parsed)
    for text in candidates:
        normalized = text.strip().lower()
        if normalized in UPSTREAM_SAFETY_CODES:
            return normalized, None
    for text in candidates:
        lowered = text.lower()
        for code in UPSTREAM_SAFETY_CODES:
            if code in lowered:
                return code, None
    return None, None


def _is_retryable_exception(exc: BaseException, status_code: int | None) -> bool:
    if status_code in _RETRYABLE_STATUS_CODES:
        return True
    if isinstance(exc, TimeoutError | ConnectionError | OSError):
        return True
    exc_name = type(exc).__name__.lower()
    return any(token in exc_name for token in ("timeout", "transport", "connect", "network", "remoteprotocol"))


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


def _parse_answers(raw_answers: Mapping[str, Any] | None) -> dict[str, DecisionAnswer]:
    parsed: dict[str, DecisionAnswer] = {}
    if not raw_answers:
        return parsed
    for key, ans in raw_answers.items():
        ans_type = getattr(ans, "type", None)
        if ans_type is None and isinstance(ans, Mapping):
            ans_type = ans.get("type")
        if ans_type not in ("noul", "choice", "score"):
            continue
        confidence = float(ans["confidence"] if isinstance(ans, Mapping) else getattr(ans, "confidence", 0.0))
        if ans_type == "noul":
            noul_val = float(ans["noul"] if isinstance(ans, Mapping) else getattr(ans, "noul", 0.0))
            parsed[key] = DecisionAnswer(type="noul", confidence=confidence, noul=noul_val)
        elif ans_type == "choice":
            choice_val = str(ans["choice"] if isinstance(ans, Mapping) else getattr(ans, "choice", ""))
            probs = dict(
                ans.get("probabilities", {})
                if isinstance(ans, Mapping)
                else (getattr(ans, "probabilities", None) or {})
            )
            parsed[key] = DecisionAnswer(
                type="choice",
                confidence=confidence,
                choice=choice_val,
                probabilities={str(k): float(v) for k, v in probs.items()},
            )
        else:
            score_val = float(ans["score"] if isinstance(ans, Mapping) else getattr(ans, "score", 0.0))
            probs = dict(
                ans.get("probabilities", {})
                if isinstance(ans, Mapping)
                else (getattr(ans, "probabilities", None) or {})
            )
            legend = dict(ans.get("legend", {}) if isinstance(ans, Mapping) else (getattr(ans, "legend", None) or {}))
            parsed[key] = DecisionAnswer(
                type="score",
                confidence=confidence,
                score=score_val,
                probabilities={str(k): float(v) for k, v in probs.items()},
                legend={str(k): str(v) for k, v in legend.items()},
            )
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

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client

        api_version = self._config.resolved_api_version
        if self._config.provider == "vertex":
            project = self._config.project or os.environ.get("GOOGLE_CLOUD_PROJECT")
            if not project:
                msg = "Vertex AI provider requires ProviderConfig.project or GOOGLE_CLOUD_PROJECT"
                raise PolicyConfigError(msg)
            self._client = genai.Client(
                enterprise=True,
                project=project,
                location=self._config.location,
                http_options={"api_version": api_version},
            )
        else:
            api_key = (
                self._config.api_key.get_secret_value()
                if self._config.api_key is not None
                else os.environ.get("GEMINI_API_KEY")
            )
            if not api_key:
                msg = "AI Studio provider requires ProviderConfig.api_key or GEMINI_API_KEY"
                raise PolicyConfigError(msg)
            self._client = genai.Client(
                enterprise=False,
                api_key=api_key,
                http_options={"api_version": api_version},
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

        last_exc: BaseException | None = None
        last_status: int | None = None
        for attempt in range(max_attempts):
            try:
                raw_response = await asyncio.wait_for(
                    client.aio.decisions.create(
                        model=self._config.model,
                        input=list(input_blocks),
                        questions=wire_questions,
                    ),
                    timeout=effective_timeout,
                )
            except Exception as exc:
                status_code = _extract_status_code(exc)
                safety_code, safety_detail = _match_upstream_safety_code(exc, status_code)
                if safety_code is not None:
                    raise UpstreamSafetyBlockError(safety_code, detail=safety_detail) from exc

                last_exc = exc
                last_status = status_code
                retryable = _is_retryable_exception(exc, status_code)
                if not retryable or attempt + 1 >= max_attempts:
                    raise BackendUnavailableError(
                        f"Decision backend request failed (provider={self.provider_name}, status={status_code})",
                        status_code=status_code,
                        retryable=retryable,
                    ) from exc

                delay = _compute_backoff_seconds(
                    attempt,
                    self._config.retry_base_delay_seconds,
                    self._config.retry_max_delay_seconds,
                )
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
                block_reason = getattr(prompt_feedback, "block_reason", None)
                if block_reason is not None and str(block_reason).lower() in UPSTREAM_SAFETY_CODES:
                    block_msg = getattr(prompt_feedback, "block_reason_message", None)
                    raise UpstreamSafetyBlockError(
                        str(block_reason).lower(),
                        detail=str(block_msg) if block_msg is not None else None,
                    )

            latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
            answers = _parse_answers(getattr(raw_response, "answers", None))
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
        aio_client = getattr(self._client, "aio", None)
        aclose_fn = getattr(aio_client, "aclose", None)
        if callable(aclose_fn):
            await aclose_fn()
        self._client = None
