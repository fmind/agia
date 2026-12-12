"""Core AGIA guardrail engine (`AgiaGuardian`)."""

from __future__ import annotations

import asyncio
import threading
import time
import uuid
from collections.abc import Coroutine, Sequence
from types import TracebackType
from typing import Any, Self, TypeVar

from agia.backend.base import DecisionBackend
from agia.backend.google_genai import GoogleGenAIDecisionBackend
from agia.config import AgiaConfig, EnforcementMode
from agia.exceptions import (
    BackendUnavailableError,
    InputValidationError,
    UpstreamSafetyBlockError,
)
from agia.models import (
    AgentTrace,
    Attachment,
    CheckResult,
    DecisionAnswer,
    DecisionQuestion,
    GuardRequest,
    GuardResult,
    ThresholdOverride,
    ToolCall,
    UsageSummary,
    Verdict,
    worst_verdict,
)
from agia.observability import emit_audit_event, record_span_result, start_guard_span
from agia.policy.registry import PolicyRegistry
from agia.policy.schema import CheckDefinition, ProfileDefinition
from agia.prechecks import PreCheckRegistry
from agia.prechecks.obfuscation import ObfuscationPreCheck
from agia.prechecks.tool_taint import ToolTaintPreCheck
from agia.prechecks.url_padding import UrlPaddingPreCheck
from agia.serializer import SerializedInput, serialize_request


def _default_precheck_registry(*, enabled: bool) -> PreCheckRegistry:
    registry = PreCheckRegistry()
    if not enabled:
        return registry
    registry.register(ObfuscationPreCheck())
    registry.register(UrlPaddingPreCheck())
    registry.register(ToolTaintPreCheck())
    registry.load_entry_points()
    return registry


def _estimate_question_chars(questions: Sequence[DecisionQuestion]) -> int:
    total = 0
    for question in questions:
        total += len(question.instructions)
        if question.noul_criteria is not None:
            total += len(question.noul_criteria.true_description or "")
            total += len(question.noul_criteria.false_description or "")
        if question.choice_criteria is not None:
            total += sum(len(k) + len(v) for k, v in question.choice_criteria.items())
        if question.score_criteria is not None:
            total += sum(len(level) for level in question.score_criteria)
    return total


def _resolve_thresholds(
    check: CheckDefinition,
    profile: ProfileDefinition | None,
    request_overrides: dict[str, ThresholdOverride],
) -> tuple[float, float]:
    flag_t = check.thresholds.flag
    block_t = check.thresholds.block
    if profile is not None and check.id in profile.threshold_overrides:
        override = profile.threshold_overrides[check.id]
        if override.flag is not None:
            flag_t = override.flag
        if override.block is not None:
            block_t = override.block
    if check.id in request_overrides:
        override = request_overrides[check.id]
        if override.flag is not None:
            flag_t = override.flag
        if override.block is not None:
            block_t = override.block
    flag_t = min(flag_t, block_t)
    return flag_t, block_t


def _verdict_from_score(risk_score: float, flag_t: float, block_t: float) -> Verdict:
    if risk_score >= block_t:
        return "block"
    if risk_score >= flag_t:
        return "flag"
    return "allow"


def _score_choice(
    check: CheckDefinition,
    answer: DecisionAnswer,
    flag_t: float,
    block_t: float,
) -> tuple[Verdict, float]:
    selected = answer.choice or ""
    risky_keys = set(check.block_choices) | set(check.flag_choices)
    if answer.probabilities:
        block_prob = min(1.0, max(0.0, sum(answer.probabilities.get(k, 0.0) for k in check.block_choices)))
        risk_score = min(1.0, max(0.0, sum(answer.probabilities.get(k, 0.0) for k in risky_keys)))
        if block_prob >= block_t:
            return "block", risk_score
        if risk_score >= flag_t:
            return "flag", risk_score
        return "allow", risk_score

    if selected in check.block_choices:
        return _verdict_from_score(answer.confidence, flag_t, block_t), answer.confidence
    if selected in check.flag_choices:
        risk_score = min(answer.confidence, max(flag_t, 0.5))
        return ("flag" if answer.confidence >= flag_t else "allow"), risk_score
    return "allow", 0.0


def _score_answer(
    check: CheckDefinition,
    answer: DecisionAnswer,
    flag_t: float,
    block_t: float,
) -> tuple[Verdict, float, dict[str, Any]]:
    raw: dict[str, Any] = answer.model_dump(exclude_none=True)
    if check.type == "noul":
        risk_score = min(1.0, max(0.0, answer.noul if answer.noul is not None else 0.0))
        return _verdict_from_score(risk_score, flag_t, block_t), risk_score, raw

    if check.type == "score":
        denom = max(1, len(check.levels or []) - 1)
        raw_score = answer.score if answer.score is not None else 0.0
        risk_score = min(1.0, max(0.0, raw_score / denom))
        return _verdict_from_score(risk_score, flag_t, block_t), risk_score, raw

    verdict, risk_score = _score_choice(check, answer, flag_t, block_t)
    return verdict, risk_score, raw


class AgiaGuardian:
    """Async IT-security guardrail engine powered by Google Gemini Decision 1."""

    def __init__(
        self,
        config: AgiaConfig | None = None,
        *,
        backend: DecisionBackend | None = None,
        registry: PolicyRegistry | None = None,
        prechecks: PreCheckRegistry | None = None,
    ) -> None:
        self._config = config if config is not None else AgiaConfig()
        if registry is not None:
            self._registry = registry
        else:
            self._registry = PolicyRegistry(load_builtins=True, paths=self._config.policy_paths)
            self._registry.validate()
        self._prechecks = (
            prechecks if prechecks is not None else _default_precheck_registry(enabled=self._config.enable_prechecks)
        )
        self._backend: DecisionBackend = (
            backend if backend is not None else GoogleGenAIDecisionBackend(self._config.provider)
        )

    @property
    def config(self) -> AgiaConfig:
        """Return the immutable runtime configuration."""
        return self._config

    @property
    def registry(self) -> PolicyRegistry:
        """Return the active layered policy registry."""
        return self._registry

    @property
    def prechecks(self) -> PreCheckRegistry:
        """Return the active deterministic pre-check registry."""
        return self._prechecks

    @property
    def backend(self) -> DecisionBackend:
        """Return the active decision backend."""
        return self._backend

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        _ = (exc_type, exc_val, exc_tb)
        await self.aclose()

    async def aclose(self) -> None:
        """Close the underlying decision backend."""
        await self._backend.aclose()

    def _run_prechecks(
        self,
        request: GuardRequest,
        serialized: SerializedInput,
        *,
        is_shadow: bool,
    ) -> list[CheckResult]:
        if not self._config.enable_prechecks:
            return []
        return [
            CheckResult(
                check_id=finding.check_id,
                source="precheck",
                question_type=None,
                verdict="allow" if is_shadow else finding.verdict,
                detected_verdict=finding.verdict,
                shadow=is_shadow,
                risk_score=finding.risk_score,
                confidence=finding.confidence,
                raw=dict(finding.evidence),
                reason=finding.reason,
            )
            for finding in self._prechecks.run_all(request, serialized)
        ]

    async def _evaluate_decisions(
        self,
        *,
        serialized: SerializedInput,
        resolved_checks: Sequence[CheckDefinition],
        decision_questions: Sequence[DecisionQuestion],
        resolved_profile: ProfileDefinition | None,
        request_overrides: dict[str, ThresholdOverride],
        is_shadow: bool,
    ) -> tuple[list[CheckResult], UsageSummary]:
        results: list[CheckResult] = []
        check_by_id = {check.id: check for check in resolved_checks}
        response = await self._backend.evaluate(
            input_blocks=serialized.blocks,
            questions={q.key: q for q in decision_questions},
        )
        for question in decision_questions:
            check_def = check_by_id[question.key]
            answer = response.answers.get(question.key)
            if answer is None:
                raise BackendUnavailableError(
                    f"Decision backend omitted answer for check {question.key!r}",
                    retryable=True,
                )
            flag_t, block_t = _resolve_thresholds(check_def, resolved_profile, request_overrides)
            detected, risk_score, raw = _score_answer(check_def, answer, flag_t, block_t)
            check_shadow = is_shadow or (check_def.enforcement_mode == "shadow")
            results.append(
                CheckResult(
                    check_id=check_def.id,
                    source="decision_model",
                    question_type=check_def.type,
                    verdict="allow" if check_shadow else detected,
                    detected_verdict=detected,
                    shadow=check_shadow,
                    risk_score=risk_score,
                    confidence=answer.confidence,
                    raw=raw,
                    threshold_applied={"flag": flag_t, "block": block_t},
                )
            )
        return results, response.usage

    def _finalize_result(
        self,
        *,
        span: Any,
        started: float,
        request: GuardRequest,
        serialized: SerializedInput,
        request_id: str,
        profile_name: str,
        effective_mode: EnforcementMode,
        check_results: list[CheckResult],
        usage: UsageSummary,
        warnings: list[str],
        degraded: bool,
        reason: str | None,
        upstream_safety_code: str | None,
        force_block: bool = False,
    ) -> GuardResult:
        is_shadow = effective_mode == "shadow"
        detected_verdict: Verdict = (
            "block" if force_block else worst_verdict(item.detected_verdict for item in check_results)
        )
        if force_block:
            enforced_verdict: Verdict = "block"
        elif is_shadow:
            enforced_verdict = "allow"
        else:
            enforced_verdict = worst_verdict(item.verdict for item in check_results if not item.shadow)

        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
        result = GuardResult(
            request_id=request_id,
            verdict=enforced_verdict,
            detected_verdict=detected_verdict,
            enforcement_mode=effective_mode,
            shadow=is_shadow,
            degraded=degraded,
            reason=reason,
            upstream_safety_code=upstream_safety_code,
            warnings=warnings,
            checks=check_results,
            usage=usage,
            latency_ms=latency_ms,
            provider=self._backend.provider_name,
            model=self._backend.model_name,
            profile=profile_name,
        )
        record_span_result(span, result)
        emit_audit_event(
            result,
            input_bytes=serialized.input_bytes,
            attachment_count=len(request.attachments),
            estimated_tokens=serialized.estimated_tokens,
        )
        return result

    async def evaluate(self, request: GuardRequest) -> GuardResult:
        """Evaluate a GuardRequest through pre-flight checks, deterministic pre-checks, and Decisions API."""
        started = time.perf_counter()
        request_id = request.request_id or uuid.uuid4().hex
        profile_name = request.profile if request.profile is not None else self._config.default_profile

        resolved_checks, resolved_profile = self._registry.resolve_checks(
            profile=profile_name if request.checks is None else request.profile,
            check_ids=request.checks,
        )
        if len(resolved_checks) > self._config.limits.max_questions:
            raise InputValidationError(
                f"Check count ({len(resolved_checks)}) exceeds max_questions ({self._config.limits.max_questions})",
                code="too_many_questions",
                status_code=422,
            )

        effective_mode: EnforcementMode = (
            request.enforcement_mode
            or (resolved_profile.enforcement_mode if resolved_profile is not None else None)
            or self._config.enforcement_mode
        )
        is_shadow = effective_mode == "shadow"

        decision_questions = [check.to_decision_question() for check in resolved_checks]
        serialized = serialize_request(
            request,
            self._config.limits,
            question_text_chars=_estimate_question_chars(decision_questions),
        )

        with start_guard_span(
            self._config.enable_telemetry,
            request_id=request_id,
            profile=profile_name,
            provider=self._backend.provider_name,
            model=self._backend.model_name,
        ) as span:
            check_results = self._run_prechecks(request, serialized, is_shadow=is_shadow)
            usage = UsageSummary()
            warnings: list[str] = []
            degraded = False
            reason: str | None = None
            upstream_safety_code: str | None = None
            force_block = False

            precheck_blocked = any(item.detected_verdict == "block" for item in check_results)
            if self._config.short_circuit_on_precheck_block and precheck_blocked and not is_shadow:
                reason = "precheck_short_circuit_block"
            elif decision_questions:
                try:
                    model_results, usage = await self._evaluate_decisions(
                        serialized=serialized,
                        resolved_checks=resolved_checks,
                        decision_questions=decision_questions,
                        resolved_profile=resolved_profile,
                        request_overrides=request.threshold_overrides,
                        is_shadow=is_shadow,
                    )
                    check_results.extend(model_results)
                except UpstreamSafetyBlockError as exc:
                    force_block = True
                    upstream_safety_code = exc.upstream_code
                    reason = "upstream_safety_block"
                    check_results.append(
                        CheckResult(
                            check_id="upstream_safety_block",
                            source="upstream_safety",
                            question_type=None,
                            verdict="block",
                            detected_verdict="block",
                            shadow=False,
                            risk_score=1.0,
                            confidence=1.0,
                            raw={
                                "upstream_code": exc.upstream_code,
                                "reason": "upstream_safety_block",
                            },
                            reason="upstream_safety_block",
                        )
                    )
                except BackendUnavailableError as exc:
                    if self._config.on_backend_error != "fail_open":
                        raise
                    degraded = True
                    reason = "backend_unavailable_fail_open"
                    warnings.append(
                        f"Decision backend unavailable (status={exc.status_code}); degraded to fail_open allow"
                    )

            return self._finalize_result(
                span=span,
                started=started,
                request=request,
                serialized=serialized,
                request_id=request_id,
                profile_name=profile_name,
                effective_mode=effective_mode,
                check_results=check_results,
                usage=usage,
                warnings=warnings,
                degraded=degraded,
                reason=reason,
                upstream_safety_code=upstream_safety_code,
                force_block=force_block,
            )

    async def evaluate_text(
        self,
        text: str,
        *,
        attachments: Sequence[Attachment] | None = None,
        profile: str | None = None,
        checks: list[str] | None = None,
        enforcement_mode: EnforcementMode | None = None,
        threshold_overrides: dict[str, ThresholdOverride] | None = None,
        request_id: str | None = None,
    ) -> GuardResult:
        """Convenience helper to evaluate plain text and optional multimodal attachments."""
        request = GuardRequest(
            text=text,
            attachments=list(attachments) if attachments else [],
            profile=profile,
            checks=checks,
            enforcement_mode=enforcement_mode,
            threshold_overrides=threshold_overrides or {},
            request_id=request_id,
        )
        return await self.evaluate(request)

    async def evaluate_batch(
        self,
        requests: Sequence[GuardRequest],
        *,
        max_concurrency: int = 8,
    ) -> list[GuardResult]:
        """Evaluate multiple GuardRequest objects concurrently while preserving input order."""
        if max_concurrency < 1:
            msg = f"max_concurrency must be >= 1, got {max_concurrency}"
            raise ValueError(msg)
        if not requests:
            return []
        semaphore = asyncio.Semaphore(max_concurrency)

        async def _bounded(req: GuardRequest) -> GuardResult:
            async with semaphore:
                return await self.evaluate(req)

        return list(await asyncio.gather(*(_bounded(req) for req in requests)))

    async def evaluate_tool_call(
        self,
        tool_call: ToolCall,
        *,
        trace: AgentTrace | None = None,
        profile: str = "agent_tool_guard",
        checks: list[str] | None = None,
        enforcement_mode: EnforcementMode | None = None,
        threshold_overrides: dict[str, ThresholdOverride] | None = None,
        request_id: str | None = None,
    ) -> GuardResult:
        """Convenience helper to evaluate a proposed agent tool call with optional trace context."""
        merged_trace = (
            trace.model_copy(update={"proposed_tool_call": tool_call})
            if trace is not None
            else AgentTrace(proposed_tool_call=tool_call)
        )
        request = GuardRequest(
            agent_trace=merged_trace,
            profile=profile,
            checks=checks,
            enforcement_mode=enforcement_mode,
            threshold_overrides=threshold_overrides or {},
            request_id=request_id,
        )
        return await self.evaluate(request)


_T = TypeVar("_T")


class SyncAgiaGuardian:
    """Thread-safe synchronous facade over `AgiaGuardian` backed by a private event-loop thread.

    Safe to call from plain scripts, WSGI apps (Flask/Django), and interactive notebooks
    even when the caller thread already has a running asyncio event loop.
    """

    def __init__(
        self,
        *,
        config: AgiaConfig | None = None,
        registry: PolicyRegistry | None = None,
        backend: DecisionBackend | None = None,
        prechecks: PreCheckRegistry | None = None,
    ) -> None:
        self._guardian = AgiaGuardian(
            config=config,
            registry=registry,
            backend=backend,
            prechecks=prechecks,
        )
        self._loop = asyncio.new_event_loop()
        self._ready = threading.Event()
        self._closed = False
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._run_loop, name="agia-sync-loop", daemon=True)
        self._thread.start()
        self._ready.wait(timeout=5.0)

    def _run_loop(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._ready.set()
        self._loop.run_forever()

    def _submit(self, coro: Coroutine[Any, Any, _T]) -> _T:
        with self._lock:
            if self._closed:
                coro.close()
                msg = "SyncAgiaGuardian is closed"
                raise RuntimeError(msg)
            future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return future.result()

    @property
    def config(self) -> AgiaConfig:
        """Return immutable AGIA runtime configuration."""
        return self._guardian.config

    @property
    def registry(self) -> PolicyRegistry:
        """Return loaded policy registry."""
        return self._guardian.registry

    def close(self) -> None:
        """Close underlying async resources and stop the background event loop."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            close_future = asyncio.run_coroutine_threadsafe(self._guardian.aclose(), self._loop)
        try:
            close_future.result(timeout=10.0)
        finally:
            self._loop.call_soon_threadsafe(self._loop.stop)
            self._thread.join(timeout=5.0)
            self._loop.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()

    def evaluate(self, request: GuardRequest) -> GuardResult:
        """Synchronously evaluate a GuardRequest."""
        return self._submit(self._guardian.evaluate(request))

    def evaluate_text(
        self,
        text: str,
        *,
        attachments: Sequence[Attachment] | None = None,
        profile: str | None = None,
        checks: list[str] | None = None,
        enforcement_mode: EnforcementMode | None = None,
        threshold_overrides: dict[str, ThresholdOverride] | None = None,
        request_id: str | None = None,
    ) -> GuardResult:
        """Synchronously evaluate plain text and optional multimodal attachments."""
        return self._submit(
            self._guardian.evaluate_text(
                text,
                attachments=attachments,
                profile=profile,
                checks=checks,
                enforcement_mode=enforcement_mode,
                threshold_overrides=threshold_overrides,
                request_id=request_id,
            )
        )

    def evaluate_batch(
        self,
        requests: Sequence[GuardRequest],
        *,
        max_concurrency: int = 8,
    ) -> list[GuardResult]:
        """Synchronously evaluate multiple GuardRequest items with bounded concurrency."""
        return self._submit(self._guardian.evaluate_batch(requests, max_concurrency=max_concurrency))

    def evaluate_tool_call(
        self,
        tool_call: ToolCall,
        *,
        trace: AgentTrace | None = None,
        profile: str = "agent_tool_guard",
        checks: list[str] | None = None,
        enforcement_mode: EnforcementMode | None = None,
        threshold_overrides: dict[str, ThresholdOverride] | None = None,
        request_id: str | None = None,
    ) -> GuardResult:
        """Synchronously evaluate a proposed agent tool call with optional trace context."""
        return self._submit(
            self._guardian.evaluate_tool_call(
                tool_call,
                trace=trace,
                profile=profile,
                checks=checks,
                enforcement_mode=enforcement_mode,
                threshold_overrides=threshold_overrides,
                request_id=request_id,
            )
        )
