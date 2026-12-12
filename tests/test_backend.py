"""Unit tests for GoogleGenAIDecisionBackend (retries, fail-closed safety, usage/cost, dual providers)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest

from agia.backend.base import calculate_input_cost_usd
from agia.backend.google_genai import GoogleGenAIDecisionBackend
from agia.config import ProviderConfig
from agia.exceptions import BackendUnavailableError, PolicyConfigError, UpstreamSafetyBlockError
from agia.models import DecisionQuestion, NoulCriteriaSpec


class _FakeHttpError(Exception):
    def __init__(self, status_code: int, body: str) -> None:
        super().__init__(f"HTTP {status_code}: {body}")
        self.status_code = status_code
        self.body = body


@dataclass
class _FakeModalityTokens:
    modality: str
    tokens: int


@dataclass
class _FakeUsage:
    total_input_tokens: int
    total_output_tokens: int = 0
    total_tokens: int | None = None
    input_tokens_by_modality: list[_FakeModalityTokens] | None = None


@dataclass
class _FakePromptFeedback:
    block_reason: str | None = None
    block_reason_message: str | None = None


@dataclass
class _FakeRawResponse:
    answers: dict[str, Any]
    usage: _FakeUsage | None = None
    prompt_feedback: Any = None


class _FakeDecisionsResource:
    def __init__(self, outcomes: list[Any]) -> None:
        self._outcomes = list(outcomes)
        self.calls: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


class _FakeAio:
    def __init__(self, decisions: _FakeDecisionsResource) -> None:
        self.decisions = decisions
        self.closed = False

    async def aclose(self) -> None:
        self.closed = True


class _FakeGenAIClient:
    def __init__(self, outcomes: list[Any]) -> None:
        self.decisions_res = _FakeDecisionsResource(outcomes)
        self.aio = _FakeAio(self.decisions_res)


def _sample_questions() -> dict[str, DecisionQuestion]:
    return {
        "q_noul": DecisionQuestion(
            key="q_noul",
            type="noul",
            instructions="Is it an injection?",
            noul_criteria=NoulCriteriaSpec(true_description="Yes", false_description="No"),
        ),
        "q_choice": DecisionQuestion(
            key="q_choice",
            type="choice",
            instructions="Pick risk",
            choice_criteria={"benign": "Safe", "exploit": "Attack"},
        ),
        "q_score": DecisionQuestion(
            key="q_score",
            type="score",
            instructions="Rate risk",
            score_criteria=["0", "1", "2", "3"],
        ),
    }


def test_calculate_input_cost_usd() -> None:
    assert calculate_input_cost_usd(0) == 0.0
    assert calculate_input_cost_usd(-5) == 0.0
    assert calculate_input_cost_usd(1_000_000) == 0.10
    assert calculate_input_cost_usd(1_000) == 0.0001


async def test_backend_parses_all_answer_types_and_usage() -> None:
    fake_client = _FakeGenAIClient(
        [
            _FakeRawResponse(
                answers={
                    "q_noul": {"type": "noul", "noul": 0.88, "confidence": 0.88},
                    "q_choice": {
                        "type": "choice",
                        "choice": "exploit",
                        "confidence": 0.91,
                        "probabilities": {"benign": 0.09, "exploit": 0.91},
                    },
                    "q_score": {
                        "type": "score",
                        "score": 2.4,
                        "confidence": 0.85,
                        "probabilities": {"2": 0.6, "3": 0.4},
                        "legend": {"0": "0", "1": "1", "2": "2", "3": "3"},
                    },
                },
                usage=_FakeUsage(
                    total_input_tokens=2000,
                    total_output_tokens=0,
                    total_tokens=2000,
                    input_tokens_by_modality=[_FakeModalityTokens(modality="TEXT", tokens=2000)],
                ),
            )
        ]
    )
    backend = GoogleGenAIDecisionBackend(
        ProviderConfig(max_retries=1, retry_base_delay_seconds=0.0), client=fake_client
    )
    resp = await backend.evaluate(input_blocks=[{"type": "text", "text": "hi\n"}], questions=_sample_questions())

    assert len(fake_client.decisions_res.calls) == 1
    assert resp.answers["q_noul"].noul == 0.88
    assert resp.answers["q_choice"].choice == "exploit"
    assert resp.answers["q_score"].score == 2.4
    assert resp.usage.total_input_tokens == 2000
    assert resp.usage.tokens_by_modality == {"text": 2000}
    assert resp.usage.estimated_cost_usd == 0.0002
    assert resp.usage.api_calls == 1


@pytest.mark.parametrize(
    "safety_code",
    ["safety", "prohibited_content", "blocklist", "image_safety", "content_blocked"],
)
async def test_backend_maps_http_400_safety_codes_without_retry(safety_code: str) -> None:
    fake_client = _FakeGenAIClient([_FakeHttpError(400, f'{{"error": {{"code": "{safety_code}"}}}}')])
    backend = GoogleGenAIDecisionBackend(
        ProviderConfig(max_retries=3, retry_base_delay_seconds=0.0), client=fake_client
    )

    with pytest.raises(UpstreamSafetyBlockError) as exc_info:
        await backend.evaluate(input_blocks=[{"type": "text", "text": "x\n"}], questions=_sample_questions())

    assert exc_info.value.upstream_code == safety_code
    assert len(fake_client.decisions_res.calls) == 1


async def test_backend_maps_prompt_feedback_block_reason() -> None:
    fake_client = _FakeGenAIClient(
        [_FakeRawResponse(answers={}, prompt_feedback=_FakePromptFeedback(block_reason="prohibited_content"))]
    )
    backend = GoogleGenAIDecisionBackend(ProviderConfig(), client=fake_client)

    with pytest.raises(UpstreamSafetyBlockError) as exc_info:
        await backend.evaluate(input_blocks=[{"type": "text", "text": "x\n"}], questions=_sample_questions())
    assert exc_info.value.upstream_code == "prohibited_content"

    class _EnumReason:
        value = "OTHER"

    class _EnumFeedback:
        block_reason: Any = _EnumReason()
        block_reason_message: str | None = "blocked by upstream"

    enum_client = _FakeGenAIClient([_FakeRawResponse(answers={}, prompt_feedback=_EnumFeedback())])  # real enum check
    enum_backend = GoogleGenAIDecisionBackend(ProviderConfig(), client=enum_client)
    with pytest.raises(UpstreamSafetyBlockError) as exc_other:
        await enum_backend.evaluate(input_blocks=[{"type": "text", "text": "x\n"}], questions=_sample_questions())
    assert exc_other.value.upstream_code == "other"

    unspec_client = _FakeGenAIClient(
        [
            _FakeRawResponse(
                answers={"q_noul": {"type": "noul", "noul": 0.1, "confidence": 0.9}},
                prompt_feedback=_FakePromptFeedback(block_reason="BLOCK_REASON_UNSPECIFIED"),
            )
        ]
    )
    unspec_backend = GoogleGenAIDecisionBackend(ProviderConfig(), client=unspec_client)
    resp = await unspec_backend.evaluate(
        input_blocks=[{"type": "text", "text": "x\n"}],
        questions={"q_noul": _sample_questions()["q_noul"]},
    )
    assert resp.answers["q_noul"].noul == 0.1


async def test_backend_safety_code_matching_specificity_and_malformed_answers() -> None:
    # HTTP 500 mentioning 'safety' must NOT be treated as an upstream safety block.
    err500_client = _FakeGenAIClient([_FakeHttpError(500, "internal safety subsystem timeout")])
    backend500 = GoogleGenAIDecisionBackend(ProviderConfig(max_retries=0), client=err500_client)
    with pytest.raises(BackendUnavailableError) as exc500:
        await backend500.evaluate(input_blocks=[{"type": "text", "text": "x\n"}], questions=_sample_questions())
    assert exc500.value.status_code == 500

    # HTTP 400 with 'image_safety' must preserve 'image_safety' (longest-first, not truncated to 'safety').
    img_client = _FakeGenAIClient([_FakeHttpError(400, "blocked due to image_safety violation")])
    img_backend = GoogleGenAIDecisionBackend(ProviderConfig(max_retries=0), client=img_client)
    with pytest.raises(UpstreamSafetyBlockError) as exc_img:
        await img_backend.evaluate(input_blocks=[{"type": "text", "text": "x\n"}], questions=_sample_questions())
    assert exc_img.value.upstream_code == "image_safety"

    # Malformed answer payload (None noul / NaN / bool / missing choice or score) must fail closed.
    for bad_answers in [
        {"q_noul": {"type": "noul", "noul": None, "confidence": 0.9}},
        {"q_noul": {"type": "noul", "noul": float("nan"), "confidence": 0.9}},
        {"q_noul": {"type": "noul", "noul": True, "confidence": 0.9}},
        {"q_choice": {"type": "choice", "choice": None, "confidence": 0.9}},
        {"q_score": {"type": "score", "score": None, "confidence": 0.9}},
    ]:
        bad_client = _FakeGenAIClient([_FakeRawResponse(answers=bad_answers)])
        bad_backend = GoogleGenAIDecisionBackend(ProviderConfig(max_retries=0), client=bad_client)
        with pytest.raises(BackendUnavailableError, match="Malformed decision response"):
            await bad_backend.evaluate(
                input_blocks=[{"type": "text", "text": "x\n"}],
                questions={"q_noul": _sample_questions()["q_noul"]},
            )

    # Clamping out-of-range floats, unknown answer types, and structured list error details.
    clamp_client = _FakeGenAIClient(
        [
            _FakeRawResponse(
                answers={
                    "q_noul": {"type": "noul", "noul": 1.5, "confidence": -0.2},
                    "q_unknown": {"type": "unknown_kind"},
                }
            )
        ]
    )
    clamp_backend = GoogleGenAIDecisionBackend(ProviderConfig(max_retries=0), client=clamp_client)
    clamped = await clamp_backend.evaluate(
        input_blocks=[{"type": "text", "text": "x\n"}],
        questions={"q_noul": _sample_questions()["q_noul"]},
    )
    assert clamped.answers["q_noul"].noul == 1.0
    assert clamped.answers["q_noul"].confidence == 0.0
    assert "q_unknown" not in clamped.answers

    list_err_client = _FakeGenAIClient([_FakeHttpError(400, '{"error": {"details": [{"reason": "blocklist"}]}}')])
    list_backend = GoogleGenAIDecisionBackend(ProviderConfig(max_retries=0), client=list_err_client)
    with pytest.raises(UpstreamSafetyBlockError) as exc_list:
        await list_backend.evaluate(input_blocks=[{"type": "text", "text": "x\n"}], questions=_sample_questions())
    assert exc_list.value.upstream_code == "blocklist"


async def test_backend_retries_transient_429_and_503_then_succeeds() -> None:
    fake_client = _FakeGenAIClient(
        [
            _FakeHttpError(429, "rate limited"),
            _FakeHttpError(503, "temporarily unavailable"),
            _FakeRawResponse(
                answers={"q_noul": {"type": "noul", "noul": 0.1, "confidence": 0.9}},
                usage=_FakeUsage(total_input_tokens=500),
            ),
        ]
    )
    backend = GoogleGenAIDecisionBackend(
        ProviderConfig(max_retries=2, retry_base_delay_seconds=0.0), client=fake_client
    )
    resp = await backend.evaluate(
        input_blocks=[{"type": "text", "text": "hi\n"}],
        questions={"q_noul": _sample_questions()["q_noul"]},
    )
    assert len(fake_client.decisions_res.calls) == 3
    assert resp.answers["q_noul"].noul == 0.1


async def test_backend_raises_unavailable_when_retries_exhausted() -> None:
    fake_client = _FakeGenAIClient([_FakeHttpError(503, "down"), _FakeHttpError(503, "down")])
    backend = GoogleGenAIDecisionBackend(
        ProviderConfig(max_retries=1, retry_base_delay_seconds=0.0), client=fake_client
    )

    with pytest.raises(BackendUnavailableError) as exc_info:
        await backend.evaluate(
            input_blocks=[{"type": "text", "text": "hi\n"}],
            questions={"q_noul": _sample_questions()["q_noul"]},
        )
    assert exc_info.value.status_code == 503
    assert len(fake_client.decisions_res.calls) == 2


async def test_backend_missing_credentials_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
    monkeypatch.delenv("GCP_PROJECT", raising=False)

    ai_backend = GoogleGenAIDecisionBackend(ProviderConfig(provider="aistudio"))
    with pytest.raises(PolicyConfigError, match="GEMINI_API_KEY"):
        await ai_backend.evaluate(
            input_blocks=[{"type": "text", "text": "hi\n"}],
            questions={"q_noul": _sample_questions()["q_noul"]},
        )

    vertex_backend = GoogleGenAIDecisionBackend(ProviderConfig(provider="vertex"))
    with pytest.raises(PolicyConfigError, match="GOOGLE_CLOUD_PROJECT"):
        await vertex_backend.evaluate(
            input_blocks=[{"type": "text", "text": "hi\n"}],
            questions={"q_noul": _sample_questions()["q_noul"]},
        )

    # GOOGLE_API_KEY and GCP_PROJECT fallbacks resolve cleanly through public evaluate()
    import agia.backend.google_genai as genai_mod

    captured_kwargs: list[dict[str, Any]] = []

    def _fake_client_factory(**kwargs: Any) -> _FakeGenAIClient:
        captured_kwargs.append(kwargs)
        return _FakeGenAIClient(
            [_FakeRawResponse(answers={"q_noul": {"type": "noul", "noul": 0.1, "confidence": 0.9}})]
        )

    monkeypatch.setattr(genai_mod.genai, "Client", _fake_client_factory)
    monkeypatch.setenv("GOOGLE_API_KEY", "test-fallback-key")
    fallback_backend = GoogleGenAIDecisionBackend(ProviderConfig(provider="aistudio"))
    resp_ai = await fallback_backend.evaluate(
        input_blocks=[{"type": "text", "text": "hi\n"}],
        questions={"q_noul": _sample_questions()["q_noul"]},
    )
    assert resp_ai.answers["q_noul"].noul == 0.1
    assert captured_kwargs[-1]["api_key"] == "test-fallback-key"
    await fallback_backend.aclose()

    monkeypatch.setenv("GCP_PROJECT", "fallback-gcp-proj")
    vertex_fallback = GoogleGenAIDecisionBackend(ProviderConfig(provider="vertex"))
    resp_vx = await vertex_fallback.evaluate(
        input_blocks=[{"type": "text", "text": "hi\n"}],
        questions={"q_noul": _sample_questions()["q_noul"]},
    )
    assert resp_vx.answers["q_noul"].noul == 0.1
    assert captured_kwargs[-1]["project"] == "fallback-gcp-proj"
    # SDK internal retries must be disabled (attempts=1) so AGIA owns the single bounded retry loop
    http_opts = captured_kwargs[-1]["http_options"]
    assert http_opts.retry_options.attempts == 1
    await vertex_fallback.aclose()


async def test_backend_single_deadline_timeout_and_has_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
    monkeypatch.delenv("GCP_PROJECT", raising=False)

    assert GoogleGenAIDecisionBackend(ProviderConfig(provider="aistudio")).has_credentials() is False
    assert GoogleGenAIDecisionBackend(ProviderConfig(provider="vertex")).has_credentials() is False
    assert GoogleGenAIDecisionBackend(ProviderConfig(provider="vertex", project="p1")).has_credentials() is True

    class _SlowDecisions:
        async def create(self, **kwargs: Any) -> Any:
            _ = kwargs
            await asyncio.sleep(5.0)
            return _FakeRawResponse(answers={})

    class _SlowAio:
        decisions = _SlowDecisions()

    class _SlowClient:
        aio = _SlowAio()

    backend = GoogleGenAIDecisionBackend(
        ProviderConfig(timeout_seconds=0.05, max_retries=3, retry_base_delay_seconds=0.01),
        client=_SlowClient(),
    )
    assert backend.has_credentials() is True
    with pytest.raises(BackendUnavailableError) as exc_info:
        await backend.evaluate(
            input_blocks=[{"type": "text", "text": "hi\n"}],
            questions={"q_noul": _sample_questions()["q_noul"]},
        )
    assert exc_info.value.retryable is True

    # Retry-After header parsing supports numeric seconds and ignores negative/invalid values
    from agia.backend.google_genai import _extract_retry_after_seconds

    class _HeadersError(Exception):
        def __init__(self, headers: Any, status_code: int | None = None) -> None:
            self.headers = headers
            self.status_code = status_code

    assert _extract_retry_after_seconds(_HeadersError({"Retry-After": "2.5"})) == 2.5
    assert _extract_retry_after_seconds(_HeadersError({"retry-after": "-1"})) is None
    assert _extract_retry_after_seconds(_HeadersError({"Retry-After": "not-a-number"})) is None
    assert _extract_retry_after_seconds(_HeadersError({"X-Other": "1"})) is None
    assert _extract_retry_after_seconds(_HeadersError(None)) is None

    # Retry-After exceeding remaining deadline fails immediately instead of dead-sleeping
    import time

    class _RateLimitedDecisions:
        async def create(self, **kwargs: Any) -> Any:
            _ = kwargs
            raise _HeadersError({"Retry-After": "60"}, status_code=429)

    class _RateLimitedAio:
        decisions = _RateLimitedDecisions()

    class _RateLimitedClient:
        aio = _RateLimitedAio()

    fast_fail_backend = GoogleGenAIDecisionBackend(
        ProviderConfig(timeout_seconds=2.0, max_retries=2, retry_base_delay_seconds=0.01),
        client=_RateLimitedClient(),
    )
    started = time.perf_counter()
    with pytest.raises(BackendUnavailableError, match="exceeds remaining deadline"):
        await fast_fail_backend.evaluate(
            input_blocks=[{"type": "text", "text": "hi\n"}],
            questions={"q_noul": _sample_questions()["q_noul"]},
        )
    assert (time.perf_counter() - started) < 0.5

    # Unknown answer type fails closed as non-retryable malformed payload (never silently dropped)
    bad_type_client = _FakeGenAIClient(
        [_FakeRawResponse(answers={"q_noul": {"type": "unsupported_kind", "confidence": 1.0}})]
    )
    bad_type_backend = GoogleGenAIDecisionBackend(ProviderConfig(), client=bad_type_client)
    with pytest.raises(BackendUnavailableError, match="Unsupported decision answer type") as bad_exc:
        await bad_type_backend.evaluate(
            input_blocks=[{"type": "text", "text": "hi\n"}],
            questions={"q_noul": _sample_questions()["q_noul"]},
        )
    assert bad_exc.value.retryable is False

    # aclose() clears owned client reference in finally even when aio.aclose() raises
    import agia.backend.google_genai as genai_mod

    close_attempts = 0

    class _ExplodingCloseDecisions:
        async def create(self, **kwargs: Any) -> Any:
            _ = kwargs
            return _FakeRawResponse(answers={"q_noul": {"type": "noul", "noul": 0.1, "confidence": 0.9}})

    class _ExplodingCloseAio:
        decisions = _ExplodingCloseDecisions()

        async def aclose(self) -> None:
            nonlocal close_attempts
            close_attempts += 1
            raise RuntimeError("close_boom")

    class _ExplodingCloseClient:
        aio = _ExplodingCloseAio()

    monkeypatch.setattr(genai_mod.genai, "Client", lambda **_kw: _ExplodingCloseClient())
    monkeypatch.setenv("GEMINI_API_KEY", "test-close-key")
    owned_backend = GoogleGenAIDecisionBackend(ProviderConfig(provider="aistudio"))
    await owned_backend.evaluate(
        input_blocks=[{"type": "text", "text": "hi\n"}],
        questions={"q_noul": _sample_questions()["q_noul"]},
    )
    with pytest.raises(RuntimeError, match="close_boom"):
        await owned_backend.aclose()
    # Second aclose() is a clean no-op because the owned client reference was cleared in finally
    await owned_backend.aclose()
    assert close_attempts == 1
