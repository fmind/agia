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
    prompt_feedback: _FakePromptFeedback | None = None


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
    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)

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
