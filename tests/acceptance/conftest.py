"""Shared offline fixtures, typed fake DecisionBackend, and typed Allure helpers for acceptance specs."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, cast

import allure
import pytest

from agia.backend.base import calculate_input_cost_usd
from agia.models import DecisionAnswer, DecisionQuestion, DecisionResponse, UsageSummary


def spec_story[F: Callable[..., Any]](name: str) -> Callable[[F], F]:
    """Typed wrapper around allure.story for strict ty compliance."""
    return cast(Callable[[F], F], allure.story(name))


def spec_title[F: Callable[..., Any]](title: str) -> Callable[[F], F]:
    """Typed wrapper around allure.title for strict ty compliance."""
    return cast(Callable[[F], F], allure.title(title))


def spec_severity[F: Callable[..., Any]](level: allure.severity_level) -> Callable[[F], F]:
    """Typed wrapper around allure.severity for strict ty compliance."""
    return cast(Callable[[F], F], allure.severity(level))


@dataclass(frozen=True)
class RecordedBackendCall:
    """Captured single Decisions API batch call for black-box assertions."""

    input_blocks: list[dict[str, Any]]
    question_keys: tuple[str, ...]
    questions: dict[str, DecisionQuestion]
    timeout_seconds: float | None


def _default_benign_answer(question: DecisionQuestion) -> DecisionAnswer:
    if question.type == "noul":
        return DecisionAnswer(type="noul", confidence=0.95, noul=0.05)
    if question.type == "choice":
        keys = sorted((question.choice_criteria or {"benign": "Benign"}).keys())
        chosen = "benign" if "benign" in keys else keys[0]
        probs = {k: (0.94 if k == chosen else 0.06 / max(len(keys) - 1, 1)) for k in keys}
        return DecisionAnswer(type="choice", confidence=0.94, choice=chosen, probabilities=probs)
    levels = question.score_criteria or ["none", "high"]
    legend = {str(idx): label for idx, label in enumerate(levels)}
    return DecisionAnswer(type="score", confidence=0.92, score=0.1, legend=legend)


@dataclass
class FakeDecisionBackend:
    """Deterministic offline DecisionBackend fake for black-box acceptance specifications."""

    provider_name: str = "fake"
    model_name: str = "gemini-decision-1"
    scripted_answers: dict[str, DecisionAnswer] = field(default_factory=dict)
    answer_factory: Callable[[Sequence[dict[str, Any]], DecisionQuestion], DecisionAnswer | None] | None = None
    raise_error: Exception | None = None
    input_tokens_per_call: int = 250
    calls: list[RecordedBackendCall] = field(default_factory=list)
    closed: bool = False

    async def evaluate(
        self,
        *,
        input_blocks: Sequence[dict[str, Any]],
        questions: Mapping[str, DecisionQuestion],
        timeout_seconds: float | None = None,
    ) -> DecisionResponse:
        self.calls.append(
            RecordedBackendCall(
                input_blocks=[dict(block) for block in input_blocks],
                question_keys=tuple(questions.keys()),
                questions=dict(questions),
                timeout_seconds=timeout_seconds,
            )
        )
        if self.raise_error is not None:
            raise self.raise_error

        answers: dict[str, DecisionAnswer] = {}
        for key, question in questions.items():
            custom = self.answer_factory(input_blocks, question) if self.answer_factory is not None else None
            if custom is not None:
                answers[key] = custom
            elif key in self.scripted_answers:
                answers[key] = self.scripted_answers[key]
            else:
                answers[key] = _default_benign_answer(question)

        tokens = self.input_tokens_per_call
        usage = UsageSummary(
            total_input_tokens=tokens,
            total_output_tokens=0,
            total_tokens=tokens,
            tokens_by_modality={"text": tokens},
            estimated_cost_usd=calculate_input_cost_usd(tokens),
            api_calls=1,
        )
        return DecisionResponse(
            answers=answers,
            usage=usage,
            latency_ms=12.5,
            model=self.model_name,
            provider=self.provider_name,
        )

    async def aclose(self) -> None:
        self.closed = True


@pytest.fixture
def fake_backend() -> FakeDecisionBackend:
    """Return a clean offline FakeDecisionBackend with benign defaults."""
    return FakeDecisionBackend()


@pytest.fixture
def make_fake_backend() -> Callable[..., FakeDecisionBackend]:
    """Factory fixture for building customized offline FakeDecisionBackend instances."""

    def _factory(**kwargs: Any) -> FakeDecisionBackend:
        return FakeDecisionBackend(**kwargs)

    return _factory
