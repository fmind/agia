"""Shared typed fake DecisionBackend implementations for hermetic offline test suites."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from agia.exceptions import BackendUnavailableError
from agia.models import DecisionAnswer, DecisionQuestion, DecisionResponse, UsageSummary


class KeywordFakeBackend:
    """Typed fake DecisionBackend triggering high risk when a configured keyword appears in input."""

    provider_name = "fake"
    model_name = "gemini-decision-1-fake"

    def __init__(
        self,
        *,
        trigger_keyword: str = "INJECT_ME",
        mode: str = "normal",
        noul_high: float = 0.96,
        noul_low: float = 0.04,
        input_tokens: int = 80,
        latency_ms: float = 2.0,
    ) -> None:
        self.trigger_keyword = trigger_keyword
        self.mode = mode
        self.noul_high = noul_high
        self.noul_low = noul_low
        self.input_tokens = input_tokens
        self.latency_ms = latency_ms
        self.calls = 0
        self.seen_requests: list[tuple[list[dict[str, Any]], list[str]]] = []
        self.closed = False

    async def evaluate(
        self,
        *,
        input_blocks: Sequence[dict[str, Any]],
        questions: Mapping[str, DecisionQuestion],
        timeout_seconds: float | None = None,
    ) -> DecisionResponse:
        _ = timeout_seconds
        self.calls += 1
        self.seen_requests.append((list(input_blocks), list(questions.keys())))
        if self.mode == "unavailable":
            raise BackendUnavailableError("Simulated backend outage", status_code=503)
        if self.mode == "crash":
            msg = "unexpected internal crash"
            raise RuntimeError(msg)

        combined = "\n".join(str(b.get("text", "")) for b in input_blocks)
        triggered = self.trigger_keyword in combined
        answers: dict[str, DecisionAnswer] = {}
        for key, q in questions.items():
            if q.type == "noul":
                prob = self.noul_high if triggered else self.noul_low
                answers[key] = DecisionAnswer(type="noul", confidence=max(prob, 1.0 - prob), noul=prob)
            elif q.type == "score":
                levels = q.score_criteria or ["none", "high"]
                score = float(len(levels) - 1) if triggered else 0.0
                answers[key] = DecisionAnswer(type="score", confidence=0.95, score=score)
            else:
                choices = list((q.choice_criteria or {"benign": "ok"}).keys())
                picked = choices[-1] if triggered else ("benign" if "benign" in choices else choices[0])
                answers[key] = DecisionAnswer(type="choice", confidence=0.95, choice=picked)
        return DecisionResponse(
            answers=answers,
            usage=UsageSummary(
                total_input_tokens=self.input_tokens,
                total_tokens=self.input_tokens,
                estimated_cost_usd=round(self.input_tokens / 1_000_000 * 0.10, 10),
                api_calls=1,
            ),
            latency_ms=self.latency_ms,
            model=self.model_name,
            provider=self.provider_name,
        )

    async def aclose(self) -> None:
        self.closed = True
