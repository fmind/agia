"""DecisionBackend protocol, upstream safety constants, and cost calculation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Protocol, runtime_checkable

from agia.exceptions import UpstreamSafetyBlockError
from agia.models import DecisionQuestion, DecisionResponse

UPSTREAM_SAFETY_CODES: frozenset[str] = frozenset(
    {
        "safety",
        "prohibited_content",
        "blocklist",
        "image_safety",
        "content_blocked",
    }
)

COST_PER_MILLION_INPUT_TOKENS_USD: float = 0.10


def calculate_input_cost_usd(total_input_tokens: int) -> float:
    """Compute estimated USD cost for Gemini Decision 1 ($0.10 / 1M input tokens, $0 output)."""
    if total_input_tokens <= 0:
        return 0.0
    return round((total_input_tokens / 1_000_000) * COST_PER_MILLION_INPUT_TOKENS_USD, 10)


@runtime_checkable
class DecisionBackend(Protocol):
    """Async protocol for evaluating batched decision questions against shared input."""

    provider_name: str
    model_name: str

    async def evaluate(
        self,
        *,
        input_blocks: Sequence[dict[str, Any]],
        questions: Mapping[str, DecisionQuestion],
        timeout_seconds: float | None = None,
    ) -> DecisionResponse:
        """Evaluate a batch of questions in a single Decisions API call."""
        ...

    async def aclose(self) -> None:
        """Release underlying HTTP/client resources."""
        ...


__all__ = [
    "COST_PER_MILLION_INPUT_TOKENS_USD",
    "UPSTREAM_SAFETY_CODES",
    "DecisionBackend",
    "UpstreamSafetyBlockError",
    "calculate_input_cost_usd",
]
