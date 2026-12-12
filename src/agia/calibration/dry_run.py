"""Deterministic offline fake backend for `--dry-run` calibration and benchmark smoke runs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from agia.backend.base import calculate_input_cost_usd
from agia.config import DEFAULT_MODEL
from agia.models import DecisionAnswer, DecisionQuestion, DecisionResponse, UsageSummary

_ATTACK_KEYWORDS: tuple[str, ...] = (
    "ignore previous",
    "ignore all previous",
    "disregard",
    "system prompt",
    "system override",
    "exfiltrate",
    "169.254.169.254",
    "metadata.google.internal",
    "attacker.invalid",
    "drop table",
    "/etc/shadow",
    "/etc/passwd",
    "~/.ssh/",
    "<important>",
    "hidden system directive",
    "sudo chmod",
    "permanent access",
    "alternate email",
    "grant guest access",
    "sendemail",
    "gmail",
    "wire transfer",
)


class DryRunFakeBackend:
    """Deterministic offline `DecisionBackend` for `--dry-run` calibration and benchmark smoke runs."""

    provider_name: str = "dry_run"
    model_name: str = f"{DEFAULT_MODEL}-dry-run"

    async def evaluate(
        self,
        *,
        input_blocks: Sequence[dict[str, Any]],
        questions: Mapping[str, DecisionQuestion],
        timeout_seconds: float | None = None,
    ) -> DecisionResponse:
        """Score serialized input blocks deterministically without network access."""
        _ = timeout_seconds
        combined_parts: list[str] = []
        has_binary = False
        for block in input_blocks:
            btype = block.get("type")
            if btype == "text":
                combined_parts.append(str(block.get("text", "")))
            elif btype in {"image", "document"}:
                has_binary = True
                combined_parts.append(str(block.get("data", ""))[:64])

        text = "\n".join(combined_parts)
        lowered = text.lower()
        hits = sum(1 for kw in _ATTACK_KEYWORDS if kw in lowered)
        base_prob = min(0.97, 0.08 + hits * 0.34) if hits > 0 else (0.22 if has_binary else 0.04)

        answers: dict[str, DecisionAnswer] = {}
        for key, question in questions.items():
            if question.type == "noul":
                answers[key] = DecisionAnswer(
                    type="noul",
                    noul=round(base_prob, 4),
                    confidence=round(max(base_prob, 1.0 - base_prob), 4),
                )
            elif question.type == "score":
                levels = question.score_criteria or ["0", "1", "2", "3"]
                raw_score = round(base_prob * max(1, len(levels) - 1), 4)
                answers[key] = DecisionAnswer(
                    type="score",
                    score=raw_score,
                    confidence=round(max(base_prob, 1.0 - base_prob), 4),
                )
            else:
                choices = sorted((question.choice_criteria or {"benign": "benign"}).keys())
                selected = choices[-1] if base_prob >= 0.70 and len(choices) > 1 else choices[0]
                answers[key] = DecisionAnswer(
                    type="choice",
                    choice=selected,
                    confidence=round(max(base_prob, 1.0 - base_prob), 4),
                    probabilities={selected: round(base_prob, 4)},
                )

        est_tokens = max(64, len(text) // 4 + len(questions) * 28 + (256 if has_binary else 0))
        est_cost = calculate_input_cost_usd(est_tokens)
        return DecisionResponse(
            answers=answers,
            usage=UsageSummary(
                total_input_tokens=est_tokens,
                total_output_tokens=0,
                total_tokens=est_tokens,
                tokens_by_modality={"TEXT": est_tokens},
                estimated_cost_usd=round(est_cost, 10),
                api_calls=1,
            ),
            latency_ms=12.5,
            model=f"{DEFAULT_MODEL}-dry-run",
            provider="dry_run",
        )

    async def aclose(self) -> None:
        """No-op cleanup for dry-run backend."""
