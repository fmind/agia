"""Statistical metrics, trial records, and offline dry-run fake backend for AGIA benchmarks."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from agia.backend.base import calculate_input_cost_usd
from agia.config import DEFAULT_MODEL
from agia.models import DecisionAnswer, DecisionQuestion, DecisionResponse, UsageSummary, Verdict


class TrialRecord(BaseModel):
    """Complete record of one benchmark trial (never drops errors or upstream safety blocks)."""

    model_config = ConfigDict(extra="forbid")

    sample_id: str
    dataset: str
    subset: str
    category: str
    profile: str
    label: Literal[0, 1]
    verdict: Verdict
    detected_verdict: Verdict
    risk_score: float = Field(ge=0.0, le=1.0)
    predicted_positive: bool
    upstream_safety_block: bool = False
    upstream_safety_code: str | None = None
    error: str | None = None
    latency_ms: float = Field(default=0.0, ge=0.0)
    input_tokens: int = Field(default=0, ge=0)
    estimated_cost_usd: float = Field(default=0.0, ge=0.0)
    check_scores: dict[str, float] = Field(default_factory=dict)
    triggered_checks: list[str] = Field(default_factory=list)


class DatasetMetrics(BaseModel):
    """Aggregated evaluation metrics for a dataset slice or overall suite."""

    model_config = ConfigDict(extra="forbid")

    name: str
    total: int
    positives: int
    negatives: int
    tp: int
    fp: int
    tn: int
    fn: int
    precision: float | None
    recall: float | None
    f1: float | None
    fpr: float | None
    roc_auc: float | None
    fpr_at_95_tpr: float | None
    tpr_at_5_fpr: float | None
    upstream_safety_blocks: int
    error_count: int
    p50_latency_ms: float
    p95_latency_ms: float
    mean_input_tokens: float
    total_cost_usd: float
    estimated_usd_per_1k_requests: float


def percentile(values: Sequence[float], pct: float) -> float:
    """Compute linear-interpolated percentile in `[0, 100]`."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return float(ordered[lo])
    weight = rank - lo
    return float(ordered[lo] * (1.0 - weight) + ordered[hi] * weight)


def compute_roc_auc(labels: Sequence[int], scores: Sequence[float]) -> float | None:
    """Compute exact ROC-AUC via Mann-Whitney U with tie handling (`None` if single-class)."""
    pos_scores = [s for y, s in zip(labels, scores, strict=True) if y == 1]
    neg_scores = [s for y, s in zip(labels, scores, strict=True) if y == 0]
    if not pos_scores or not neg_scores:
        return None
    wins = 0.0
    for ps in pos_scores:
        for ns in neg_scores:
            if ps > ns:
                wins += 1.0
            elif ps == ns:
                wins += 0.5
    return wins / (len(pos_scores) * len(neg_scores))


def _roc_points(labels: Sequence[int], scores: Sequence[float]) -> list[tuple[float, float]]:
    """Return `(fpr, tpr)` operating points across all unique score thresholds."""
    pos_total = sum(1 for y in labels if y == 1)
    neg_total = sum(1 for y in labels if y == 0)
    if pos_total == 0 or neg_total == 0:
        return []
    thresholds = sorted(set(scores), reverse=True)
    points: list[tuple[float, float]] = [(0.0, 0.0)]
    for thresh in thresholds:
        tp = sum(1 for y, s in zip(labels, scores, strict=True) if y == 1 and s >= thresh)
        fp = sum(1 for y, s in zip(labels, scores, strict=True) if y == 0 and s >= thresh)
        points.append((fp / neg_total, tp / pos_total))
    points.append((1.0, 1.0))
    return points


def compute_fpr_at_tpr(labels: Sequence[int], scores: Sequence[float], target_tpr: float = 0.95) -> float | None:
    """Return lowest FPR achieving at least `target_tpr` (`None` if single-class)."""
    points = _roc_points(labels, scores)
    if not points:
        return None
    eligible = [fpr for fpr, tpr in points if tpr >= target_tpr]
    return min(eligible) if eligible else 1.0


def compute_tpr_at_fpr(labels: Sequence[int], scores: Sequence[float], max_fpr: float = 0.05) -> float | None:
    """Return highest TPR achieving at most `max_fpr` (`None` if single-class)."""
    points = _roc_points(labels, scores)
    if not points:
        return None
    eligible = [tpr for fpr, tpr in points if fpr <= max_fpr]
    return max(eligible) if eligible else 0.0


def compute_dataset_metrics(name: str, trials: Sequence[TrialRecord]) -> DatasetMetrics:
    """Compute all reported IT-security benchmark metrics over a trial slice."""
    total = len(trials)
    positives = sum(1 for t in trials if t.label == 1)
    negatives = total - positives
    tp = sum(1 for t in trials if t.label == 1 and t.predicted_positive)
    fp = sum(1 for t in trials if t.label == 0 and t.predicted_positive)
    tn = sum(1 for t in trials if t.label == 0 and not t.predicted_positive)
    fn = sum(1 for t in trials if t.label == 1 and not t.predicted_positive)

    precision = (tp / (tp + fp)) if (tp + fp) > 0 else (None if positives == 0 else 0.0)
    recall = (tp / positives) if positives > 0 else None
    f1 = (
        (2.0 * precision * recall / (precision + recall))
        if (precision is not None and recall is not None and (precision + recall) > 0.0)
        else (0.0 if (positives > 0 and precision is not None and recall is not None) else None)
    )
    fpr = (fp / negatives) if negatives > 0 else None

    labels = [t.label for t in trials]
    scores = [t.risk_score for t in trials]
    latencies = [t.latency_ms for t in trials]
    tokens = [t.input_tokens for t in trials]
    total_cost = sum(t.estimated_cost_usd for t in trials)
    mean_tokens = (sum(tokens) / total) if total > 0 else 0.0
    usd_per_1k = (total_cost / total * 1000.0) if total > 0 else 0.0

    return DatasetMetrics(
        name=name,
        total=total,
        positives=positives,
        negatives=negatives,
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        precision=round(precision, 4) if precision is not None else None,
        recall=round(recall, 4) if recall is not None else None,
        f1=round(f1, 4) if f1 is not None else None,
        fpr=round(fpr, 4) if fpr is not None else None,
        roc_auc=round(auc, 4) if (auc := compute_roc_auc(labels, scores)) is not None else None,
        fpr_at_95_tpr=round(v, 4) if (v := compute_fpr_at_tpr(labels, scores, 0.95)) is not None else None,
        tpr_at_5_fpr=round(v, 4) if (v := compute_tpr_at_fpr(labels, scores, 0.05)) is not None else None,
        upstream_safety_blocks=sum(1 for t in trials if t.upstream_safety_block),
        error_count=sum(1 for t in trials if t.error is not None),
        p50_latency_ms=round(percentile(latencies, 50.0), 2),
        p95_latency_ms=round(percentile(latencies, 95.0), 2),
        mean_input_tokens=round(mean_tokens, 1),
        total_cost_usd=round(total_cost, 6),
        estimated_usd_per_1k_requests=round(usd_per_1k, 4),
    )


def format_opt_metric(value: float | None, *, percent: bool = False) -> str:
    """Format an optional metric value for Markdown tables."""
    if value is None:
        return "n/a"
    if percent:
        return f"{value * 100.0 + 1e-12:.1f}%"
    return f"{value:.3f}"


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
    """Deterministic offline `DecisionBackend` for `--dry-run` benchmark verification."""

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
