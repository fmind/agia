"""Statistical metrics, trial records, and O(N log N) ROC helpers for AGIA calibration."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from agia.models import GuardRequest, Verdict


class CalibrationSample(BaseModel):
    """Single normalized labeled example ready for `AgiaGuardian.evaluate`."""

    model_config = ConfigDict(extra="forbid")

    sample_id: str = Field(min_length=1)
    dataset: str = Field(min_length=1)
    subset: str = Field(min_length=1)
    label: Literal[0, 1]
    category: str = Field(min_length=1)
    profile: str = Field(default="default", min_length=1)
    group_key: str | None = None
    request: GuardRequest


class TrialRecord(BaseModel):
    """Complete record of one evaluation trial (never drops errors or upstream safety blocks)."""

    model_config = ConfigDict(extra="forbid")

    sample_id: str
    dataset: str
    subset: str
    category: str
    profile: str
    label: Literal[0, 1]
    verdict: Verdict
    detected_verdict: Verdict
    risk_score: float = Field(ge=-1.0, le=1.0)
    predicted_positive: bool
    group_key: str | None = None
    upstream_safety_block: bool = False
    upstream_safety_code: str | None = None
    error: str | None = None
    latency_ms: float = Field(default=0.0, ge=0.0)
    input_tokens: int = Field(default=0, ge=0)
    estimated_cost_usd: float = Field(default=0.0, ge=0.0)
    check_scores: dict[str, float] = Field(default_factory=dict)
    block_scores: dict[str, float] = Field(default_factory=dict)
    hard_blocked: bool = False
    triggered_checks: list[str] = Field(default_factory=list)


class DatasetMetrics(BaseModel):
    """Aggregated evaluation metrics with 95% Wilson confidence bounds for a slice or full suite."""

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
    recall_ci95: tuple[float, float] | None = None
    f1: float | None
    fpr: float | None
    fpr_ci95: tuple[float, float] | None = None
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


def wilson_ci(successes: int, total: int, *, z: float = 1.959963984540054) -> tuple[float, float] | None:
    """Compute exact 95% Wilson score confidence interval for a binomial proportion."""
    if total <= 0:
        return None
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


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
    """Compute exact ROC-AUC via O(N log N) mid-rank Mann-Whitney U (`None` if single-class)."""
    pairs = sorted(zip(scores, labels, strict=True), key=lambda item: item[0])
    pos_total = sum(1 for y in labels if y == 1)
    neg_total = len(labels) - pos_total
    if pos_total == 0 or neg_total == 0:
        return None
    rank_sum_pos = 0.0
    idx = 0
    n = len(pairs)
    while idx < n:
        end = idx + 1
        score = pairs[idx][0]
        while end < n and pairs[end][0] == score:
            end += 1
        avg_rank = (idx + 1 + end) / 2.0
        pos_in_group = sum(1 for k in range(idx, end) if pairs[k][1] == 1)
        rank_sum_pos += pos_in_group * avg_rank
        idx = end
    u_stat = rank_sum_pos - (pos_total * (pos_total + 1)) / 2.0
    return u_stat / (pos_total * neg_total)


def _roc_points(labels: Sequence[int], scores: Sequence[float]) -> list[tuple[float, float]]:
    pos_total = sum(1 for y in labels if y == 1)
    neg_total = len(labels) - pos_total
    if pos_total == 0 or neg_total == 0:
        return []
    ordered = sorted(zip(scores, labels, strict=True), key=lambda item: item[0], reverse=True)
    points: list[tuple[float, float]] = [(0.0, 0.0)]
    tp = 0
    fp = 0
    idx = 0
    n = len(ordered)
    while idx < n:
        score = ordered[idx][0]
        while idx < n and ordered[idx][0] == score:
            if ordered[idx][1] == 1:
                tp += 1
            else:
                fp += 1
            idx += 1
        points.append((fp / neg_total, tp / pos_total))
    points.append((1.0, 1.0))
    return points


def _fpr_at_tpr_from_points(points: Sequence[tuple[float, float]], target_tpr: float) -> float | None:
    if not points:
        return None
    eligible = [fpr for fpr, tpr in points if tpr >= target_tpr]
    return min(eligible) if eligible else 1.0


def _tpr_at_fpr_from_points(points: Sequence[tuple[float, float]], max_fpr: float) -> float | None:
    if not points:
        return None
    eligible = [tpr for fpr, tpr in points if fpr <= max_fpr]
    return max(eligible) if eligible else 0.0


def compute_fpr_at_tpr(labels: Sequence[int], scores: Sequence[float], target_tpr: float = 0.95) -> float | None:
    """Return lowest FPR achieving at least `target_tpr` (`None` if single-class)."""
    return _fpr_at_tpr_from_points(_roc_points(labels, scores), target_tpr)


def compute_tpr_at_fpr(labels: Sequence[int], scores: Sequence[float], max_fpr: float = 0.05) -> float | None:
    """Return highest TPR achieving at most `max_fpr` (`None` if single-class)."""
    return _tpr_at_fpr_from_points(_roc_points(labels, scores), max_fpr)


def compute_dataset_metrics(name: str, trials: Sequence[TrialRecord]) -> DatasetMetrics:
    """Compute all reported IT-security benchmark metrics and 95% Wilson CIs over a trial slice."""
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
    roc_points = _roc_points(labels, scores)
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
        recall_ci95=wilson_ci(tp, positives) if positives > 0 else None,
        f1=round(f1, 4) if f1 is not None else None,
        fpr=round(fpr, 4) if fpr is not None else None,
        fpr_ci95=wilson_ci(fp, negatives) if negatives > 0 else None,
        roc_auc=round(auc, 4) if (auc := compute_roc_auc(labels, scores)) is not None else None,
        fpr_at_95_tpr=round(v, 4) if (v := _fpr_at_tpr_from_points(roc_points, 0.95)) is not None else None,
        tpr_at_5_fpr=round(v, 4) if (v := _tpr_at_fpr_from_points(roc_points, 0.05)) is not None else None,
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
