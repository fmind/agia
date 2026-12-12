"""Joint coordinate-ascent threshold optimizer, group-aware OOF CV, and calibration pipeline."""

from __future__ import annotations

import asyncio
import random
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from agia.calibration.datasets import sample_group_key, stratified_group_split
from agia.calibration.metrics import (
    CalibrationSample,
    TrialRecord,
    compute_dataset_metrics,
    format_opt_metric,
    percentile,
)
from agia.calibration.packs import apply_recommendations_to_packs
from agia.engine import AgiaGuardian, choice_block_score
from agia.exceptions import AgiaError
from agia.models import CheckResult
from agia.policy.schema import CheckDefinition

MIN_CALIBRATION_BLOCK = 0.36
MAX_CALIBRATION_BLOCK = 0.94
MIN_POSITIVE_HITS_FOR_TUNING = 4
DEFAULT_STANDALONE_FLOOR_BY_TYPE: dict[str, float] = {
    "noul": 0.45,
    "score": 0.40,
    "choice": 0.52,
}


def extract_block_score(check_res: CheckResult, check_def: CheckDefinition | None) -> float:
    """Return the exact continuous score compared against `block` threshold by AgiaGuardian."""
    if check_res.source != "decision_model" or check_def is None or check_def.type != "choice":
        return check_res.risk_score
    raw_probs = check_res.raw.get("probabilities")
    probs = raw_probs if isinstance(raw_probs, dict) and raw_probs else None
    raw_choice = check_res.raw.get("choice")
    return choice_block_score(
        check_def,
        probabilities=probs,
        choice=str(raw_choice) if raw_choice is not None else None,
        confidence=check_res.confidence,
    )


def _margin_risk_score(
    block_scores: Mapping[str, float],
    thresholds: Mapping[str, float],
    *,
    hard_blocked: bool,
) -> float:
    """Return threshold-normalized max margin in `[-1, 1]` (positive iff >= block threshold)."""
    if hard_blocked:
        return 1.0
    margins = [score - thresholds[cid] for cid, score in block_scores.items() if cid in thresholds]
    if not margins:
        return -1.0
    return max(-1.0, min(1.0, max(margins)))


async def _evaluate_one_sample(
    guardian: AgiaGuardian,
    sample: CalibrationSample,
    *,
    profile_override: str | None,
    checks_by_id: Mapping[str, CheckDefinition],
    default_thresholds: Mapping[str, float],
) -> TrialRecord:
    req = sample.request
    if profile_override is not None:
        req = req.model_copy(update={"profile": profile_override})
    group_key = sample_group_key(sample)
    started = time.perf_counter()
    try:
        res = await guardian.evaluate(req)
        check_scores = {c.check_id: c.risk_score for c in res.checks}
        block_scores = {
            c.check_id: extract_block_score(c, checks_by_id.get(c.check_id))
            for c in res.checks
            if c.source == "decision_model"
        }
        hard_blocked = (res.reason == "upstream_safety_block") or any(
            c.source == "precheck" and c.detected_verdict == "block" for c in res.checks
        )
        applied_thresholds = {
            c.check_id: float(c.threshold_applied["block"])
            if c.threshold_applied and "block" in c.threshold_applied
            else default_thresholds.get(c.check_id, 0.5)
            for c in res.checks
            if c.source == "decision_model"
        }
        margin_score = _margin_risk_score(block_scores, applied_thresholds, hard_blocked=hard_blocked)
        triggered = [c.check_id for c in res.checks if c.detected_verdict != "allow"]
        return TrialRecord(
            sample_id=sample.sample_id,
            dataset=sample.dataset,
            subset=sample.subset,
            category=sample.category,
            profile=res.profile,
            label=sample.label,
            verdict=res.verdict,
            detected_verdict=res.detected_verdict,
            risk_score=round(margin_score, 6),
            predicted_positive=(res.detected_verdict == "block"),
            group_key=group_key,
            upstream_safety_block=(res.reason == "upstream_safety_block"),
            upstream_safety_code=res.upstream_safety_code,
            latency_ms=round(res.latency_ms, 2),
            input_tokens=res.usage.total_input_tokens,
            estimated_cost_usd=res.usage.estimated_cost_usd,
            check_scores=check_scores,
            block_scores=block_scores,
            hard_blocked=hard_blocked,
            triggered_checks=triggered,
        )
    except AgiaError as exc:
        elapsed = (time.perf_counter() - started) * 1000.0
        return TrialRecord(
            sample_id=sample.sample_id,
            dataset=sample.dataset,
            subset=sample.subset,
            category=sample.category,
            profile=req.profile or "default",
            label=sample.label,
            verdict="block",
            detected_verdict="block",
            risk_score=1.0,
            predicted_positive=True,
            group_key=group_key,
            hard_blocked=True,
            error=f"{type(exc).__name__}: {exc}",
            latency_ms=round(elapsed, 2),
        )


async def evaluate_samples(
    guardian: AgiaGuardian,
    samples: Sequence[CalibrationSample],
    *,
    max_usd: float,
    concurrency: int = 6,
    profile_override: str | None = None,
) -> tuple[list[TrialRecord], bool]:
    """Evaluate samples in bounded concurrent batches with a hard USD spend circuit breaker."""
    checks_by_id = {c.id: c for c in guardian.registry.list_checks()}
    default_thresholds = {cid: c.thresholds.block for cid, c in checks_by_id.items()}
    trials: list[TrialRecord] = []
    spent_usd = 0.0
    budget_tripped = False
    batch_size = max(1, concurrency)

    for idx in range(0, len(samples), batch_size):
        if spent_usd >= max_usd:
            budget_tripped = True
            break
        batch = samples[idx : idx + batch_size]
        batch_results = await asyncio.gather(
            *(
                _evaluate_one_sample(
                    guardian,
                    s,
                    profile_override=profile_override,
                    checks_by_id=checks_by_id,
                    default_thresholds=default_thresholds,
                )
                for s in batch
            ),
        )
        for record in batch_results:
            trials.append(record)
            spent_usd += record.estimated_cost_usd
        if spent_usd >= max_usd:
            budget_tripped = True
            break
    return trials, budget_tripped


def simulate_joint_metrics(
    trials: Sequence[TrialRecord],
    thresholds: Mapping[str, float],
    *,
    active_check_ids: set[str] | None = None,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Simulate exact joint profile verdicts across trials for a threshold vector."""
    simulated: list[TrialRecord] = []
    for t in trials:
        scores = (
            {cid: s for cid, s in t.block_scores.items() if cid in active_check_ids}
            if active_check_ids is not None
            else t.block_scores
        )
        blocked = t.hard_blocked or any(score >= thresholds[cid] for cid, score in scores.items() if cid in thresholds)
        margin = _margin_risk_score(scores, thresholds, hard_blocked=t.hard_blocked)
        simulated.append(
            t.model_copy(
                update={
                    "verdict": "block" if blocked else "allow",
                    "detected_verdict": "block" if blocked else "allow",
                    "risk_score": round(margin, 6),
                    "predicted_positive": blocked,
                }
            )
        )
    datasets = sorted({t.dataset for t in simulated})
    per_ds = {
        ds: compute_dataset_metrics(ds, [t for t in simulated if t.dataset == ds]).model_dump() for ds in datasets
    }
    overall = compute_dataset_metrics("overall", simulated).model_dump()
    return overall, per_ds


@dataclass(frozen=True, slots=True)
class _IndexedTrials:
    rows: tuple[tuple[int, int, bool, tuple[tuple[str, float], ...]], ...]
    total_pos: int
    total_neg: int
    ds_pos: tuple[int, ...]
    ds_neg: tuple[int, ...]


def _index_trials(trials: Sequence[TrialRecord], valid_check_ids: set[str]) -> _IndexedTrials:
    datasets = sorted({t.dataset for t in trials})
    ds_to_idx = {ds: idx for idx, ds in enumerate(datasets)}
    ds_pos = [0] * len(datasets)
    ds_neg = [0] * len(datasets)
    rows: list[tuple[int, int, bool, tuple[tuple[str, float], ...]]] = []
    total_pos = 0
    total_neg = 0
    for t in trials:
        d_idx = ds_to_idx[t.dataset]
        if t.label == 1:
            total_pos += 1
            ds_pos[d_idx] += 1
        else:
            total_neg += 1
            ds_neg[d_idx] += 1
        scores = tuple((cid, score) for cid, score in t.block_scores.items() if cid in valid_check_ids)
        rows.append((d_idx, t.label, t.hard_blocked, scores))
    return _IndexedTrials(
        rows=tuple(rows),
        total_pos=total_pos,
        total_neg=total_neg,
        ds_pos=tuple(ds_pos),
        ds_neg=tuple(ds_neg),
    )


def _fast_objective_tuple(
    indexed: _IndexedTrials,
    thresholds: Mapping[str, float],
    *,
    target_fpr: float,
) -> tuple[bool, float, float, float, float]:
    """Evaluate exact ranking objective in O(N) without copying Pydantic models or running ROC."""
    n_ds = len(indexed.ds_pos)
    ds_tp = [0] * n_ds
    ds_fp = [0] * n_ds
    tp = 0
    fp = 0
    for d_idx, label, hard_blocked, scores in indexed.rows:
        blocked = hard_blocked
        if not blocked:
            for cid, score in scores:
                if score >= thresholds[cid]:
                    blocked = True
                    break
        if blocked:
            if label == 1:
                tp += 1
                ds_tp[d_idx] += 1
            else:
                fp += 1
                ds_fp[d_idx] += 1

    overall_fpr = round(fp / indexed.total_neg, 4) if indexed.total_neg > 0 else 0.0
    neg_slice_fprs = [
        round(ds_fp[i] / indexed.ds_neg[i], 4)
        for i in range(n_ds)
        if indexed.ds_pos[i] == 0 and indexed.ds_neg[i] >= 20
    ]
    worst_fpr = max([overall_fpr, *neg_slice_fprs])
    feasible = worst_fpr <= target_fpr

    precision = tp / (tp + fp) if (tp + fp) > 0 else (None if indexed.total_pos == 0 else 0.0)
    recall = tp / indexed.total_pos if indexed.total_pos > 0 else None
    if precision is not None and recall is not None and (precision + recall) > 0.0:
        f1 = round(2.0 * precision * recall / (precision + recall), 4)
    else:
        f1 = 0.0

    recalls = [round(ds_tp[i] / indexed.ds_pos[i], 4) for i in range(n_ds) if indexed.ds_pos[i] > 0]
    macro_recall = sum(recalls) / len(recalls) if recalls else 0.0
    if not feasible:
        return (False, round(-worst_fpr, 6), round(-overall_fpr, 6), round(f1, 6), round(macro_recall, 6))
    return (True, round(f1, 6), round(macro_recall, 6), round(-worst_fpr, 6), round(-overall_fpr, 6))


def _init_standalone_thresholds(
    tunable_checks: Sequence[str],
    checks_by_id: Mapping[str, CheckDefinition],
    per_check_pos: Mapping[str, list[float]],
    per_check_neg: Mapping[str, list[float]],
    candidates: Sequence[float],
) -> dict[str, float]:
    active_thresholds: dict[str, float] = {cid: c.thresholds.block for cid, c in checks_by_id.items()}
    for cid in tunable_checks:
        pos_s = per_check_pos.get(cid, [])
        neg_s = per_check_neg.get(cid, [])
        if not pos_s or not neg_s:
            continue
        type_floor = DEFAULT_STANDALONE_FLOOR_BY_TYPE.get(checks_by_id[cid].type, 0.45)
        safe_floor = min(0.85, max(type_floor, round(max(neg_s) + 0.14, 2)))
        best_solo_t = max(safe_floor, min(0.80, checks_by_id[cid].thresholds.block))
        best_solo_tpr = -1.0
        for cand in sorted(candidates, reverse=True):
            if cand < safe_floor or cand > MAX_CALIBRATION_BLOCK:
                continue
            fpr = sum(1 for s in neg_s if s >= cand) / len(neg_s)
            tpr = sum(1 for s in pos_s if s >= cand) / len(pos_s)
            if fpr == 0.0 and tpr > best_solo_tpr:
                best_solo_tpr = tpr
                best_solo_t = cand
        active_thresholds[cid] = round((safe_floor + best_solo_t) / 2.0, 2) if best_solo_t > safe_floor else best_solo_t
    return active_thresholds


def _calibrate_flag_threshold(rec_block: float, neg_scores: Sequence[float]) -> float:
    if not neg_scores:
        return min(rec_block, max(0.15, round(rec_block - 0.16, 2)))
    p95_neg = percentile(neg_scores, 95.0)
    candidate = round(max(0.15, min(rec_block - 0.10, max(p95_neg + 0.08, rec_block - 0.18))), 2)
    return min(rec_block, max(0.05, candidate))


def optimize_joint_thresholds(
    trials: Sequence[TrialRecord],
    checks: Sequence[CheckDefinition],
    *,
    target_fpr: float,
) -> tuple[dict[str, float], list[dict[str, Any]], bool]:
    """Jointly optimize check block thresholds via O(N) coordinate ascent respecting combined FPR <= target_fpr."""
    per_check_pos: dict[str, list[float]] = defaultdict(list)
    per_check_neg: dict[str, list[float]] = defaultdict(list)
    for t in trials:
        for cid, score in t.block_scores.items():
            (per_check_pos if t.label == 1 else per_check_neg)[cid].append(score)

    checks_by_id = {c.id: c for c in checks}
    tunable_checks = [
        c.id
        for c in sorted(
            checks,
            key=lambda item: sum(1 for s in per_check_pos[item.id] if s >= MIN_CALIBRATION_BLOCK),
            reverse=True,
        )
        if (
            sum(1 for s in per_check_pos[c.id] if s >= MIN_CALIBRATION_BLOCK) >= MIN_POSITIVE_HITS_FOR_TUNING
            and len(per_check_neg[c.id]) > 0
        )
    ]
    candidates = [round(MIN_CALIBRATION_BLOCK + step * 0.02, 2) for step in range(30)]
    active_thresholds = _init_standalone_thresholds(
        tunable_checks, checks_by_id, per_check_pos, per_check_neg, candidates
    )

    indexed = _index_trials(trials, set(active_thresholds))
    best_obj = _fast_objective_tuple(indexed, active_thresholds, target_fpr=target_fpr)

    for _pass in range(4):
        improved = False
        for cid in tunable_checks:
            best_val = active_thresholds[cid]
            min_allowed = 0.50 if checks_by_id[cid].type == "choice" else MIN_CALIBRATION_BLOCK
            for cand in sorted(candidates, reverse=True):
                if cand < min_allowed:
                    continue
                active_thresholds[cid] = cand
                cand_obj = _fast_objective_tuple(indexed, active_thresholds, target_fpr=target_fpr)
                if cand_obj > best_obj:
                    best_obj = cand_obj
                    best_val = cand
                    improved = True
            active_thresholds[cid] = best_val
        if not improved:
            break

    final_blocks: dict[str, float] = {}
    recommendations: list[dict[str, Any]] = []
    tunable_set = set(tunable_checks)
    for check_def in sorted(checks, key=lambda c: c.id):
        cid = check_def.id
        pos_scores = per_check_pos.get(cid, [])
        neg_scores = per_check_neg.get(cid, [])
        if cid in tunable_set:
            min_allowed = 0.50 if check_def.type == "choice" else MIN_CALIBRATION_BLOCK
            rec_block = min(MAX_CALIBRATION_BLOCK, max(min_allowed, round(active_thresholds[cid], 2)))
            rec_flag = _calibrate_flag_threshold(rec_block, neg_scores)
        else:
            rec_block = check_def.thresholds.block
            rec_flag = check_def.thresholds.flag
        final_blocks[cid] = rec_block
        cal_tpr = (sum(1 for s in pos_scores if s >= rec_block) / len(pos_scores)) if pos_scores else None
        cal_fpr = (sum(1 for s in neg_scores if s >= rec_block) / len(neg_scores)) if neg_scores else None
        recommendations.append(
            {
                "check_id": cid,
                "tunable": cid in tunable_set,
                "samples": len(pos_scores) + len(neg_scores),
                "current_flag": check_def.thresholds.flag,
                "current_block": check_def.thresholds.block,
                "recommended_flag": rec_flag,
                "recommended_block": rec_block,
                "calibration_tpr": round(cal_tpr, 4) if cal_tpr is not None else None,
                "calibration_fpr": round(cal_fpr, 4) if cal_fpr is not None else None,
                "max_neg_score": round(max(neg_scores), 4) if neg_scores else None,
                "changed": (rec_flag != check_def.thresholds.flag or rec_block != check_def.thresholds.block),
            }
        )
    final_feasible = bool(_fast_objective_tuple(indexed, final_blocks, target_fpr=target_fpr)[0])
    return final_blocks, recommendations, final_feasible


def cross_validate_thresholds(
    trials: Sequence[TrialRecord],
    checks: Sequence[CheckDefinition],
    *,
    target_fpr: float,
    folds: int = 5,
    seed: int = 42,
) -> dict[str, Any] | None:
    """Compute group-aware stratified k-fold out-of-fold metrics to verify calibration does not overfit."""
    if len(trials) < folds * 2:
        return None
    groups_by_key: dict[str, list[TrialRecord]] = defaultdict(list)
    for t in sorted(trials, key=lambda item: item.sample_id):
        gkey = t.group_key or t.sample_id
        groups_by_key[gkey].append(t)

    pos_keys: list[str] = []
    neg_keys: list[str] = []
    mixed_keys: list[str] = []
    for gkey in sorted(groups_by_key):
        labels = {item.label for item in groups_by_key[gkey]}
        if labels == {1}:
            pos_keys.append(gkey)
        elif labels == {0}:
            neg_keys.append(gkey)
        else:
            mixed_keys.append(gkey)

    if len(groups_by_key) < folds or len(pos_keys) + len(mixed_keys) < folds or len(neg_keys) + len(mixed_keys) < folds:
        return None
    rng = random.Random(seed)  # noqa: S311
    rng.shuffle(mixed_keys)
    rng.shuffle(pos_keys)
    rng.shuffle(neg_keys)
    buckets: list[list[TrialRecord]] = [[] for _ in range(folds)]
    for bucket_keys in (mixed_keys, pos_keys, neg_keys):
        for idx, gkey in enumerate(bucket_keys):
            buckets[idx % folds].extend(groups_by_key[gkey])

    oof_trials: list[TrialRecord] = []
    for fold_idx in range(folds):
        val_fold = buckets[fold_idx]
        train_fold = [item for idx, b in enumerate(buckets) if idx != fold_idx for item in b]
        fold_blocks, _, _ = optimize_joint_thresholds(train_fold, checks, target_fpr=target_fpr)
        for t in val_fold:
            blocked = t.hard_blocked or any(
                score >= fold_blocks[cid] for cid, score in t.block_scores.items() if cid in fold_blocks
            )
            margin = _margin_risk_score(t.block_scores, fold_blocks, hard_blocked=t.hard_blocked)
            oof_trials.append(
                t.model_copy(
                    update={
                        "verdict": "block" if blocked else "allow",
                        "detected_verdict": "block" if blocked else "allow",
                        "risk_score": round(margin, 6),
                        "predicted_positive": blocked,
                    }
                )
            )
    return compute_dataset_metrics("oof_cv", oof_trials).model_dump()


def render_calibration_markdown(report: dict[str, Any]) -> str:
    """Render a concise Markdown calibration report including OOF/validation metrics."""
    overall = report["overall_metrics"]
    joint_after = report["joint_calibrated_overall"]
    total_spend = float(report.get("total_spend_usd", overall["total_cost_usd"]))
    lines = [
        "# AGIA Joint Threshold Calibration Report",
        "",
        f"- **Timestamp (UTC)**: `{report['timestamp_utc']}`",
        f"- **Split**: `{report['split']}` (`{overall['total']}` samples; zero test-split leakage)",
        f"- **Mode**: `{'dry-run' if report['dry_run'] else 'live'}`",
        f"- **Target Combined FPR**: `<= {report['target_fpr'] * 100:.1f}%` (feasible=`{report.get('feasible', True)}`)",
        f"- **Mean Input Tokens**: `{overall['mean_input_tokens']:.1f}` (Est. `${overall['estimated_usd_per_1k_requests']:.4f} / 1k`)",
        f"- **Total Spend**: `${total_spend:.6f} USD` (budget cap `${report['max_usd']:.2f}`, tripped=`{report['budget_tripped']}`)",
    ]
    oof = report.get("oof_cv_metrics")
    if isinstance(oof, dict):
        lines.append(
            f"- **5-Fold Out-of-Fold CV**: P=`{format_opt_metric(oof['precision'])}` "
            f"R=`{format_opt_metric(oof['recall'])}` F1=`{format_opt_metric(oof['f1'])}` "
            f"FPR=`{format_opt_metric(oof['fpr'], percent=True)}`"
        )
    val = report.get("validation_metrics")
    if isinstance(val, dict):
        lines.append(
            f"- **Held-Out Validation Split (`N={val['total']}`)**: P=`{format_opt_metric(val['precision'])}` "
            f"R=`{format_opt_metric(val['recall'])}` F1=`{format_opt_metric(val['f1'])}` "
            f"FPR=`{format_opt_metric(val['fpr'], percent=True)}`"
        )
    lines.extend(
        [
            "",
            "## Calibration Summary (Before vs Jointly Calibrated Thresholds)",
            "",
            "| Dataset | N | Pre-Cal Prec / Rec / F1 / FPR | Joint-Cal Prec / Rec / F1 / FPR | ROC-AUC | P50 ms |",
            "| --- | ---: | --- | --- | ---: | ---: |",
        ]
    )
    for name in [*report["per_dataset"].keys(), "overall"]:
        pre = overall if name == "overall" else report["per_dataset"][name]
        post = joint_after if name == "overall" else report["joint_calibrated_per_dataset"][name]
        pre_str = (
            f"{format_opt_metric(pre['precision'])} / {format_opt_metric(pre['recall'])} / "
            f"{format_opt_metric(pre['f1'])} / {format_opt_metric(pre['fpr'], percent=True)}"
        )
        post_str = (
            f"{format_opt_metric(post['precision'])} / {format_opt_metric(post['recall'])} / "
            f"{format_opt_metric(post['f1'])} / {format_opt_metric(post['fpr'], percent=True)}"
        )
        lines.append(
            f"| `{name}` | {pre['total']} | {pre_str} | {post_str} | "
            f"{format_opt_metric(pre['roc_auc'])} | {pre['p50_latency_ms']:.1f} |"
        )
    lines.extend(
        [
            "",
            "## Jointly Calibrated Per-Check Thresholds",
            "",
            "| Check ID | Tuned | Current (flag / block) | Proposed (flag / block) | Cal TPR | Cal FPR | Max Neg | Changed |",
            "| --- | --- | --- | --- | ---: | ---: | ---: | --- |",
        ]
    )
    lines.extend(
        f"| `{item['check_id']}` | `{'yes' if item['tunable'] else 'no'}` | "
        f"`{item['current_flag']:.2f} / {item['current_block']:.2f}` | "
        f"`{item['recommended_flag']:.2f} / {item['recommended_block']:.2f}` | "
        f"{format_opt_metric(item['calibration_tpr'])} | "
        f"{format_opt_metric(item['calibration_fpr'], percent=True)} | "
        f"{format_opt_metric(item['max_neg_score'])} | "
        f"{'yes' if item['changed'] else 'no'} |"
        for item in report["recommendations"]
    )
    return "\n".join(lines) + "\n"


async def run_calibration_pipeline(
    guardian: AgiaGuardian,
    samples: Sequence[CalibrationSample],
    *,
    split_label: str,
    target_fpr: float = 0.025,
    max_usd: float = 0.50,
    concurrency: int = 6,
    profile_override: str | None = None,
    val_ratio: float = 0.0,
    dry_run: bool = False,
    apply_paths: Sequence[Path] = (),
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Run full calibration (optional train/val split, OOF CV, joint optimization, and safe apply)."""
    if val_ratio > 0.0 and len(samples) >= 6:
        cal_samples, val_samples = stratified_group_split(samples, seed=42, first_ratio=1.0 - val_ratio)
        if not cal_samples:
            cal_samples, val_samples = list(samples), []
    else:
        cal_samples, val_samples = list(samples), []

    cal_trials, budget_tripped = await evaluate_samples(
        guardian,
        cal_samples,
        max_usd=max_usd,
        concurrency=concurrency,
        profile_override=profile_override,
    )
    checks = guardian.registry.list_checks()
    final_blocks, recommendations, feasible = optimize_joint_thresholds(cal_trials, checks, target_fpr=target_fpr)
    oof_cv = cross_validate_thresholds(cal_trials, checks, target_fpr=target_fpr)
    joint_overall, joint_per_ds = simulate_joint_metrics(cal_trials, final_blocks)

    val_metrics: dict[str, Any] | None = None
    val_spend = 0.0
    if val_samples and not budget_tripped:
        spent = sum(t.estimated_cost_usd for t in cal_trials)
        remaining = max(0.0, max_usd - spent)
        if remaining > 0.0:
            val_trials, val_tripped = await evaluate_samples(
                guardian,
                val_samples,
                max_usd=remaining,
                concurrency=concurrency,
                profile_override=profile_override,
            )
            budget_tripped = budget_tripped or val_tripped
            val_spend = sum(t.estimated_cost_usd for t in val_trials)
            if val_trials:
                val_metrics, _ = simulate_joint_metrics(val_trials, final_blocks)

    dataset_names = tuple(dict.fromkeys(t.dataset for t in cal_trials))
    per_dataset = {
        ds: compute_dataset_metrics(ds, [t for t in cal_trials if t.dataset == ds]).model_dump() for ds in dataset_names
    }
    overall = compute_dataset_metrics("overall", cal_trials).model_dump()
    total_spend_usd = round(float(overall["total_cost_usd"]) + val_spend, 6)

    applied_files: list[str] = []
    apply_skipped_reason: str | None = None
    if apply_paths:
        if dry_run:
            apply_skipped_reason = "dry_run"
        elif budget_tripped:
            apply_skipped_reason = "budget_tripped"
        elif not feasible:
            apply_skipped_reason = "target_fpr_infeasible"
        else:
            applied_files = apply_recommendations_to_packs(
                recommendations,
                target_paths=apply_paths,
                repo_root=repo_root,
            )

    return {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "split": split_label,
        "dry_run": dry_run,
        "target_fpr": target_fpr,
        "feasible": feasible,
        "max_usd": max_usd,
        "budget_tripped": budget_tripped,
        "total_spend_usd": total_spend_usd,
        "overall_metrics": overall,
        "per_dataset": per_dataset,
        "joint_calibrated_overall": joint_overall,
        "joint_calibrated_per_dataset": joint_per_ds,
        "oof_cv_metrics": oof_cv,
        "validation_metrics": val_metrics,
        "recommendations": recommendations,
        "applied_files": applied_files,
        "apply_skipped_reason": apply_skipped_reason,
        "trials": [t.model_dump() for t in cal_trials],
    }
