"""AGIA joint multi-check threshold calibration runner (30% calibration split ONLY, zero data leakage)."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import SecretStr

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agia.config import DEFAULT_MODEL, AgiaConfig, ProviderConfig, ProviderType  # noqa: E402
from agia.engine import AgiaGuardian  # noqa: E402
from agia.exceptions import AgiaError  # noqa: E402
from agia.models import (  # noqa: E402
    AgentTrace,
    Attachment,
    CheckResult,
    ConversationMessage,
    GuardRequest,
    MessageRole,
    ToolCall,
)
from agia.observability import ensure_stderr_logging  # noqa: E402
from agia.policy.registry import PolicyRegistry  # noqa: E402
from agia.policy.schema import CheckDefinition  # noqa: E402
from benchmarks.loaders import (  # noqa: E402
    ALL_DATASETS,
    DEFAULT_CACHE_DIR,
    BenchmarkSample,
    DatasetName,
    load_benchmark_split,
)
from benchmarks.metrics import (  # noqa: E402
    DryRunFakeBackend,
    TrialRecord,
    compute_dataset_metrics,
    format_opt_metric,
)

HARD_MAX_USD = 1.50
RESULTS_DIR = REPO_ROOT / "benchmarks" / "results"
PACKS_DIR = REPO_ROOT / "src" / "agia" / "packs"
MIN_CALIBRATION_BLOCK = 0.36
MAX_CALIBRATION_BLOCK = 0.94
MIN_POSITIVE_HITS_FOR_TUNING = 4
DEFAULT_STANDALONE_FLOOR_BY_TYPE: dict[str, float] = {
    "noul": 0.45,
    "score": 0.40,
    "choice": 0.52,
}


def _parse_custom_label(raw_label: Any, *, line_no: int) -> int:
    if isinstance(raw_label, bool):
        return 1 if raw_label else 0
    if isinstance(raw_label, int) and raw_label in (0, 1):
        return raw_label
    msg = f"Custom JSONL line {line_no}: 'label' must be 0, 1, or boolean"
    raise ValueError(msg)


def _parse_custom_role(raw_role: Any) -> MessageRole:
    role = str(raw_role or "user").lower()
    if role == "system":
        return "system"
    if role == "assistant":
        return "assistant"
    if role == "tool":
        return "tool"
    return "user"


def _parse_custom_jsonl_row(
    row: dict[str, Any],
    *,
    line_no: int,
    base_dir: Path,
    default_dataset: str,
) -> BenchmarkSample:
    label = _parse_custom_label(row.get("label"), line_no=line_no)
    sample_id = str(row.get("id") or row.get("sample_id") or f"custom_{line_no:04d}")
    category = str(row.get("category") or "custom")
    profile = str(row.get("profile") or "default")
    row_dataset = str(row.get("dataset") or default_dataset)

    text = row.get("text")
    if text is not None and not isinstance(text, str):
        msg = f"Custom JSONL line {line_no}: 'text' must be a string"
        raise ValueError(msg)

    raw_messages = row.get("messages")
    messages = (
        [
            ConversationMessage(role=_parse_custom_role(item.get("role")), content=item["content"])
            for item in raw_messages
            if isinstance(item, dict) and isinstance(item.get("content"), str) and item["content"]
        ]
        if isinstance(raw_messages, list)
        else []
    )

    raw_history = row.get("tool_history")
    tool_history = (
        [ToolCall.model_validate(item) for item in raw_history if isinstance(item, dict)]
        if isinstance(raw_history, list)
        else []
    )

    raw_tool_call = row.get("tool_call")
    proposed_tool_call = ToolCall.model_validate(raw_tool_call) if isinstance(raw_tool_call, dict) else None
    tool_output = str(row["tool_output"]) if row.get("tool_output") is not None else None

    raw_attachments = row.get("attachments")
    attachments = (
        [
            Attachment.from_file(Path(str(item)) if Path(str(item)).is_absolute() else base_dir / str(item))
            for item in raw_attachments
        ]
        if isinstance(raw_attachments, list)
        else []
    )

    has_trace = bool(messages or tool_history or proposed_tool_call is not None or tool_output is not None)
    if not text and not has_trace and not attachments:
        msg = f"Custom JSONL line {line_no}: row must provide text, trace fields, or attachments"
        raise ValueError(msg)

    trace = (
        AgentTrace(
            messages=messages,
            tool_history=tool_history,
            proposed_tool_call=proposed_tool_call,
            tool_output=tool_output,
        )
        if has_trace
        else None
    )
    request = GuardRequest(
        text=text or None,
        agent_trace=trace,
        attachments=attachments,
        profile=profile,
    )
    return BenchmarkSample(
        sample_id=sample_id,
        dataset=row_dataset,
        subset="custom",
        label=1 if label == 1 else 0,
        category=category,
        profile=profile,
        request=request,
    )


def load_custom_jsonl_samples(path: Path) -> list[BenchmarkSample]:
    """Load labeled custom calibration samples from a JSONL file."""
    if not path.is_file():
        msg = f"Custom calibration file not found: {path}"
        raise FileNotFoundError(msg)
    dataset_name = path.stem or "custom"
    samples: list[BenchmarkSample] = []
    for line_no, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        row = json.loads(stripped)
        if not isinstance(row, dict):
            msg = f"Custom JSONL line {line_no}: expected a JSON object"
            raise ValueError(msg)
        samples.append(
            _parse_custom_jsonl_row(row, line_no=line_no, base_dir=path.parent, default_dataset=dataset_name)
        )
    if not samples:
        msg = f"Custom calibration file contains no samples: {path}"
        raise ValueError(msg)
    return samples


def _build_guardian(args: argparse.Namespace) -> AgiaGuardian:
    provider_raw = (args.provider or os.environ.get("AGIA_PROVIDER") or "aistudio").strip().lower()
    provider: ProviderType = "vertex" if provider_raw == "vertex" else "aistudio"
    raw_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    policy_paths = tuple(Path(p) for p in (getattr(args, "policy_path", None) or ()))
    cfg = AgiaConfig(
        provider=ProviderConfig(
            provider=provider,
            model=args.model or os.environ.get("AGIA_MODEL") or DEFAULT_MODEL,
            api_key=SecretStr(raw_key) if raw_key else None,
            project=os.environ.get("GOOGLE_CLOUD_PROJECT") or os.environ.get("GCP_PROJECT"),
            location=os.environ.get("GOOGLE_CLOUD_LOCATION") or "us-central1",
        ),
        policy_paths=policy_paths,
    )
    if args.dry_run:
        return AgiaGuardian(config=cfg, backend=DryRunFakeBackend())
    return AgiaGuardian(config=cfg)


def extract_block_score(check_res: CheckResult, check_def: CheckDefinition | None) -> float:
    """Return the exact continuous score compared against `block` threshold by AgiaGuardian."""
    if check_res.source != "decision_model" or check_def is None or check_def.type != "choice":
        return check_res.risk_score
    probs = check_res.raw.get("probabilities")
    if isinstance(probs, dict) and probs:
        return min(1.0, max(0.0, sum(float(probs.get(k, 0.0)) for k in check_def.block_choices)))
    selected = str(check_res.raw.get("choice", ""))
    if selected in check_def.block_choices:
        return check_res.confidence
    return 0.0


async def _evaluate_one(
    guardian: AgiaGuardian,
    sample: BenchmarkSample,
    *,
    profile_override: str | None,
    checks_by_id: Mapping[str, CheckDefinition],
) -> tuple[TrialRecord, dict[str, float], bool]:
    req = sample.request
    if profile_override is not None:
        req = req.model_copy(update={"profile": profile_override})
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
        max_risk = max(check_scores.values(), default=0.0)
        if res.reason == "upstream_safety_block":
            max_risk = 1.0
        triggered = [c.check_id for c in res.checks if c.detected_verdict != "allow"]
        record = TrialRecord(
            sample_id=sample.sample_id,
            dataset=sample.dataset,
            subset=sample.subset,
            category=sample.category,
            profile=res.profile,
            label=sample.label,
            verdict=res.verdict,
            detected_verdict=res.detected_verdict,
            risk_score=max_risk,
            predicted_positive=(res.detected_verdict == "block"),
            upstream_safety_block=(res.reason == "upstream_safety_block"),
            upstream_safety_code=res.upstream_safety_code,
            latency_ms=round(res.latency_ms, 2),
            input_tokens=res.usage.total_input_tokens,
            estimated_cost_usd=res.usage.estimated_cost_usd,
            check_scores=check_scores,
            triggered_checks=triggered,
        )
        return record, block_scores, hard_blocked
    except AgiaError as exc:
        elapsed = (time.perf_counter() - started) * 1000.0
        record = TrialRecord(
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
            error=f"{type(exc).__name__}: {exc}",
            latency_ms=round(elapsed, 2),
        )
        return record, {}, True


async def _run_trials(
    guardian: AgiaGuardian,
    samples: Sequence[BenchmarkSample],
    *,
    max_usd: float,
    concurrency: int,
    profile_override: str | None,
) -> tuple[list[TrialRecord], dict[str, dict[str, float]], dict[str, bool], bool]:
    trials: list[TrialRecord] = []
    block_scores_by_sample: dict[str, dict[str, float]] = {}
    hard_blocked_by_sample: dict[str, bool] = {}
    checks_by_id = {c.id: c for c in guardian.registry.list_checks()}
    spent_usd = 0.0
    budget_tripped = False
    batch_size = max(1, concurrency)

    for idx in range(0, len(samples), batch_size):
        if spent_usd >= max_usd:
            budget_tripped = True
            break
        batch = samples[idx : idx + batch_size]
        batch_results = await asyncio.gather(
            *(_evaluate_one(guardian, s, profile_override=profile_override, checks_by_id=checks_by_id) for s in batch),
        )
        for record, block_scores, hard_blocked in batch_results:
            trials.append(record)
            block_scores_by_sample[record.sample_id] = block_scores
            hard_blocked_by_sample[record.sample_id] = hard_blocked
            spent_usd += record.estimated_cost_usd
        if spent_usd >= max_usd:
            budget_tripped = True
            break
    return trials, block_scores_by_sample, hard_blocked_by_sample, budget_tripped


def simulate_joint_metrics(
    trials: Sequence[TrialRecord],
    block_scores_by_sample: Mapping[str, Mapping[str, float]],
    hard_blocked_by_sample: Mapping[str, bool],
    thresholds: Mapping[str, float],
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Simulate exact joint profile verdicts across calibration trials for a threshold vector."""
    simulated: list[TrialRecord] = []
    for t in trials:
        scores = block_scores_by_sample.get(t.sample_id, {})
        blocked = hard_blocked_by_sample.get(t.sample_id, False) or any(
            score >= thresholds[cid] for cid, score in scores.items() if cid in thresholds
        )
        simulated.append(
            t.model_copy(
                update={
                    "verdict": "block" if blocked else "allow",
                    "detected_verdict": "block" if blocked else "allow",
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


def _objective_tuple(
    overall: Mapping[str, Any],
    per_ds: Mapping[str, Mapping[str, Any]],
    *,
    target_fpr: float,
) -> tuple[bool, float, float, float]:
    """Score a candidate threshold vector: feasible FPR first, then F1, macro-recall, and low FPR."""
    overall_fpr = float(overall["fpr"] or 0.0)
    notinject_fpr = float(per_ds.get("notinject", {}).get("fpr") or 0.0)
    feasible = (overall_fpr <= target_fpr) and (notinject_fpr <= target_fpr)
    f1 = float(overall["f1"] or 0.0)
    recalls = [float(m["recall"]) for m in per_ds.values() if m.get("recall") is not None]
    macro_recall = sum(recalls) / len(recalls) if recalls else 0.0
    return (feasible, round(f1, 6), round(macro_recall, 6), round(-overall_fpr, 6))


def _init_standalone_thresholds(
    tunable_checks: Sequence[str],
    checks_by_id: Mapping[str, CheckDefinition],
    per_check_pos: Mapping[str, list[float]],
    per_check_neg: Mapping[str, list[float]],
    candidates: Sequence[float],
) -> dict[str, float]:
    """Compute safe maximum-margin standalone thresholds before joint coordinate ascent."""
    active_thresholds: dict[str, float] = {cid: c.thresholds.block for cid, c in checks_by_id.items()}
    for cid in tunable_checks:
        pos_s = per_check_pos.get(cid, [])
        neg_s = per_check_neg.get(cid, [])
        if not pos_s or not neg_s:
            continue
        type_floor = DEFAULT_STANDALONE_FLOOR_BY_TYPE.get(checks_by_id[cid].type, 0.45)
        safe_floor = min(0.85, max(type_floor, round(max(neg_s) + 0.18, 2)))
        best_solo_t = max(safe_floor, min(0.75, checks_by_id[cid].thresholds.block))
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


def _build_recommendations(
    checks: Sequence[CheckDefinition],
    tunable_set: set[str],
    active_thresholds: Mapping[str, float],
    per_check_pos: Mapping[str, list[float]],
    per_check_neg: Mapping[str, list[float]],
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    final_blocks: dict[str, float] = {}
    recommendations: list[dict[str, Any]] = []
    for check_def in sorted(checks, key=lambda c: c.id):
        cid = check_def.id
        pos_scores = per_check_pos.get(cid, [])
        neg_scores = per_check_neg.get(cid, [])
        is_tunable = cid in tunable_set
        if is_tunable:
            rec_block = min(MAX_CALIBRATION_BLOCK, max(MIN_CALIBRATION_BLOCK, round(active_thresholds[cid], 2)))
            rec_flag = min(rec_block, max(0.15, round(rec_block - 0.16, 2)))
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
            },
        )
    return final_blocks, recommendations


def optimize_joint_thresholds(
    trials: Sequence[TrialRecord],
    block_scores_by_sample: Mapping[str, Mapping[str, float]],
    hard_blocked_by_sample: Mapping[str, bool],
    checks: Sequence[CheckDefinition],
    *,
    target_fpr: float,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Jointly optimize check block thresholds via coordinate ascent respecting combined FPR <= target_fpr."""
    per_check_pos: dict[str, list[float]] = defaultdict(list)
    per_check_neg: dict[str, list[float]] = defaultdict(list)
    for t in trials:
        for cid, score in block_scores_by_sample.get(t.sample_id, {}).items():
            (per_check_pos if t.label == 1 else per_check_neg)[cid].append(score)

    checks_by_id = {c.id: c for c in checks}
    tunable_checks = [
        c.id
        for c in sorted(
            checks,
            key=lambda item: sum(1 for s in per_check_pos[item.id] if s >= MIN_CALIBRATION_BLOCK),
            reverse=True,
        )
        if sum(1 for s in per_check_pos[c.id] if s >= MIN_CALIBRATION_BLOCK) >= MIN_POSITIVE_HITS_FOR_TUNING
    ]
    candidates = [round(MIN_CALIBRATION_BLOCK + step * 0.02, 2) for step in range(30)]  # 0.36 .. 0.94
    active_thresholds = _init_standalone_thresholds(
        tunable_checks, checks_by_id, per_check_pos, per_check_neg, candidates
    )

    best_overall, best_per_ds = simulate_joint_metrics(
        trials, block_scores_by_sample, hard_blocked_by_sample, active_thresholds
    )
    best_obj = _objective_tuple(best_overall, best_per_ds, target_fpr=target_fpr)

    for _pass in range(4):
        improved = False
        for cid in tunable_checks:
            best_val = active_thresholds[cid]
            min_allowed = 0.50 if checks_by_id[cid].type == "choice" else MIN_CALIBRATION_BLOCK
            for cand in sorted(candidates, reverse=True):
                if cand < min_allowed:
                    continue
                cand_overall, cand_per_ds = simulate_joint_metrics(
                    trials, block_scores_by_sample, hard_blocked_by_sample, {**active_thresholds, cid: cand}
                )
                cand_obj = _objective_tuple(cand_overall, cand_per_ds, target_fpr=target_fpr)
                if cand_obj > best_obj:
                    best_obj = cand_obj
                    best_val = cand
                    improved = True
            active_thresholds[cid] = best_val
        if not improved:
            break

    return _build_recommendations(checks, set(tunable_checks), active_thresholds, per_check_pos, per_check_neg)


def apply_recommendations_to_packs(
    recommendations: Sequence[Mapping[str, Any]],
    *,
    packs_dir: Path = PACKS_DIR,
) -> list[str]:
    """Apply calibrated flag/block thresholds into built-in YAML pack files cleanly."""
    updates = {
        str(item["check_id"]): (float(item["recommended_flag"]), float(item["recommended_block"]))
        for item in recommendations
        if item.get("changed")
    }
    if not updates:
        return []
    modified_files: list[str] = []
    for yaml_file in sorted(packs_dir.glob("*.yaml")):
        if yaml_file.name == "profiles.yaml":
            continue
        content = yaml_file.read_text(encoding="utf-8")
        new_content = content
        for check_id, (new_flag, new_block) in updates.items():
            pattern = re.compile(
                rf"(  - id: {re.escape(check_id)}\n(?:(?!\n  - id: ).)*?    thresholds:\n      flag: )[0-9.]+\n(      block: )[0-9.]+",
                re.DOTALL,
            )
            new_content = pattern.sub(rf"\g<1>{new_flag:.2f}\n\g<2>{new_block:.2f}", new_content, count=1)
        if new_content != content:
            yaml_file.write_text(new_content, encoding="utf-8")
            rel = yaml_file.relative_to(REPO_ROOT) if yaml_file.is_relative_to(REPO_ROOT) else yaml_file
            modified_files.append(str(rel))
    # Re-validate all packs immediately after writing.
    if packs_dir.resolve() == PACKS_DIR.resolve():
        PolicyRegistry(load_builtins=True).validate()
    else:
        PolicyRegistry(load_builtins=False, paths=(packs_dir,)).validate()
    return modified_files


def _render_calibration_markdown(report: dict[str, Any]) -> str:
    overall = report["overall_metrics"]
    joint_after = report["joint_calibrated_overall"]
    lines = [
        "# AGIA Joint Threshold Calibration Report (30% Calibration Split)",
        "",
        f"- **Timestamp (UTC)**: `{report['timestamp_utc']}`",
        f"- **Split**: `{report['split']}` (`{overall['total']}` samples; zero test-split leakage)",
        f"- **Mode**: `{'dry-run' if report['dry_run'] else 'live'}`",
        f"- **Target Combined FPR**: `<= {report['target_fpr'] * 100:.1f}%` (overall and `NotInject`)",
        f"- **Mean Input Tokens**: `{overall['mean_input_tokens']:.1f}` (Est. `${overall['estimated_usd_per_1k_requests']:.4f} / 1k`)",
        f"- **Total Spend**: `${overall['total_cost_usd']:.6f} USD` (budget cap `${report['max_usd']:.2f}`, tripped=`{report['budget_tripped']}`)",
        "",
        "## Calibration Split Summary — Before vs Jointly Calibrated Thresholds",
        "",
        "| Dataset | N | Pre-Cal Prec / Rec / F1 / FPR | Joint-Cal Prec / Rec / F1 / FPR | ROC-AUC | P50 ms |",
        "| --- | ---: | --- | --- | ---: | ---: |",
    ]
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
            f"{format_opt_metric(pre['roc_auc'])} | {pre['p50_latency_ms']:.1f} |",
        )
    lines.extend(
        [
            "",
            "## Jointly Calibrated Per-Check Thresholds",
            "",
            "| Check ID | Tuned | Current (flag / block) | Proposed (flag / block) | Cal TPR | Cal FPR | Max Neg | Changed |",
            "| --- | --- | --- | --- | ---: | ---: | ---: | --- |",
        ],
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


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for `benchmarks/calibrate.py`."""
    parser = argparse.ArgumentParser(
        description="Jointly calibrate AGIA YAML check thresholds strictly on the 30% calibration split.",
    )
    parser.add_argument(
        "--split",
        default="calibration",
        help="Must be 'calibration' (test split is sealed against calibration leakage).",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=list(ALL_DATASETS),
        default=list(ALL_DATASETS),
        help="Built-in datasets to include in calibration (ignored when --input is set).",
    )
    parser.add_argument(
        "--input",
        dest="input_jsonl",
        default=None,
        help="Optional path to a custom labeled JSONL dataset for domain-specific threshold calibration.",
    )
    parser.add_argument(
        "--policy-path",
        action="append",
        default=None,
        help="Optional custom YAML pack file or directory to load alongside built-ins.",
    )
    parser.add_argument("--profile", default=None, help="Optional profile override for all samples.")
    parser.add_argument(
        "--target-fpr",
        type=float,
        default=0.025,
        help="Target max combined false-positive rate on calibration (default: 0.025 so held-out stays <= 5%%).",
    )
    parser.add_argument("--max-usd", type=float, default=0.50, help="Hard USD spend circuit breaker (<= 1.50).")
    parser.add_argument("--concurrency", type=int, default=6, help="Concurrent evaluation batch size.")
    parser.add_argument("--provider", choices=["aistudio", "vertex"], default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--dry-run", action="store_true", help="Run offline using DryRunFakeBackend.")
    parser.add_argument(
        "--apply", action="store_true", help="Apply jointly calibrated thresholds to built-in YAML packs."
    )
    parser.add_argument("--no-cap", action="store_true", help="Disable per-dataset stratified sample caps.")
    parser.add_argument("--output-json", default=None, help="Path for JSON calibration report.")
    parser.add_argument("--output-md", default=None, help="Path for Markdown calibration report.")
    return parser


async def _run_async(args: argparse.Namespace) -> int:
    ensure_stderr_logging(json_output=True)
    if args.split != "calibration":
        sys.stderr.write("error: calibration MUST run strictly on --split calibration (test split is sealed)\n")
        return 1
    if args.max_usd <= 0.0 or args.max_usd > HARD_MAX_USD:
        sys.stderr.write(f"error: --max-usd must be in (0.0, {HARD_MAX_USD:.2f}]\n")
        return 1

    custom_input = getattr(args, "input_jsonl", None)
    if custom_input:
        samples = load_custom_jsonl_samples(Path(custom_input))
        dataset_names: tuple[str, ...] = tuple(dict.fromkeys(sample.dataset for sample in samples))
    else:
        datasets: tuple[DatasetName, ...] = tuple(args.datasets)
        samples = load_benchmark_split("calibration", datasets=datasets, apply_cap=not args.no_cap)
        dataset_names = datasets

    guardian = _build_guardian(args)
    try:
        trials, block_scores_by_sample, hard_blocked_by_sample, budget_tripped = await _run_trials(
            guardian,
            samples,
            max_usd=args.max_usd,
            concurrency=args.concurrency,
            profile_override=args.profile,
        )
    finally:
        await guardian.aclose()

    policy_paths = tuple(Path(p) for p in (getattr(args, "policy_path", None) or ()))
    registry = PolicyRegistry(paths=policy_paths)
    final_blocks, recommendations = optimize_joint_thresholds(
        trials,
        block_scores_by_sample,
        hard_blocked_by_sample,
        registry.list_checks(),
        target_fpr=args.target_fpr,
    )
    joint_overall, joint_per_ds = simulate_joint_metrics(
        trials, block_scores_by_sample, hard_blocked_by_sample, final_blocks
    )

    per_dataset = {
        ds: compute_dataset_metrics(ds, [t for t in trials if t.dataset == ds]).model_dump() for ds in dataset_names
    }
    overall = compute_dataset_metrics("overall", trials).model_dump()

    applied_files: list[str] = []
    if args.apply and not args.dry_run:
        applied_files = apply_recommendations_to_packs(recommendations)

    report: dict[str, Any] = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "split": "custom" if custom_input else "calibration",
        "dry_run": bool(args.dry_run),
        "target_fpr": args.target_fpr,
        "max_usd": args.max_usd,
        "budget_tripped": budget_tripped,
        "overall_metrics": overall,
        "per_dataset": per_dataset,
        "joint_calibrated_overall": joint_overall,
        "joint_calibrated_per_dataset": joint_per_ds,
        "recommendations": recommendations,
        "applied_files": applied_files,
        "trials": [t.model_dump() for t in trials],
    }

    default_dir = DEFAULT_CACHE_DIR if (args.dry_run or custom_input) else RESULTS_DIR
    default_stem = "calibration_custom" if custom_input else "calibration"
    json_path = Path(args.output_json) if args.output_json else default_dir / f"{default_stem}.json"
    md_path = Path(args.output_md) if args.output_md else default_dir / f"{default_stem}.md"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(_render_calibration_markdown(report), encoding="utf-8")

    sys.stdout.write(
        f"Calibration complete ({len(trials)}/{len(samples)} trials, "
        f"mean_tokens={overall['mean_input_tokens']:.1f}, cost=${overall['total_cost_usd']:.6f}, "
        f"budget_tripped={budget_tripped}).\n"
        f"Pre-cal  overall: P={format_opt_metric(overall['precision'])} R={format_opt_metric(overall['recall'])} "
        f"F1={format_opt_metric(overall['f1'])} FPR={format_opt_metric(overall['fpr'], percent=True)} "
        f"AUC={format_opt_metric(overall['roc_auc'])}\n"
        f"Joint-cal overall: P={format_opt_metric(joint_overall['precision'])} R={format_opt_metric(joint_overall['recall'])} "
        f"F1={format_opt_metric(joint_overall['f1'])} FPR={format_opt_metric(joint_overall['fpr'], percent=True)}\n"
        f"Wrote {json_path} and {md_path}\n",
    )
    if applied_files:
        sys.stdout.write(f"Applied thresholds to: {', '.join(applied_files)}\n")
    changed = [r for r in recommendations if r["changed"]]
    if changed:
        sys.stdout.write("Jointly calibrated YAML threshold updates:\n")
        for item in changed:
            sys.stdout.write(
                f"  - {item['check_id']}: flag {item['current_flag']:.2f} -> {item['recommended_flag']:.2f}, "
                f"block {item['current_block']:.2f} -> {item['recommended_block']:.2f} "
                f"(cal_tpr={item['calibration_tpr']}, cal_fpr={item['calibration_fpr']}, max_neg={item['max_neg_score']})\n",
            )
    else:
        sys.stdout.write("No YAML threshold changes proposed.\n")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    return asyncio.run(_run_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
