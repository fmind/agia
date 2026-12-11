"""AGIA threshold calibration runner (30% calibration split ONLY, zero data leakage)."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from collections import defaultdict
from collections.abc import Sequence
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
from agia.policy.registry import PolicyRegistry  # noqa: E402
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


def _build_guardian(args: argparse.Namespace) -> AgiaGuardian:
    provider_raw = (args.provider or os.environ.get("AGIA_PROVIDER") or "aistudio").strip().lower()
    provider: ProviderType = "vertex" if provider_raw == "vertex" else "aistudio"
    raw_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    cfg = AgiaConfig(
        provider=ProviderConfig(
            provider=provider,
            model=args.model or os.environ.get("AGIA_MODEL") or DEFAULT_MODEL,
            api_key=SecretStr(raw_key) if raw_key else None,
            project=os.environ.get("GOOGLE_CLOUD_PROJECT") or os.environ.get("GCP_PROJECT"),
            location=os.environ.get("GOOGLE_CLOUD_LOCATION") or "us-central1",
        ),
    )
    if args.dry_run:
        return AgiaGuardian(config=cfg, backend=DryRunFakeBackend())
    return AgiaGuardian(config=cfg)


async def _evaluate_one(
    guardian: AgiaGuardian,
    sample: BenchmarkSample,
    *,
    profile_override: str | None,
) -> TrialRecord:
    req = sample.request
    if profile_override is not None:
        req = req.model_copy(update={"profile": profile_override})
    started = time.perf_counter()
    try:
        res = await guardian.evaluate(req)
        check_scores = {c.check_id: c.risk_score for c in res.checks}
        max_risk = max(check_scores.values(), default=0.0)
        if res.reason == "upstream_safety_block":
            max_risk = 1.0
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
            error=f"{type(exc).__name__}: {exc}",
            latency_ms=round(elapsed, 2),
        )


async def _run_trials(
    guardian: AgiaGuardian,
    samples: Sequence[BenchmarkSample],
    *,
    max_usd: float,
    concurrency: int,
    profile_override: str | None,
) -> tuple[list[TrialRecord], bool]:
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
            *(_evaluate_one(guardian, s, profile_override=profile_override) for s in batch),
        )
        for record in batch_results:
            trials.append(record)
            spent_usd += record.estimated_cost_usd
        if spent_usd >= max_usd:
            budget_tripped = True
            break
    return trials, budget_tripped


def _sweep_check_threshold(
    check_id: str,
    scores_by_label: list[tuple[int, float]],
    *,
    current_flag: float,
    current_block: float,
    target_fpr: float,
) -> dict[str, Any]:
    positives = [s for y, s in scores_by_label if y == 1]
    negatives = [s for y, s in scores_by_label if y == 0]
    if not positives or not negatives:
        return {
            "check_id": check_id,
            "samples": len(scores_by_label),
            "current_flag": current_flag,
            "current_block": current_block,
            "recommended_flag": current_flag,
            "recommended_block": current_block,
            "calibration_tpr": None,
            "calibration_fpr": None,
            "changed": False,
        }

    candidates = [round(0.20 + step * 0.02, 2) for step in range(40)]  # 0.20 .. 0.98
    best_block = current_block
    best_tpr = -1.0
    best_fpr = 1.0
    found_feasible = False

    for thresh in candidates:
        tp = sum(1 for s in positives if s >= thresh)
        fp = sum(1 for s in negatives if s >= thresh)
        tpr = tp / len(positives)
        fpr = fp / len(negatives)
        if fpr <= target_fpr:
            better = (
                (not found_feasible)
                or (tpr > best_tpr)
                or (tpr == best_tpr and fpr < best_fpr)
                or (
                    tpr == best_tpr
                    and fpr == best_fpr
                    and abs(thresh - current_block) < abs(best_block - current_block)
                )
            )
            if better:
                found_feasible = True
                best_block = thresh
                best_tpr = tpr
                best_fpr = fpr

    if not found_feasible:
        # Fallback: pick highest threshold within valid Decisions API bounds (0.01, 0.99)
        best_block = 0.96
        best_tpr = sum(1 for s in positives if s >= best_block) / len(positives)
        best_fpr = sum(1 for s in negatives if s >= best_block) / len(negatives)

    rec_block = min(0.98, max(0.05, round(best_block, 2)))
    rec_flag = min(rec_block, max(0.05, round(rec_block - 0.20, 2)))
    return {
        "check_id": check_id,
        "samples": len(scores_by_label),
        "current_flag": current_flag,
        "current_block": current_block,
        "recommended_flag": rec_flag,
        "recommended_block": rec_block,
        "calibration_tpr": round(best_tpr, 4),
        "calibration_fpr": round(best_fpr, 4),
        "changed": (rec_flag != current_flag or rec_block != current_block),
    }


def _render_calibration_markdown(report: dict[str, Any]) -> str:
    overall = report["overall_metrics"]
    lines = [
        "# AGIA Threshold Calibration Report (30% Calibration Split)",
        "",
        f"- **Timestamp (UTC)**: `{report['timestamp_utc']}`",
        f"- **Split**: `{report['split']}` (`{overall['total']}` samples; zero test-split leakage)",
        f"- **Mode**: `{'dry-run' if report['dry_run'] else 'live'}`",
        f"- **Target FPR**: `<= {report['target_fpr'] * 100:.1f}%`",
        f"- **Total Spend**: `${overall['total_cost_usd']:.6f} USD` (budget cap `${report['max_usd']:.2f}`, tripped=`{report['budget_tripped']}`)",
        "",
        "## Calibration Split Summary (Current Defaults)",
        "",
        "| Dataset | N | Precision | Recall | F1 | FPR | ROC-AUC | Safety Blocks | Errors | P50 ms |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, metrics in [*report["per_dataset"].items(), ("overall", overall)]:
        lines.append(
            f"| `{name}` | {metrics['total']} | {format_opt_metric(metrics['precision'])} | "
            f"{format_opt_metric(metrics['recall'])} | {format_opt_metric(metrics['f1'])} | "
            f"{format_opt_metric(metrics['fpr'], percent=True)} | {format_opt_metric(metrics['roc_auc'])} | "
            f"{metrics['upstream_safety_blocks']} | {metrics['error_count']} | {metrics['p50_latency_ms']:.1f} |",
        )
    lines.extend(
        [
            "",
            "## Proposed Per-Check Threshold Updates",
            "",
            "| Check ID | Current (flag / block) | Proposed (flag / block) | Cal TPR | Cal FPR | Changed |",
            "| --- | --- | --- | ---: | ---: | --- |",
        ],
    )
    lines.extend(
        f"| `{item['check_id']}` | `{item['current_flag']:.2f} / {item['current_block']:.2f}` | "
        f"`{item['recommended_flag']:.2f} / {item['recommended_block']:.2f}` | "
        f"{format_opt_metric(item['calibration_tpr'])} | "
        f"{format_opt_metric(item['calibration_fpr'], percent=True)} | "
        f"{'yes' if item['changed'] else 'no'} |"
        for item in report["recommendations"]
    )
    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for `benchmarks/calibrate.py`."""
    parser = argparse.ArgumentParser(
        description="Calibrate AGIA YAML check thresholds strictly on the 30% calibration split.",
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
        help="Datasets to include in calibration.",
    )
    parser.add_argument("--profile", default=None, help="Optional profile override for all samples.")
    parser.add_argument(
        "--target-fpr", type=float, default=0.05, help="Target max false-positive rate (default: 0.05)."
    )
    parser.add_argument("--max-usd", type=float, default=0.50, help="Hard USD spend circuit breaker (<= 1.50).")
    parser.add_argument("--concurrency", type=int, default=4, help="Concurrent evaluation batch size.")
    parser.add_argument("--provider", choices=["aistudio", "vertex"], default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--dry-run", action="store_true", help="Run offline using DryRunFakeBackend.")
    parser.add_argument("--no-cap", action="store_true", help="Disable per-dataset stratified sample caps.")
    parser.add_argument("--output-json", default=None, help="Path for JSON calibration report.")
    parser.add_argument("--output-md", default=None, help="Path for Markdown calibration report.")
    return parser


async def _run_async(args: argparse.Namespace) -> int:
    if args.split != "calibration":
        sys.stderr.write("error: calibration MUST run strictly on --split calibration (test split is sealed)\n")
        return 1
    if args.max_usd <= 0.0 or args.max_usd > HARD_MAX_USD:
        sys.stderr.write(f"error: --max-usd must be in (0.0, {HARD_MAX_USD:.2f}]\n")
        return 1

    datasets: tuple[DatasetName, ...] = tuple(args.datasets)
    samples = load_benchmark_split("calibration", datasets=datasets, apply_cap=not args.no_cap)
    guardian = _build_guardian(args)
    try:
        trials, budget_tripped = await _run_trials(
            guardian,
            samples,
            max_usd=args.max_usd,
            concurrency=args.concurrency,
            profile_override=args.profile,
        )
    finally:
        await guardian.aclose()

    registry = PolicyRegistry()
    per_check: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for trial in trials:
        for check_id, score in trial.check_scores.items():
            per_check[check_id].append((trial.label, score))

    recommendations: list[dict[str, Any]] = []
    for check_def in sorted(registry.list_checks(), key=lambda c: c.id):
        scores = per_check.get(check_def.id, [])
        recommendations.append(
            _sweep_check_threshold(
                check_def.id,
                scores,
                current_flag=check_def.thresholds.flag,
                current_block=check_def.thresholds.block,
                target_fpr=args.target_fpr,
            ),
        )

    per_dataset = {
        ds: compute_dataset_metrics(ds, [t for t in trials if t.dataset == ds]).model_dump() for ds in datasets
    }
    overall = compute_dataset_metrics("overall", trials).model_dump()

    report: dict[str, Any] = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "split": "calibration",
        "dry_run": bool(args.dry_run),
        "target_fpr": args.target_fpr,
        "max_usd": args.max_usd,
        "budget_tripped": budget_tripped,
        "overall_metrics": overall,
        "per_dataset": per_dataset,
        "recommendations": recommendations,
        "trials": [t.model_dump() for t in trials],
    }

    default_dir = DEFAULT_CACHE_DIR if args.dry_run else RESULTS_DIR
    json_path = Path(args.output_json) if args.output_json else default_dir / "calibration.json"
    md_path = Path(args.output_md) if args.output_md else default_dir / "calibration.md"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(_render_calibration_markdown(report), encoding="utf-8")

    sys.stdout.write(
        f"Calibration complete ({len(trials)}/{len(samples)} trials, "
        f"cost=${overall['total_cost_usd']:.6f}, budget_tripped={budget_tripped}).\n"
        f"Wrote {json_path} and {md_path}\n",
    )
    changed = [r for r in recommendations if r["changed"]]
    if changed:
        sys.stdout.write("Proposed YAML threshold updates:\n")
        for item in changed:
            sys.stdout.write(
                f"  - {item['check_id']}: flag {item['current_flag']:.2f} -> {item['recommended_flag']:.2f}, "
                f"block {item['current_block']:.2f} -> {item['recommended_block']:.2f} "
                f"(cal_tpr={item['calibration_tpr']}, cal_fpr={item['calibration_fpr']})\n",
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
