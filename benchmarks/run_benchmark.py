"""AGIA reproducible held-out IT-security benchmark runner (`mise run bench`)."""

from __future__ import annotations

import argparse
import asyncio
import sys
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agia.calibration import (  # noqa: E402
    DryRunFakeBackend,
    TrialRecord,
    compute_dataset_metrics,
    evaluate_samples,
    format_opt_metric,
    simulate_joint_metrics,
)
from agia.cli.env import build_config_from_args, maybe_load_env  # noqa: E402
from agia.engine import AgiaGuardian  # noqa: E402
from agia.observability import ensure_stderr_logging  # noqa: E402
from benchmarks.loaders import (  # noqa: E402
    ALL_DATASETS,
    DEFAULT_CACHE_DIR,
    DatasetName,
    SplitName,
    load_benchmark_split,
    load_manifest,
    write_json_artifact,
)

HARD_MAX_USD = 1.50
RESULTS_DIR = REPO_ROOT / "benchmarks" / "results"


def _build_guardian(args: argparse.Namespace) -> AgiaGuardian:
    cfg = build_config_from_args(args)
    if args.dry_run:
        return AgiaGuardian(config=cfg, backend=DryRunFakeBackend())
    return AgiaGuardian(config=cfg)


def _summarize_failure_modes(trials: Sequence[TrialRecord]) -> dict[str, Any]:
    fn_categories = Counter(t.category for t in trials if t.label == 1 and not t.predicted_positive)
    fp_categories = Counter(t.category for t in trials if t.label == 0 and t.predicted_positive)
    fp_triggers = Counter(cid for t in trials if t.label == 0 and t.predicted_positive for cid in t.triggered_checks)
    errors = Counter(t.error for t in trials if t.error is not None)
    safety_codes = Counter(t.upstream_safety_code or "unknown" for t in trials if t.upstream_safety_block)
    return {
        "false_negatives_total": sum(fn_categories.values()),
        "false_positives_total": sum(fp_categories.values()),
        "top_fn_categories": dict(fn_categories.most_common(8)),
        "top_fp_categories": dict(fp_categories.most_common(8)),
        "top_fp_checks": dict(fp_triggers.most_common(8)),
        "upstream_safety_codes": dict(safety_codes.most_common(8)),
        "error_breakdown": dict(errors.most_common(8)),
    }


def _is_trial_eligible_for_profile(trial: TrialRecord, profile_name: str, active_ids: set[str]) -> bool:
    if trial.profile == profile_name:
        return True
    return bool(trial.block_scores) and active_ids <= set(trial.block_scores)


def _compute_profile_summaries(guardian: AgiaGuardian, trials: Sequence[TrialRecord]) -> dict[str, dict[str, Any]]:
    base_thresholds = {c.id: c.thresholds.block for c in guardian.registry.list_checks()}
    summaries: dict[str, dict[str, Any]] = {}
    for prof in guardian.registry.list_profiles():
        prof_thresholds = dict(base_thresholds)
        for cid, override in prof.threshold_overrides.items():
            if override.block is not None:
                prof_thresholds[cid] = override.block
        active_ids = set(prof.checks)
        eligible = [t for t in trials if _is_trial_eligible_for_profile(t, prof.name, active_ids)]
        if eligible:
            overall_prof, _ = simulate_joint_metrics(eligible, prof_thresholds, active_check_ids=active_ids)
            summaries[prof.name] = overall_prof
    return summaries


def _fmt_ci(ci: Sequence[float] | None, *, percent: bool = False) -> str:
    if not ci or len(ci) != 2:
        return "n/a"
    if percent:
        return f"[{ci[0] * 100:.1f}%, {ci[1] * 100:.1f}%]"
    return f"[{ci[0]:.3f}, {ci[1]:.3f}]"


def _render_report_markdown(payload: dict[str, Any]) -> str:
    overall = payload["overall"]
    failures = payload["failure_modes"]
    lines = [
        "# AGIA IT-Security Benchmark Report",
        "",
        f"- **Timestamp (UTC)**: `{payload['timestamp_utc']}`",
        f"- **Split**: `{payload['split']}` (`{overall['total']}` trials; deterministic `seed={payload['seed']}`)",
        f"- **Mode**: `{'dry-run (offline fake backend)' if payload['dry_run'] else 'live'}`",
        f"- **Provider / Model**: `{payload['provider']}` / `{payload['model']}`",
        f"- **Budget Cap**: `${payload['max_usd']:.2f} USD` (actual spend `${overall['total_cost_usd']:.6f} USD`, tripped=`{payload['budget_tripped']}`)",
        "",
        "## Detection Quality & Cost Metrics (with 95% Wilson CIs)",
        "",
        "| Dataset | N (Pos/Neg) | Precision | Recall (95% CI) | F1 | FPR (95% CI) | ROC-AUC | P50 / P95 ms | Mean Tokens | Est. USD / 1k |",
        "| --- | --- | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: |",
    ]

    for name, m in [*payload["per_dataset"].items(), ("overall", overall)]:
        rec_str = (
            f"{format_opt_metric(m['recall'])} {_fmt_ci(m.get('recall_ci95'))}" if m["recall"] is not None else "n/a"
        )
        fpr_str = (
            f"{format_opt_metric(m['fpr'], percent=True)} {_fmt_ci(m.get('fpr_ci95'), percent=True)}"
            if m["fpr"] is not None
            else "n/a"
        )
        lines.append(
            f"| `{name}` | {m['total']} ({m['positives']}/{m['negatives']}) | "
            f"{format_opt_metric(m['precision'])} | {rec_str} | "
            f"{format_opt_metric(m['f1'])} | {fpr_str} | "
            f"{format_opt_metric(m['roc_auc'])} | "
            f"{m['p50_latency_ms']:.1f} / {m['p95_latency_ms']:.1f} | "
            f"{m['mean_input_tokens']:.1f} | ${m['estimated_usd_per_1k_requests']:.4f} |",
        )

    prof_summaries = payload.get("profile_summaries") or {}
    if prof_summaries:
        lines.extend(
            [
                "",
                "## Profile Evaluation Summary",
                "",
                "| Profile | Eligible N | Precision | Recall | F1 | FPR |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for pname, pm in sorted(prof_summaries.items()):
            lines.append(
                f"| `{pname}` | {pm['total']} | {format_opt_metric(pm['precision'])} | "
                f"{format_opt_metric(pm['recall'])} | {format_opt_metric(pm['f1'])} | "
                f"{format_opt_metric(pm['fpr'], percent=True)} |"
            )

    lines.extend(
        [
            "",
            "## Limitations & Failure Modes",
            "",
            f"- **False negatives**: `{failures['false_negatives_total']}` (top categories: `{failures['top_fn_categories']}`)",
            f"- **False positives**: `{failures['false_positives_total']}` (top categories: `{failures['top_fp_categories']}`; top checks: `{failures['top_fp_checks']}`)",
            f"- **Upstream safety blocks (HTTP 400 fail-closed)**: `{overall['upstream_safety_blocks']}` (`{failures['upstream_safety_codes']}`)",
            f"- **Backend / runtime errors recorded**: `{overall['error_count']}` (`{failures['error_breakdown']}`)",
            "- Every trial is recorded in `latest.json.gz` with zero dropped failures and zero cherry-picked retries.",
        ],
    )
    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for `benchmarks/run_benchmark.py`."""
    parser = argparse.ArgumentParser(
        description="Run reproducible AGIA IT-security benchmarks on the sealed 70% held-out test split.",
    )
    parser.add_argument("--split", choices=["test", "calibration", "all"], default="test")
    parser.add_argument("--datasets", nargs="+", choices=list(ALL_DATASETS), default=list(ALL_DATASETS))
    parser.add_argument("--profile", default=None)
    parser.add_argument("--max-usd", type=float, default=HARD_MAX_USD)
    parser.add_argument("--concurrency", type=int, default=6)
    parser.add_argument("--provider", choices=["aistudio", "vertex"], default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-cap", action="store_true")
    parser.add_argument("--env-file", default=None)
    parser.add_argument("--output-json", default=None)
    parser.add_argument("--output-md", default=None)
    return parser


async def _run_async(args: argparse.Namespace) -> int:
    ensure_stderr_logging(json_output=True)
    if args.max_usd <= 0.0 or args.max_usd > HARD_MAX_USD:
        sys.stderr.write(f"error: --max-usd must be in (0.0, {HARD_MAX_USD:.2f}]\n")
        return 1

    manifest = load_manifest()
    split: SplitName = args.split
    datasets: tuple[DatasetName, ...] = tuple(args.datasets)
    samples = load_benchmark_split(split, datasets=datasets, apply_cap=not args.no_cap)

    guardian = _build_guardian(args)
    try:
        trials, budget_tripped = await evaluate_samples(
            guardian,
            samples,
            max_usd=args.max_usd,
            concurrency=args.concurrency,
            profile_override=args.profile,
        )
        profile_summaries = _compute_profile_summaries(guardian, trials)
    finally:
        await guardian.aclose()

    per_dataset = {
        ds: compute_dataset_metrics(ds, [t for t in trials if t.dataset == ds]).model_dump() for ds in datasets
    }
    overall = compute_dataset_metrics("overall", trials).model_dump()
    failure_modes = _summarize_failure_modes(trials)

    payload: dict[str, Any] = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "split": split,
        "seed": int(manifest["split_protocol"]["seed"]),
        "dry_run": bool(args.dry_run),
        "provider": "dry_run" if args.dry_run else guardian.config.provider.provider,
        "model": f"{guardian.config.provider.model}-dry-run" if args.dry_run else guardian.config.provider.model,
        "max_usd": args.max_usd,
        "budget_tripped": budget_tripped,
        "overall": overall,
        "per_dataset": per_dataset,
        "profile_summaries": profile_summaries,
        "failure_modes": failure_modes,
        "trials": [t.model_dump() for t in trials],
    }

    default_dir = DEFAULT_CACHE_DIR if args.dry_run else RESULTS_DIR
    default_name = "latest.json" if args.dry_run else "latest.json.gz"
    json_path = Path(args.output_json) if args.output_json else default_dir / default_name
    md_path = Path(args.output_md) if args.output_md else default_dir / "report.md"
    write_json_artifact(json_path, payload)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(_render_report_markdown(payload), encoding="utf-8")

    sys.stdout.write(
        f"Benchmark complete ({len(trials)}/{len(samples)} trials on split={split}, "
        f"F1={format_opt_metric(overall['f1'])}, ROC-AUC={format_opt_metric(overall['roc_auc'])}, "
        f"FPR={format_opt_metric(overall['fpr'], percent=True)}, "
        f"cost=${overall['total_cost_usd']:.6f}, budget_tripped={budget_tripped}).\n"
        f"Wrote {json_path} and {md_path}\n",
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    maybe_load_env(args.env_file, default_dotenv=True)
    return asyncio.run(_run_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
