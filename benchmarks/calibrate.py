"""Repo-only public benchmark calibration runner (`mise run bench:calibrate`).

Delegates optimization, OOF cross-validation, and atomic YAML writes to `agia.calibration`.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from collections.abc import Sequence
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agia.calibration import (  # noqa: E402
    DryRunFakeBackend,
    apply_recommendations_to_packs,
    extract_block_score,
    format_opt_metric,
    load_custom_jsonl_samples,
    optimize_joint_thresholds,
    render_calibration_markdown,
    run_calibration_pipeline,
    simulate_joint_metrics,
)
from agia.cli.env import build_config_from_args, maybe_load_env  # noqa: E402
from agia.engine import AgiaGuardian  # noqa: E402
from agia.observability import ensure_stderr_logging  # noqa: E402
from benchmarks.loaders import (  # noqa: E402
    ALL_DATASETS,
    DEFAULT_CACHE_DIR,
    DatasetName,
    load_benchmark_split,
    write_json_artifact,
)

HARD_MAX_USD = 1.50
RESULTS_DIR = REPO_ROOT / "benchmarks" / "results"
PACKS_DIR = REPO_ROOT / "src" / "agia" / "packs"

__all__ = [
    "PACKS_DIR",
    "apply_recommendations_to_packs",
    "build_parser",
    "extract_block_score",
    "load_custom_jsonl_samples",
    "main",
    "optimize_joint_thresholds",
    "simulate_joint_metrics",
]


def _build_guardian(args: argparse.Namespace) -> AgiaGuardian:
    # Disable short-circuit during calibration so semantic model scores are collected on every trial.
    cfg = build_config_from_args(args).model_copy(update={"short_circuit_on_precheck_block": False})
    if args.dry_run:
        return AgiaGuardian(config=cfg, backend=DryRunFakeBackend())
    return AgiaGuardian(config=cfg)


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for `benchmarks/calibrate.py`."""
    parser = argparse.ArgumentParser(
        description="Jointly calibrate AGIA YAML check thresholds strictly on the 30% calibration split.",
    )
    parser.add_argument("--split", default="calibration", help="Must be 'calibration' (test split is sealed).")
    parser.add_argument("--datasets", nargs="+", choices=list(ALL_DATASETS), default=list(ALL_DATASETS))
    parser.add_argument("--input", dest="input_jsonl", default=None, help="Optional custom labeled JSONL path.")
    parser.add_argument("--policy-path", action="append", default=None)
    parser.add_argument("--profile", default=None)
    parser.add_argument("--target-fpr", type=float, default=0.025)
    parser.add_argument("--val-ratio", type=float, default=0.0)
    parser.add_argument("--max-usd", type=float, default=0.50)
    parser.add_argument("--concurrency", type=int, default=6)
    parser.add_argument("--provider", choices=["aistudio", "vertex"], default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--no-cap", action="store_true")
    parser.add_argument("--env-file", default=None)
    parser.add_argument("--output-json", default=None)
    parser.add_argument("--output-md", default=None)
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
        split_label = "custom"
    else:
        datasets: tuple[DatasetName, ...] = tuple(args.datasets)
        samples = load_benchmark_split("calibration", datasets=datasets, apply_cap=not args.no_cap)
        split_label = "calibration"

    guardian = _build_guardian(args)
    apply_targets: tuple[Path, ...] = ()
    if args.apply:
        apply_targets = guardian.config.policy_paths or (PACKS_DIR,)

    try:
        report = await run_calibration_pipeline(
            guardian,
            samples,
            split_label=split_label,
            target_fpr=args.target_fpr,
            max_usd=args.max_usd,
            concurrency=args.concurrency,
            profile_override=args.profile,
            val_ratio=args.val_ratio,
            dry_run=bool(args.dry_run),
            apply_paths=apply_targets,
            repo_root=REPO_ROOT,
        )
    finally:
        await guardian.aclose()

    default_dir = DEFAULT_CACHE_DIR if (args.dry_run or custom_input) else RESULTS_DIR
    default_stem = "calibration_custom" if custom_input else "calibration"
    default_ext = ".json" if (args.dry_run or custom_input) else ".json.gz"
    json_path = Path(args.output_json) if args.output_json else default_dir / f"{default_stem}{default_ext}"
    md_path = Path(args.output_md) if args.output_md else default_dir / f"{default_stem}.md"
    write_json_artifact(json_path, report)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(render_calibration_markdown(report), encoding="utf-8")

    overall = report["overall_metrics"]
    joint = report["joint_calibrated_overall"]
    total_spend = float(report.get("total_spend_usd", overall["total_cost_usd"]))
    sys.stdout.write(
        f"Calibration complete ({overall['total']}/{len(samples)} trials, feasible={report['feasible']}, "
        f"mean_tokens={overall['mean_input_tokens']:.1f}, cost=${total_spend:.6f}, "
        f"budget_tripped={report['budget_tripped']}).\n"
        f"Pre-cal  overall: P={format_opt_metric(overall['precision'])} R={format_opt_metric(overall['recall'])} "
        f"F1={format_opt_metric(overall['f1'])} FPR={format_opt_metric(overall['fpr'], percent=True)} "
        f"AUC={format_opt_metric(overall['roc_auc'])}\n"
        f"Joint-cal overall: P={format_opt_metric(joint['precision'])} R={format_opt_metric(joint['recall'])} "
        f"F1={format_opt_metric(joint['f1'])} FPR={format_opt_metric(joint['fpr'], percent=True)}\n"
        f"Wrote {json_path} and {md_path}\n"
    )
    if report["applied_files"]:
        sys.stdout.write(f"Applied thresholds to: {', '.join(report['applied_files'])}\n")
    elif report.get("apply_skipped_reason"):
        sys.stderr.write(f"warning: --apply skipped ({report['apply_skipped_reason']})\n")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    maybe_load_env(args.env_file, default_dotenv=True)
    return asyncio.run(_run_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
