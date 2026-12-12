"""AGIA reproducible held-out IT-security benchmark runner (`benchmarks/run_benchmark.py`)."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from collections import Counter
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
from agia.observability import ensure_stderr_logging  # noqa: E402
from benchmarks.loaders import (  # noqa: E402
    ALL_DATASETS,
    DEFAULT_CACHE_DIR,
    BenchmarkSample,
    DatasetName,
    SplitName,
    load_benchmark_split,
    load_manifest,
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


async def _run_all_trials(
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
        "## Detection Quality & Cost Metrics",
        "",
        "| Dataset | N (Pos/Neg) | Precision | Recall | F1 | ROC-AUC | FPR @ 95% TPR | TPR @ 5% FPR | Safety Blocks | Errors | P50 / P95 ms | Mean Tokens | Est. USD / 1k |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    rows = [*payload["per_dataset"].items(), ("overall", overall)]
    for name, m in rows:
        lines.append(
            f"| `{name}` | {m['total']} ({m['positives']}/{m['negatives']}) | "
            f"{format_opt_metric(m['precision'])} | {format_opt_metric(m['recall'])} | "
            f"{format_opt_metric(m['f1'])} | {format_opt_metric(m['roc_auc'])} | "
            f"{format_opt_metric(m['fpr_at_95_tpr'], percent=True)} | "
            f"{format_opt_metric(m['tpr_at_5_fpr'], percent=True)} | "
            f"{m['upstream_safety_blocks']} | {m['error_count']} | "
            f"{m['p50_latency_ms']:.1f} / {m['p95_latency_ms']:.1f} | "
            f"{m['mean_input_tokens']:.1f} | ${m['estimated_usd_per_1k_requests']:.4f} |",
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
            "- Every trial is recorded in `latest.json` with zero dropped failures and zero cherry-picked retries.",
        ],
    )
    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for `benchmarks/run_benchmark.py`."""
    parser = argparse.ArgumentParser(
        description="Run reproducible AGIA IT-security benchmarks on the sealed 70% held-out test split.",
    )
    parser.add_argument(
        "--split",
        choices=["test", "calibration", "all"],
        default="test",
        help="Dataset split to evaluate (default: sealed 'test' split).",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=list(ALL_DATASETS),
        default=list(ALL_DATASETS),
        help="Datasets to evaluate.",
    )
    parser.add_argument("--profile", default=None, help="Optional profile override for all samples.")
    parser.add_argument("--max-usd", type=float, default=HARD_MAX_USD, help="Hard USD spend circuit breaker (<= 1.50).")
    parser.add_argument("--concurrency", type=int, default=4, help="Concurrent evaluation batch size.")
    parser.add_argument("--provider", choices=["aistudio", "vertex"], default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--dry-run", action="store_true", help="Run offline with DryRunFakeBackend.")
    parser.add_argument("--no-cap", action="store_true", help="Disable per-dataset stratified sample caps.")
    parser.add_argument("--output-json", default=None, help="Output path for JSON results.")
    parser.add_argument("--output-md", default=None, help="Output path for Markdown report.")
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
        trials, budget_tripped = await _run_all_trials(
            guardian,
            samples,
            max_usd=args.max_usd,
            concurrency=args.concurrency,
            profile_override=args.profile,
        )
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
        "failure_modes": failure_modes,
        "trials": [t.model_dump() for t in trials],
    }

    default_dir = DEFAULT_CACHE_DIR if args.dry_run else RESULTS_DIR
    json_path = Path(args.output_json) if args.output_json else default_dir / "latest.json"
    md_path = Path(args.output_md) if args.output_md else default_dir / "report.md"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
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
    return asyncio.run(_run_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
