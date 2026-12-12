"""Wheel-ready threshold calibration, metrics, and evaluation package for AGIA."""

from __future__ import annotations

from agia.calibration.datasets import load_custom_jsonl_samples, stratified_group_split
from agia.calibration.dry_run import DryRunFakeBackend
from agia.calibration.metrics import (
    CalibrationSample,
    DatasetMetrics,
    TrialRecord,
    compute_dataset_metrics,
    compute_fpr_at_tpr,
    compute_roc_auc,
    compute_tpr_at_fpr,
    format_opt_metric,
    percentile,
    wilson_ci,
)
from agia.calibration.optimizer import (
    DEFAULT_STANDALONE_FLOOR_BY_TYPE,
    MAX_CALIBRATION_BLOCK,
    MIN_CALIBRATION_BLOCK,
    MIN_POSITIVE_HITS_FOR_TUNING,
    cross_validate_thresholds,
    evaluate_samples,
    extract_block_score,
    optimize_joint_thresholds,
    render_calibration_markdown,
    run_calibration_pipeline,
    simulate_joint_metrics,
)
from agia.calibration.packs import apply_recommendations_to_packs

__all__ = [
    "DEFAULT_STANDALONE_FLOOR_BY_TYPE",
    "MAX_CALIBRATION_BLOCK",
    "MIN_CALIBRATION_BLOCK",
    "MIN_POSITIVE_HITS_FOR_TUNING",
    "CalibrationSample",
    "DatasetMetrics",
    "DryRunFakeBackend",
    "TrialRecord",
    "apply_recommendations_to_packs",
    "compute_dataset_metrics",
    "compute_fpr_at_tpr",
    "compute_roc_auc",
    "compute_tpr_at_fpr",
    "cross_validate_thresholds",
    "evaluate_samples",
    "extract_block_score",
    "format_opt_metric",
    "load_custom_jsonl_samples",
    "optimize_joint_thresholds",
    "percentile",
    "render_calibration_markdown",
    "run_calibration_pipeline",
    "simulate_joint_metrics",
    "stratified_group_split",
    "wilson_ci",
]
