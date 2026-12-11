---
name: agia-benchmark
description: "Run AGIA threshold calibration and held-out IT-security benchmarks on Gemini Decision 1 with zero data leakage and strict USD spend caps."
license: Apache-2.0
metadata:
  kind: task
  author: Médéric HURIER (Fmind)
  source: github.com/fmind/agia/tree/main/.agents/skills/agia-benchmark
  created: "2026-12-11"
  updated: "2026-12-11"
---

# AGIA Calibration & Held-Out Benchmarking

Run reproducible IT-security threshold calibration and held-out evaluations against `gemini-decision-1` while enforcing strict train/test separation, full failure accounting, and hard USD circuit breakers. Never include responsible-AI or content-moderation datasets.

## Workflow

1. **Verify live backend connectivity first**: Confirm API key or Vertex ADC configuration without printing secret values.
   ```bash
   uv run --locked agia doctor --live
   ```
1. **Verify dataset manifest and splits**: Inspect `benchmarks/MANIFEST.yaml` to confirm pinned dataset revisions, licenses, and the deterministic `seed=42` split (30% `calibration`, 70% sealed `test`).
1. **Calibrate on the 30% calibration split only**: Run `agia calibrate` strictly on `calibration` examples targeting `FPR <= 5%`, then freeze the resulting thresholds into `src/agia/packs/*.yaml`.
   ```bash
   uv run --locked agia calibrate --split calibration --max-usd 0.50
   ```
1. **Evaluate once on the sealed 70% held-out test split**: After freezing YAML thresholds, run the held-out benchmark once with a hard spend cap (`--max-usd 1.50`).
   ```bash
   uv run --locked agia bench --split test --max-usd 1.50
   ```
1. **Audit every trial and failure mode**: Inspect `benchmarks/results/latest.json` and `benchmarks/results/report.md` for per-dataset and overall `Precision`, `Recall`, `F1`, `ROC-AUC`, `FPR @ 95% TPR`, `TPR @ 5% FPR`, upstream safety 400 blocks, P50/P95 latency, mean input tokens, and estimated USD per 1,000 requests. Document observed limitations honestly.
1. **Verify**: Run secret scanning and offline tests so no keys, raw private payloads, or broken thresholds enter git.
   ```bash
   mise run check:leaks
   mise run test
   ```

## Gotchas

- **Zero data leakage**: Never inspect per-sample errors on the `test` split to adjust prompts or thresholds. Any threshold or prompt change requires re-calibrating on `calibration` only.
- **No cherry-picking**: Record every trial, including `upstream_safety_block` HTTP 400s, retries, and timeouts. Never drop failed trials from reported metrics.
- **Enforce cost caps**: `gemini-decision-1` is billed at `0.10 USD` per 1M input tokens (`0.00 USD` output). Always pass `--max-usd` so runaway loops halt before exceeding budget.
- **Secret hygiene**: Never echo `.env` values or commit `.env` files; load credentials only via explicit `--env-file` or environment variables during `doctor`, `calibrate`, and `bench`.

## Documentation

- [Gemini Decisions API](https://ai.google.dev/gemini-api/docs/decisions-api.md)
- Companion skills: `agia-checks` (YAML check authoring and schema validation).
