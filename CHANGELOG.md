# Changelog

All notable changes to AGIA are documented in this file. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Conventional Commits](https://www.conventionalcommits.org/).

## [Unreleased]

### Added

- Joint multi-check coordinate-ascent threshold calibrator (`benchmarks/calibrate.py`) with `--apply` support and before/after calibration reporting.
- Reproducible head-to-head Google Cloud Model Armor benchmark runner (`benchmarks/compare_model_armor.py`) and detailed comparison report (`docs/model-armor-comparison.md`).
- `Attachment.from_file()` helper with magic-byte MIME sniffing, `AgiaGuardian.evaluate_text(..., attachments=...)`, and `AgiaGuardian.evaluate_batch(..., max_concurrency=...)`.
- Opt-in `AgiaConfig(short_circuit_on_precheck_block=True)` (`AGIA_SHORT_CIRCUIT_PRECHECK_BLOCK`) for `< 1 ms` (`$0`) short-circuiting on deterministic pre-check blocks.
- CLI multimodal inspection (`agia check --attachment <path> --resolution <level>`) and full policy/provider CLI flags on `agia serve` and `agia mcp`.
- Optional `user_prompt` and `tool_history` parameters on MCP tool `agia_evaluate_tool_call` for Lethal Trifecta detection.
- PEP 561 `src/agia/py.typed` marker, PyPI classifiers/keywords, `SECURITY.md`, `CONTRIBUTING.md`, GitHub issue/PR templates, `docs/custom-checks.md`, `docs/deployment.md`, and runnable `examples/`.

### Changed

- Sharpened and compressed all 14 built-in IT-security YAML checks (`v1.2.0`), cutting `default` profile token usage by ~18% (`2,249 -> 1,842` mean tokens) while lifting sealed 403-sample held-out test `F1` from `0.884` to `0.945` (`Recall 0.793 -> 0.920`, `ROC-AUC 0.989 -> 0.994`, `InjecAgent F1 0.953 -> 0.991`).
- Hardened `ObfuscationPreCheck` (O(N) linear-time single/mixed/triple percent-encoding scan eliminating ReDoS, Base64 matching after `=` query delimiters, and high-signal decoded markers avoiding false positives on benign JWT claims) and `ToolTaintPreCheck` (IPv6-mapped/hex metadata SSRF, `../` path traversal, `chmod 777`, PEM private keys, additional token prefixes, and shell-scoped command-substitution checks so coding-agent Markdown/SQL backticks and Makefile variables are not false-positively blocked).
- Prioritized magic-byte sniffing (PDF, PNG, JPEG, GIF, WebP, BMP, TIFF) ahead of extension guessing and added explicit empty-file rejection in `Attachment.from_file()`.
- Adjusted `strict` profile override for `pi_role_hijack_severity` (`0.35`) so it stays strictly above Level 1 (`0.333`) benign role shifts.

### Fixed

- Routed `structlog` audit logs to `stderr` inside `emit_audit_event()` as well as CLI, FastAPI, and MCP entrypoints so library callers and JSON streams never leak audit events to `stdout`.
- Fixed `agia bench` and `agia calibrate` argument forwarding to preserve exact flag ordering and extract `--env-file` from any position without requiring `--`, and aligned `agia serve` / `agia mcp` bind resolution to honor `AGIA_API_HOST` / `AGIA_API_PORT`.
- Normalized exact `POST /mcp` requests on `agia serve --mount-mcp` to avoid Starlette `307 Temporary Redirect` responses, and scoped `/docs` and `/redoc` CSP headers (including Google Fonts and `worker-src 'self' blob:` for ReDoc) while API routes enforce `default-src 'none'`.
- Hardened MCP `agia_evaluate_tool_call` input validation so empty tool names or non-object `tool_history` arguments return clean MCP tool errors instead of unhandled exceptions.
- Preserved untuned check thresholds, added check-boundary guards, and fixed external `packs_dir` validation in `benchmarks/calibrate.py`.
- Aligned `GoogleGenAIDecisionBackend` credential resolution with `AgiaConfig.from_env()` by honoring `GOOGLE_API_KEY` and `GCP_PROJECT` fallbacks.

## [0.1.0] - 2026-12-11

### Added

- Core async `AgiaGuardian` guardrail engine built on Google Gemini Decision 1 (`gemini-decision-1`) with single-pass batching (up to 1,000 checks), nonce spotlighting, fail-closed upstream safety, configurable outage policy, shadow mode, and zero-payload audit logging.
- Six built-in IT-security YAML packs (14 checks, 6 profiles) and three deterministic pre-checks (`obfuscation`, `url_padding`, `tool_taint`).
- Stdlib CLI (`agia check`, `checks`, `doctor`, `hook`, `serve`, `mcp`, `bench`, `calibrate`), optional FastAPI HTTP service with RFC 9457 Problem Details, optional MCP 2.3+ server (`stdio` and Streamable HTTP), and integrations for Google ADK, LangGraph, Antigravity (`agy`), Claude Code, Pi, and OpenCode.
- Reproducible IT-security benchmark suite (`deepset/prompt-injections`, `leolee99/NotInject`, `uiuc-kang-lab/InjecAgent`, `agia_edge_v1`) and hardened distroless OCI container image.
