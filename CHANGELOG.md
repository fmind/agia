# Changelog

All notable changes to AGIA are documented in this file. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Conventional Commits](https://www.conventionalcommits.org/).

## [Unreleased]

## [0.1.0] - 2026-12-12

### Added

- Core async `AgiaGuardian` and thread-safe synchronous `SyncAgiaGuardian` guardrail engine built on Google Gemini Decision 1 (`gemini-decision-1`) with single-pass batching (up to 1,000 checks), nonce spotlighting, fail-closed upstream safety, configurable outage policy, shadow mode, `evaluate_batch()`, and zero-payload `stderr` audit logging.
- Six built-in OWASP-mapped IT-security YAML packs (`v1.2.0`, 14 checks, 6 profiles) covering OWASP LLM Top 10 (2025) and OWASP Agentic Top 10, paired with three deterministic pre-checks (`obfuscation`, `url_padding`, `tool_taint`) and opt-in `< 1 ms` `$0` `short_circuit_on_precheck_block`.
- Multimodal inspection with `Attachment.from_file()` magic-byte sniffing (PDF, PNG, JPEG, GIF, WebP, BMP, TIFF) and CLI `--attachment` support.
- Stdlib CLI (`agia check`, `checks`, `doctor`, `hook`, `serve`, `mcp`, `bench`, `calibrate`), optional FastAPI HTTP service with RFC 9457 Problem Details and scoped `/docs` + `/redoc` CSP, and optional MCP 2.3+ server (`stdio` and Streamable HTTP with DNS-rebinding allowlists and Lethal Trifecta trace inputs).
- Zero-dependency integrations and guides for Google ADK, LangGraph, PydanticAI, OpenAI Agents SDK, Antigravity (`agy`), Claude Code, Pi, and OpenCode.
- Joint multi-check coordinate-ascent threshold calibrator (`benchmarks/calibrate.py`) with `--apply` and custom JSONL `--input` support, reproducible held-out IT-security benchmark suite (`0.945` F1, `0.994` ROC-AUC, `2.3%` FPR on 403 sealed samples), and head-to-head Google Cloud Model Armor benchmark (`benchmarks/compare_model_armor.py` and `docs/model-armor-comparison.md`).
- Hardened distroless OCI image, PEP 561 `py.typed`, Zensical documentation site with VHS terminal demo, and tag-driven CD publishing to PyPI (OIDC + PEP 740), Cosign-signed multi-arch GHCR images with CycloneDX SBOM attestations, verified GitHub Releases, and GitHub Pages.
