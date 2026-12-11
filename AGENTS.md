# AGIA

AGIA (AI Guardrail for Intelligent Agents) is an async Python IT-security guardrail library, CLI, HTTP API, and MCP server built on Google Gemini Decision 1 (`gemini-decision-1`). It inspects prompts, multi-turn agent traces, tool calls, and multimodal attachments for AppSec and AgentSec threats in a single batched model pass.

## Principles

- **Strict IT-security scope**: Author only AppSec and AgentSec checks (prompt injection, indirect injection, tool exfiltration, tool abuse, secret leakage, MCP poisoning). Never add responsible-AI, toxicity, or content-moderation filters.
- **Single-pass batching**: Send up to 1,000 semantic checks in one `decisions.create` prefill pass. Never add prompt-caching wrappers, Batch API wrappers, or per-check parallel fan-out.
- **Fail-closed security posture**: Map upstream safety 400 errors to `verdict="block"` with `reason="upstream_safety_block"`. Fail closed on backend outages (`BackendUnavailableError` / HTTP 503) unless `on_backend_error="fail_open"` is explicitly configured, and allow non-blocking rollouts via `enforcement_mode="shadow"`.
- **Perimeter-owned HTTP authentication**: Do not add built-in HTTP auth middleware to the FastAPI service. Perimeter IAM (Cloud Run IAM, Apigee, Envoy, or API Gateway) owns authentication; bind `127.0.0.1` by default locally and restrict Streamable HTTP MCP hosts/origins via `TransportSecuritySettings`.
- **Zero-payload audit logging**: Structured JSON logs and opt-in OpenTelemetry spans must never emit raw prompts, tool arguments, tool outputs, attachment bytes, or API keys.
- **Hermetic zero-mock tests**: Offline unit and acceptance suites run with network disabled (`pytest-socket`) and forbid `unittest.mock.Mock`/`MagicMock` (`TID251`). Use typed fakes implementing `DecisionBackend` and never weaken assertions or ignore rules.
- **Check-authoring discipline**: Write positively phrased instructions, explicit `true_description`/`false_description` for `noul`, ordered rubrics for `score`, and alphabetically safe non-positional keys (`benign`, `other`) for `choice`.

## Commands

Run local verification via `mise` tasks:

- `mise run install`: Sync locked dependencies with malware checking and install Git hooks.
- `mise run format`: Format Python (`ruff`) and JSON/Markdown/TOML/YAML (`dprint`).
- `mise run check:local`: Run offline lint, format, type (`ty`), dependency (`deptry`), workflow, task, and secret-leak checks.
- `mise run test`: Run offline unit and property tests.
- `mise run test:acceptance`: Run offline black-box Allure living acceptance specs.
- `mise run report:acceptance`: Sanitize Allure results, scan for leaks, and generate `.cache/acceptance-spec.md`.
- `mise run check:test-diff`: Audit the diff for test weakening and enforce >= 90% branch coverage on changed lines.
- `mise run all`: Run all static checks, unit tests, acceptance specs, and package build.
- `mise run build:image` and `mise run check:image`: Build the distroless OCI image and scan it with Trivy.

## Layout

- `src/agia/`: Core library, pre-checks (`prechecks/`), YAML policy loader (`policy/`), bundled IT-security packs (`packs/`), Gemini Decision 1 backend (`backend/`), CLI (`cli/`), integrations (`integrations/`), and optional `api/` and `mcp/` layers.
- `tests/`: Plain pytest unit, contract, boundary, and Hypothesis property tests mirroring `src/agia/`.
- `tests/acceptance/`: Black-box Allure living acceptance specs and `.cache/acceptance-spec.md` generator.
- `docs/integrations/`: Copy-pasteable guides for Google ADK, LangGraph, Antigravity (`agy`), Claude Code, Pi, and OpenCode.
- `benchmarks/`: Reproducible IT-security calibration and held-out evaluation datasets, runners, and versioned results.
- `.agents/skills/`: Repo skills for authoring/calibrating YAML checks (`agia-checks`) and running leakage-free benchmarks (`agia-benchmark`).
- `README.md` owns installation, quickstarts, and benchmark summaries; `LICENSE` is Apache-2.0.

## Gotchas

- **Never auto-load `.env` in library imports**: Only explicit CLI `--env-file` or `agia doctor` / `agia bench` may read `.env`, and secret values must never be printed or logged.
- **Decisions API constraints**: Choice keys are sorted alphabetically by the API (never use `none_of_the_above`); `noul` thresholds must lie strictly within `(0.01, 0.99)`; adjacent text blocks concatenate with no separator (always insert `\n`); `gs://` URIs are unsupported.
- **Parallel pytest runs**: Pass `-o cache_dir=.pytest_cache/<slice> --no-cov` when running concurrent test processes to avoid cache collisions.
