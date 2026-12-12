# AGIA

AGIA (AI Guardrail for Intelligent Agents) is an async and sync Python IT-security guardrail library, CLI, HTTP API, and MCP server built on Google Gemini Decision 1 (`gemini-decision-1`). It inspects prompts, agent traces, tool calls, and multimodal attachments for AppSec and AgentSec threats in a single batched pass.

## Principles

- **Strict IT-security scope**: Author only AppSec and AgentSec checks (prompt injection, indirect injection, tool exfiltration, tool abuse, secret leakage, MCP poisoning). Never add responsible-AI, toxicity, or content-moderation filters.
- **Single-pass batching**: Send up to 1,000 semantic checks in one `decisions.create` prefill pass. Never add prompt-caching, Batch API, or per-check fan-out wrappers.
- **Fail-closed security posture**: Map upstream safety 400 errors to `verdict="block"` (`reason="upstream_safety_block"`). Fail closed on backend outages (`BackendUnavailableError` / HTTP 503) unless `on_backend_error="fail_open"` is explicitly set, and only degrade on retryable outages.
- **Perimeter-owned HTTP auth & server policy lock**: Ship no built-in HTTP auth middleware; bind `127.0.0.1` locally, validate `Host` headers on REST/MCP, and lock HTTP/MCP servers against per-request shadow or threshold downgrades by default.
- **Zero-payload audit logging**: Structured JSON logs (`stderr`) and opt-in OTel spans/metrics must never emit raw prompts, tool arguments, tool outputs, attachment bytes, or API keys.
- **Hermetic zero-mock tests**: Offline unit and acceptance suites disable sockets (`pytest-socket`) and forbid `unittest.mock.Mock`/`MagicMock` (`TID251`). Use typed fakes implementing `DecisionBackend`.
- **Check-authoring discipline**: Use positively phrased instructions, explicit `true_description`/`false_description` for `noul`, ordered rubrics for `score`, and alphabetically safe non-positional keys (`benign`, `other`) for `choice`.

## Commands & Layout

- Run `mise tasks` for canonical tasks (`install`, `format`, `check:local`, `test`, `test:acceptance`, `test:e2e`, `test:sdk-contracts`, `check:test-diff`, `bench`, `all`, `build:image`, `check:image`).
- Code lives in `src/agia/` (engine, `prechecks/`, `policy/`, `packs/`, `backend/`, `calibration.py`, `cli/`, `integrations/`, `api/`, `mcp/`); tests in `tests/` (unit, `acceptance/`, `e2e/`, `sdk_contracts/`); public benchmarks in `benchmarks/`; guides in `docs/` and `README.md`; repo skills in `.agents/skills/` (`agia-checks`, `agia-benchmark`).

## Gotchas

- **Never auto-load `.env` in library imports**: Only explicit CLI `--env-file` or `agia doctor` / `mise run bench` may read `.env`, and secret values must never be logged or printed.
- **Decisions API constraints**: Choice keys sort alphabetically (never use `none_of_the_above`); `noul` thresholds lie strictly in `(0.01, 0.99)`; adjacent text blocks concatenate with no separator (always insert `\n`); `gs://` URIs are unsupported; disable `google-genai` internal retries (`retry_options={"attempts": 1}`) because AGIA owns the retry/deadline loop.
- **Parallel pytest runs**: Pass `-o cache_dir=.pytest_cache/<slice> --no-cov` to avoid cache collisions.
