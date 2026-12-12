# Contributing to AGIA

Contributions that strengthen AGIA's IT-security coverage, benchmark rigor, integrations, or developer experience are welcome.

## Scope & Principles

- **Strict IT-security focus**: Author only AppSec and AgentSec checks (prompt injection, indirect injection, tool exfiltration, tool abuse, secret leakage, MCP poisoning). Do not submit responsible-AI, toxicity, or content-moderation rules.
- **Single-pass batching**: Keep semantic checks batched in one `decisions.create` call. Do not add prompt-caching wrappers, Batch API wrappers, or per-check parallel fan-out.
- **Fail-closed defaults**: Preserve fail-closed upstream safety handling, fail-closed outage defaults, and zero-payload audit logging.
- **Hermetic zero-mock tests**: Offline tests run with network disabled (`pytest-socket`) and forbid `unittest.mock.Mock` / `MagicMock`. Use typed fakes implementing `DecisionBackend`.

## Development Setup

AGIA uses [mise](https://mise.jdx.dev/) and [uv](https://docs.astral.sh/uv/) with Python 3.14+:

```bash
mise install
mise run install
```

## Verification Gates

Run all local checks before opening a pull request:

```bash
mise run format            # Format Python (ruff) and JSON/MD/TOML/YAML (dprint)
mise run check:local       # Ruff, dprint, ty, deptry, jactionlint, mise, betterleaks
mise run test              # Offline unit and Hypothesis property tests
mise run test:acceptance   # Offline black-box Allure living acceptance specs
mise run check:test-diff   # Test-weakening audit and >= 90% branch coverage on changed lines
mise run all               # Full static checks, unit tests, acceptance specs, package build
```

If you modify FastAPI routes or request/response schemas, refresh `openapi.json` and verify `tests/test_api.py::test_openapi_snapshot_matches_committed_schema`.

## Authoring Checks & Benchmarks

- Follow [docs/custom-checks.md](docs/custom-checks.md) when adding or modifying YAML checks under `src/agia/packs/`.
- Validate packs offline via `uv run --locked agia checks validate`.
- **Zero data leakage**: Never inspect per-sample errors on the 70% held-out `test` split to tune prompts or thresholds. Calibrate strictly on `--split calibration` (`agia calibrate --split calibration --max-usd 0.50`), freeze YAML packs, then evaluate once on `--split test`.

## Commit & PR Guidelines

- Use [Conventional Commits](https://www.conventionalcommits.org/) (`feat:`, `fix:`, `docs:`, `test:`, `chore:`).
- Keep PRs focused and include tests covering new branches and edge cases.
- Never commit `.env` files, API keys, or private payloads.
