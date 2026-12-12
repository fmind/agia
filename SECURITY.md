# Security Policy

## Supported versions

Only the [latest release](https://github.com/fmind/agia/releases/latest) (`0.2.x`) is supported. Fixes land on `main` and ship in the next release; older tags receive no backports.

## Reporting a vulnerability

Report privately through [GitHub private vulnerability reporting](https://github.com/fmind/agia/security/advisories/new) on `fmind/agia`. Include the affected version or commit, expected fail-closed behavior, and a synthetic reproduction with no real credentials or private payloads.

## Scope

In scope:

- Guardrail bypasses in `src/agia/prechecks/`, `src/agia/serializer.py`, `src/agia/engine.py`, `src/agia/api/`, `src/agia/mcp/`, and `src/agia/integrations/`.
- Server policy-lock bypasses, DNS-rebinding `Host`/`Origin` flaws, SSRF/URI validation gaps, zero-payload audit log leaks, and `.env` loader escapes.

Accepted trade-offs (known behavior, not vulnerabilities):

- **Perimeter authentication boundary**: `agia serve` ships no built-in HTTP authentication middleware; bind `127.0.0.1` locally and deploy behind Cloud Run IAM, Apigee, Envoy, or mTLS in production.
- **Explicit `fail_open` degradation**: `on_backend_error="fail_open"` is opt-in and degrades to `verdict="allow"` only on retryable backend outages.
- **Strict IT-security scope**: Responsible-AI, toxicity, and content-moderation bypasses are intentionally out of scope.

Out of scope:

- Upstream `gemini-decision-1`, `google-genai`, FastAPI, Granian, or MCP SDK vulnerabilities (report those upstream).
