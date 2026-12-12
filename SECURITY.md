# Security Policy

## Supported Versions

AGIA is in active pre-1.0 development (`0.1.x`). Security fixes target the latest minor release on `main`.

| Version | Supported |
| ------- | --------- |
| `0.1.x` | Yes       |

## Reporting a Vulnerability

Please do **not** open public GitHub issues for suspected security vulnerabilities (including guardrail bypasses affecting deterministic pre-checks, SSRF/host-validation gaps, log-redaction leaks, or MCP transport-security flaws).

1. Use [GitHub Private Vulnerability Reporting](https://github.com/fmind/agia/security/advisories/new) on `fmind/agia`.
2. Include a minimal reproduction, affected version/commit, expected fail-closed behavior, and observed behavior.
3. Avoid sending real credentials or private production payloads in reproduction artifacts.

We aim to acknowledge reports within 48 hours and publish a fix or mitigation guidance promptly.

## Security Model & Non-Goals

- **Perimeter authentication**: `agia serve` intentionally ships no built-in HTTP authentication middleware. Bind `127.0.0.1` locally and deploy behind perimeter IAM or an API gateway (Cloud Run IAM, Apigee, Envoy, or mTLS) in production.
- **Fail-closed posture**: Upstream Decisions API HTTP 400 safety rejections always map to `verdict="block"` (`reason="upstream_safety_block"`). Backend outages raise `BackendUnavailableError` (HTTP `503`) unless `on_backend_error="fail_open"` is explicitly configured.
- **Zero-payload audit logging**: Audit logs (`stderr`) and OpenTelemetry spans never record raw user prompts, tool arguments, tool outputs, attachment bytes, or API keys.
- **Strict IT-security scope**: AGIA targets AppSec and AgentSec threats (prompt injection, indirect injection, exfiltration, tool abuse, secret leakage, MCP poisoning). Responsible-AI or content-moderation bypasses are out of scope.
- **Safe `.env` loading**: Library imports never auto-load `.env`. Explicit CLI `--env-file` loading enforces a strict key allowlist (`AGIA_*` and provider/bind variables) so process-control variables (`HTTPS_PROXY`, `LD_PRELOAD`, `PYTHONPATH`, `SSL_CERT_FILE`) are ignored.
