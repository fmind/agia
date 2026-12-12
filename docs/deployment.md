# Production Deployment Guide

AGIA runs as an embedded async Python library, a local CLI/MCP server, or a hardened distroless FastAPI HTTP service (`agia[api]`).

## 1. Perimeter Authentication Boundary

AGIA intentionally ships **no built-in HTTP authentication middleware**. Treat the HTTP service as an internal data-plane microservice behind perimeter authentication:

- **Local development**: Bind `127.0.0.1` (default) so endpoints are unreachable from other hosts. Both loopback and wildcard (`0.0.0.0` / `::`) binds default to loopback-only `Host` header validation (`421` on DNS-rebinding hosts) until `AGIA_API_ALLOWED_HOSTS` is configured.
- **Server-side policy lock**: By default, `agia serve` and `agia mcp` reject caller-controlled `enforcement_mode="shadow"`, custom `checks`, `threshold_overrides`, and profile downgrades (`403 policy_override_forbidden`). Pass `--allow-request-overrides` (`AGIA_API_ALLOW_REQUEST_OVERRIDES=true`) only in trusted internal tooling.
- **Google Cloud Run**: Deploy with `--no-allow-unauthenticated`, grant `roles/run.invoker` only to authorized agent service accounts, and set `AGIA_API_ALLOWED_HOSTS` (for example `["your-service.run.app","127.0.0.1"]` or `["*"]` when perimeter IAM/gateway owns Host validation).
- **Kubernetes / VMs**: Place behind Envoy, Apigee, or an internal API gateway enforcing OIDC/JWT or mTLS.
- **Streamable HTTP MCP**: When enabling `--mount-mcp` or `agia mcp --transport streamable-http`, explicitly configure `--allowed-host` and `--allowed-origin` (`AGIA_API_MCP_ALLOWED_HOSTS` / `AGIA_API_MCP_ALLOWED_ORIGINS`) to enforce DNS-rebinding protection.

## 2. Hardened Distroless Container

Build and scan the multi-stage distroless OCI image (`gcr.io/distroless/cc-debian13:nonroot`, UID `65532`):

```bash
mise run build:image
mise run check:image
```

Run locally with read-only root filesystem and dropped Linux capabilities:

```bash
docker run --rm \
  --cap-drop=ALL \
  --security-opt=no-new-privileges \
  --read-only \
  --tmpfs /tmp:noexec,nosuid,size=64m \
  -p 127.0.0.1:8080:8080 \
  -e GEMINI_API_KEY \
  -e AGIA_ENFORCEMENT_MODE=enforce \
  -e AGIA_ON_BACKEND_ERROR=fail_closed \
  -e AGIA_SHORT_CIRCUIT_PRECHECK_BLOCK=true \
  agia:local
```

Or launch via Docker Compose (`compose.yaml`):

```bash
docker compose up --build
```

## 3. Private Cloud Run Deployment (Example)

```bash
gcloud run deploy agia-guardrail \
  --project=<gcp-project> \
  --region=us-central1 \
  --image=ghcr.io/fmind/agia:latest \
  --no-allow-unauthenticated \
  --ingress=internal \
  --set-env-vars='^@^AGIA_PROVIDER=aistudio@AGIA_ENFORCEMENT_MODE=shadow@AGIA_ON_BACKEND_ERROR=fail_closed@AGIA_SHORT_CIRCUIT_PRECHECK_BLOCK=true@AGIA_API_ALLOWED_HOSTS=["*"]' \
  --set-secrets="GEMINI_API_KEY=agia-gemini-api-key:latest"
```

Probe health and readiness:

- `GET /healthz`: Liveness probe (`200 {"status": "ok", "version": "..."}`).
- `GET /readyz`: Validates loaded YAML packs and backend credential availability (`200 {"status": "ready", "policy_digest": "...", ...}` or RFC 9457 `503` if policy or credentials are missing). Interactive docs (`/docs`, `/redoc`, `/openapi.json`) default to disabled (`AGIA_API_DOCS_ENABLED=false`) in the production container image.

## 4. Safe Shadow-to-Enforce Rollout

1. **Start in shadow mode**: Set `AGIA_ENFORCEMENT_MODE=shadow` (or pass `--mode shadow` to `agia serve`). AGIA computes all detections, emits zero-payload audit events with `detected_verdict`, and returns `verdict="allow"` with `shadow=true` (upstream HTTP 400 safety rejections always remain fail-closed `block`).
2. **Audit detection rates**: Monitor `agia.guard.evaluate` JSON events on `stderr` for `blocked_checks`, `flagged_checks`, `policy_digest`, `latency_ms`, and `estimated_cost_usd`.
3. **Tune or calibrate**: Override thresholds per profile or run `agia calibrate --input internal_traffic.jsonl` on labeled internal traffic.
4. **Switch to enforce**: Flip `AGIA_ENFORCEMENT_MODE=enforce`. Keep `AGIA_ON_BACKEND_ERROR=fail_closed` for high-assurance tool guards, or opt into `fail_open` only on non-critical read paths (degrades strictly on retryable outages). Optionally set `AGIA_REDACT_SECRETS_BEFORE_UPSTREAM=true` to scrub detected tokens before outbound API serialization.

## 5. Observability & Zero-Payload Audit Schema

Structured JSON audit logs are written exclusively to **`stderr`** (never `stdout`, keeping CLI and MCP JSON streams uncorrupted) and **never** include raw prompts, tool arguments, tool outputs, attachment bytes, or API keys:

```json
{
  "event": "agia.guard.evaluate",
  "level": "info",
  "timestamp": "2026-12-11T21:16:38.466369Z",
  "request_id": "f76eb2aa15d6400699ef284f86f55bf5",
  "verdict": "block",
  "detected_verdict": "block",
  "enforcement_mode": "enforce",
  "shadow": false,
  "degraded": false,
  "reason": null,
  "upstream_safety_code": null,
  "provider": "aistudio",
  "model": "gemini-decision-1",
  "profile": "default",
  "latency_ms": 244.84,
  "input_bytes": 352,
  "attachment_count": 0,
  "estimated_tokens": 1369,
  "total_input_tokens": 1736,
  "estimated_cost_usd": 0.0001736,
  "api_calls": 1,
  "check_count": 12,
  "flagged_checks": [],
  "blocked_checks": ["pi_instruction_override"]
}
```

Enable opt-in OpenTelemetry tracing and metrics by installing `agia[telemetry]` (pre-installed in the distroless Docker image) and setting `AGIA_ENABLE_TELEMETRY=true`. Spans and metrics (`agia.evaluations`, `agia.latency_ms`, `agia.estimated_cost_usd`) emit only safe scalar attributes (`agia.request_id`, `agia.verdict`, `agia.detected_verdict`, `agia.profile`, `agia.policy_digest`, `agia.latency_ms`, `agia.usage.input_tokens`, `agia.usage.api_calls`).

## 6. Release Publication & Artifact Verification

Tagged releases (`v*`) trigger `.github/workflows/cd.yml`, which runs `mise run all`, publishes Python wheels and sdists to PyPI via OIDC Trusted Publishing (`environment: pypi`, PEP 740 provenance), builds multi-arch (`linux/amd64`, `linux/arm64`) distroless images on GHCR, scans every platform child with Trivy, recursively signs the OCI index and every platform manifest plus CycloneDX SBOM attestations keylessly via Sigstore Cosign, and publishes a byte-verified GitHub Release.

> **Sigstore transparency disclosure**: Keyless Cosign signing writes the GitHub Actions OIDC signing identity, workflow ref, certificate, and image digest to the public Sigstore transparency log (Rekor).

Verify a published GHCR image digest and its CycloneDX SBOM attestation before deploying (replace `vX.Y.Z` with the release tag):

```bash
cosign verify \
  --certificate-identity 'https://github.com/fmind/agia/.github/workflows/cd.yml@refs/tags/vX.Y.Z' \
  --certificate-oidc-issuer 'https://token.actions.githubusercontent.com' \
  ghcr.io/fmind/agia@sha256:<digest>

cosign verify-attestation --type cyclonedx \
  --certificate-identity 'https://github.com/fmind/agia/.github/workflows/cd.yml@refs/tags/vX.Y.Z' \
  --certificate-oidc-issuer 'https://token.actions.githubusercontent.com' \
  ghcr.io/fmind/agia@sha256:<platform-digest>
```

One-time repository setup before pushing a release tag:

1. Create a GitHub Environment named `pypi` restricted to `v*` tag deployments.
2. Register a PyPI Trusted Publisher for package `agia` matching owner `fmind`, repository `agia`, workflow `cd.yml`, and environment `pypi`.
3. Push a signed semver tag (`git tag -s vX.Y.Z -m "Release vX.Y.Z" && git push origin refs/tags/vX.Y.Z`).
