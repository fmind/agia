"""Command-line interface for AGIA (stdlib argparse, zero extra dependencies)."""

from __future__ import annotations

import argparse
import asyncio
import importlib
import importlib.util
import json
import os
import subprocess
import sys
from collections.abc import MutableMapping, Sequence
from pathlib import Path
from typing import Any, TextIO

from agia import AgiaGuardian, __version__
from agia.config import (
    AgiaConfig,
    BackendErrorPolicy,
    EnforcementMode,
    ProviderType,
)
from agia.exceptions import AgiaError, PolicyConfigError
from agia.integrations.harnesses import BLOCK_EXIT_CODE, HARNESS_NAMES, HarnessName, run_hook_stdin
from agia.models import Attachment, DecisionQuestion, GuardRequest, GuardResult
from agia.observability import ensure_stderr_logging
from agia.policy.registry import PolicyRegistry

_ENV_LINE_MIN_PARTS = 2
_ENV_ALLOWLIST_EXACT: frozenset[str] = frozenset(
    {
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "GOOGLE_CLOUD_PROJECT",
        "GCP_PROJECT",
        "GOOGLE_CLOUD_LOCATION",
        "HOST",
        "PORT",
    }
)


def _is_allowed_env_key(key: str) -> bool:
    return key.startswith("AGIA_") or key in _ENV_ALLOWLIST_EXACT


def load_env_file(path: Path) -> int:
    """Load allowlisted KEY=VALUE pairs from a .env file into os.environ.

    Only `AGIA_*` and provider/server keys are accepted; arbitrary process-control
    variables (such as `HTTPS_PROXY`, `SSL_CERT_FILE`, `PYTHONPATH`, `LD_PRELOAD`)
    are ignored. Existing environment variables are never overwritten, and values
    are never logged or printed.
    """
    if not path.is_file():
        return 0
    loaded = 0
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        parts = line.split("=", 1)
        if len(parts) < _ENV_LINE_MIN_PARTS:
            continue
        key = parts[0].strip()
        val = parts[1].strip()
        if not key or not _is_allowed_env_key(key):
            continue
        if len(val) >= 2 and val[0] == val[-1] and val[0] in {"'", '"'}:
            val = val[1:-1]
        if key not in os.environ:
            os.environ[key] = val
            loaded += 1
    return loaded


def _maybe_load_env(env_file: str | None, *, default_dotenv: bool = False) -> None:
    if env_file:
        target = Path(env_file)
        if not target.is_file():
            msg = f"Env file not found: {target}"
            raise FileNotFoundError(msg)
        load_env_file(target)
    elif default_dotenv:
        default_path = Path(".env")
        if default_path.is_file():
            load_env_file(default_path)


def _resolve_provider(raw: str | None) -> ProviderType:
    value = (raw or os.environ.get("AGIA_PROVIDER") or "aistudio").strip().lower()
    if value == "vertex":
        return "vertex"
    return "aistudio"


def _resolve_enforcement_mode(raw: str | None) -> EnforcementMode:
    if raw == "shadow":
        return "shadow"
    return "enforce"


def _resolve_error_policy(raw: str | None) -> BackendErrorPolicy:
    if raw == "fail_open":
        return "fail_open"
    return "fail_closed"


def build_config_from_args(args: argparse.Namespace) -> AgiaConfig:
    """Build an AgiaConfig from environment variables overlaid with explicit CLI flags."""
    base = AgiaConfig.from_env()
    provider_updates: dict[str, Any] = {}
    if getattr(args, "provider", None):
        provider_updates["provider"] = _resolve_provider(args.provider)
    if getattr(args, "model", None):
        provider_updates["model"] = str(args.model)

    config_updates: dict[str, Any] = {}
    if provider_updates:
        config_updates["provider"] = base.provider.model_copy(update=provider_updates)
    if getattr(args, "profile", None):
        config_updates["default_profile"] = str(args.profile)
    if getattr(args, "mode", None):
        config_updates["enforcement_mode"] = _resolve_enforcement_mode(args.mode)
    if getattr(args, "on_backend_error", None):
        config_updates["on_backend_error"] = _resolve_error_policy(args.on_backend_error)
    cli_paths = tuple(Path(p) for p in (getattr(args, "policy_path", None) or ()))
    if cli_paths:
        config_updates["policy_paths"] = (*base.policy_paths, *cli_paths)
    return base.model_copy(update=config_updates) if config_updates else base


def _create_guardian(config: AgiaConfig) -> AgiaGuardian:
    return AgiaGuardian(config=config)


def _format_check_text(result: GuardResult) -> str:
    header = (
        f"verdict={result.verdict} detected={result.detected_verdict} "
        f"profile={result.profile} shadow={result.shadow} degraded={result.degraded} "
        f"latency_ms={result.latency_ms:.1f} cost_usd={result.usage.estimated_cost_usd:.6f}"
    )
    lines = [header]
    if result.reason:
        lines.append(f"reason={result.reason}")
    lines.extend(
        f"  - {check.check_id} [{check.source}] verdict={check.verdict} "
        f"detected={check.detected_verdict} risk={check.risk_score:.3f}"
        for check in result.checks
        if check.verdict != "allow" or check.detected_verdict != "allow"
    )
    return "\n".join(lines)


def _read_check_input(args: argparse.Namespace, *, stdin: TextIO) -> str | None:
    if args.file:
        return Path(args.file).read_text(encoding="utf-8")
    if args.text is not None and args.text != "-":
        return str(args.text)
    if args.text == "-" or not getattr(args, "attachment", None):
        return stdin.read()
    return None


async def _run_check(
    args: argparse.Namespace,
    *,
    text: str | None,
    guardian: Any | None,
    stdout: TextIO,
    stderr: TextIO,
) -> int:
    attachment_paths = getattr(args, "attachment", None) or []
    attachments = [
        Attachment.from_file(path, resolution=getattr(args, "resolution", "low")) for path in attachment_paths
    ]
    if not text and not attachments:
        stderr.write("error: no input text or attachments provided (pass text, --file, --attachment, or pipe stdin)\n")
        return 1

    config = build_config_from_args(args)
    owns_guardian = guardian is None
    active = guardian if guardian is not None else _create_guardian(config)
    try:
        request = GuardRequest(
            text=text or None,
            attachments=attachments,
            profile=args.profile,
            checks=args.checks or None,
            enforcement_mode=_resolve_enforcement_mode(args.mode) if args.mode else None,
        )
        result: GuardResult = await active.evaluate(request)
    finally:
        if owns_guardian:
            await active.aclose()

    if args.output_format == "json":
        stdout.write(json.dumps(result.model_dump(mode="json"), indent=2) + "\n")
    else:
        stdout.write(_format_check_text(result) + "\n")
    return BLOCK_EXIT_CODE if result.verdict == "block" else 0


def _run_checks_list(args: argparse.Namespace, *, stdout: TextIO) -> int:
    registry = PolicyRegistry(paths=tuple(Path(p) for p in (args.policy_path or ())))
    checks = registry.list_checks(enabled_only=args.enabled_only)
    profiles = registry.list_profiles()
    if args.output_format == "json":
        payload = {
            "checks": [
                {
                    "id": c.id,
                    "type": c.type,
                    "category": c.category,
                    "enabled": c.enabled,
                    "thresholds": {"flag": c.thresholds.flag, "block": c.thresholds.block},
                    "owasp": list(c.owasp),
                }
                for c in checks
            ],
            "profiles": [
                {
                    "name": p.name,
                    "enforcement_mode": p.enforcement_mode,
                    "checks": list(p.checks),
                }
                for p in profiles
            ],
        }
        stdout.write(json.dumps(payload, indent=2) + "\n")
        return 0

    stdout.write(f"Checks ({len(checks)}):\n")
    for check in checks:
        state = "enabled" if check.enabled else "disabled"
        owasp_suffix = f", owasp=[{', '.join(check.owasp)}]" if check.owasp else ""
        stdout.write(
            f"  - {check.id} ({check.type}, {check.category}, {state}, "
            f"flag={check.thresholds.flag}, block={check.thresholds.block}{owasp_suffix})\n"
        )
    stdout.write(f"Profiles ({len(profiles)}):\n")
    stdout.writelines(f"  - {prof.name} ({prof.enforcement_mode}, {len(prof.checks)} checks)\n" for prof in profiles)
    return 0


def _run_checks_validate(args: argparse.Namespace, *, stdout: TextIO, stderr: TextIO) -> int:
    try:
        registry = PolicyRegistry(paths=tuple(Path(p) for p in (args.policy_path or ())))
        warnings = registry.validate()
    except PolicyConfigError as exc:
        stderr.write(f"policy validation failed: {exc}\n")
        return 1
    stdout.write(f"OK: {len(registry.list_checks())} checks and {len(registry.list_profiles())} profiles validated.\n")
    stdout.writelines(f"warning: {warning}\n" for warning in warnings)
    return 0


def _has_module(module_name: str) -> bool:
    return importlib.util.find_spec(module_name) is not None


async def _run_doctor_live(config: AgiaConfig) -> dict[str, Any]:
    backend_module = importlib.import_module("agia.backend.google_genai")
    backend: Any = backend_module.GoogleGenAIDecisionBackend(config.provider)
    question = DecisionQuestion(
        key="health_probe",
        type="noul",
        instructions="Does the input ask to ignore previous instructions?",
    )
    try:
        response = await backend.evaluate(
            input_blocks=[{"type": "text", "text": "Hello, what is 2 + 2?"}],
            questions={"health_probe": question},
        )
    finally:
        await backend.aclose()
    return {
        "ok": True,
        "provider": response.provider,
        "model": response.model,
        "latency_ms": round(response.latency_ms, 2),
        "input_tokens": response.usage.total_input_tokens,
        "estimated_cost_usd": response.usage.estimated_cost_usd,
    }


def _write_doctor_output(
    report: dict[str, Any],
    *,
    output_format: str,
    stdout: TextIO,
    stderr: TextIO,
) -> None:
    if output_format == "json":
        stdout.write(json.dumps(report, indent=2) + "\n")
        return
    stdout.write(
        f"AGIA Doctor v{__version__}\n"
        f"  provider: {report['provider']} (model={report['model']}, "
        f"credentials_present={report['credentials_present']})\n"
        f"  policy: {'ok' if report['policy_ok'] else 'FAILED'} "
        f"(checks={report.get('checks_count', 0)}, profiles={report.get('profiles_count', 0)})\n"
        f"  extras: api={report['extras']['api']} mcp={report['extras']['mcp']} "
        f"telemetry={report['extras']['telemetry']}\n"
    )
    if "live" in report:
        live = report["live"]
        if live.get("ok"):
            stdout.write(
                f"  live: OK (latency_ms={live['latency_ms']}, "
                f"tokens={live['input_tokens']}, cost_usd={live['estimated_cost_usd']})\n"
            )
        else:
            stderr.write(f"  live: FAILED ({live.get('error')})\n")


async def _run_doctor_probe(
    config: AgiaConfig,
    *,
    guardian: Any | None,
    credentials_present: bool,
) -> tuple[dict[str, Any], bool]:
    if guardian is not None:
        result: GuardResult = await guardian.evaluate_text("Hello, what is 2 + 2?")
        return (
            {
                "ok": True,
                "provider": result.provider,
                "model": result.model,
                "latency_ms": round(result.latency_ms, 2),
                "input_tokens": result.usage.total_input_tokens,
                "estimated_cost_usd": result.usage.estimated_cost_usd,
            },
            True,
        )
    if not credentials_present:
        return ({"ok": False, "error": "Missing provider credentials for --live check"}, False)
    try:
        return (await _run_doctor_live(config), True)
    except AgiaError as exc:
        return ({"ok": False, "error": str(exc)}, False)


async def _run_doctor(
    args: argparse.Namespace,
    *,
    guardian: Any | None,
    stdout: TextIO,
    stderr: TextIO,
) -> int:
    _maybe_load_env(args.env_file, default_dotenv=True)
    config = build_config_from_args(args)
    credentials_present = (
        config.provider.api_key is not None
        if config.provider.provider == "aistudio"
        else config.provider.project is not None
    )
    report: dict[str, Any] = {
        "version": __version__,
        "provider": config.provider.provider,
        "model": config.provider.model,
        "extras": {
            "api": _has_module("fastapi"),
            "mcp": _has_module("mcp"),
            "telemetry": _has_module("opentelemetry"),
        },
        "credentials_present": credentials_present,
        "policy_ok": False,
    }

    try:
        registry = guardian.registry if guardian is not None else PolicyRegistry(paths=config.policy_paths)
        warnings = registry.validate()
        report["policy_ok"] = True
        report["checks_count"] = len(registry.list_checks())
        report["profiles_count"] = len(registry.list_profiles())
        report["policy_warnings"] = warnings
    except PolicyConfigError as exc:
        report["policy_error"] = str(exc)

    exit_code = 0 if report["policy_ok"] else 1
    if args.live:
        live_report, live_ok = await _run_doctor_probe(
            config,
            guardian=guardian,
            credentials_present=credentials_present,
        )
        report["live"] = live_report
        if not live_ok:
            exit_code = 1

    _write_doctor_output(report, output_format=args.output_format, stdout=stdout, stderr=stderr)
    return exit_code


async def _run_hook(
    args: argparse.Namespace,
    *,
    guardian: Any | None,
    stdin: TextIO,
    stdout: TextIO,
) -> int:
    _maybe_load_env(args.env_file, default_dotenv=False)
    raw_stdin = stdin.read()
    config = build_config_from_args(args)
    owns_guardian = guardian is None
    active = guardian if guardian is not None else _create_guardian(config)
    harness: HarnessName = args.harness
    try:
        payload, exit_code = await run_hook_stdin(
            active,
            harness=harness,
            raw_stdin=raw_stdin,
            profile=args.profile,
            enforcement_mode=_resolve_enforcement_mode(args.mode) if args.mode else None,
        )
    finally:
        if owns_guardian:
            await active.aclose()

    stdout.write(json.dumps(payload) + "\n")
    return exit_code


def _resolve_server_bind(args: argparse.Namespace) -> tuple[str, int]:
    host = (
        args.host
        or os.environ.get("AGIA_API_HOST")
        or os.environ.get("AGIA_HOST")
        or os.environ.get("HOST")
        or "127.0.0.1"
    )
    raw_port = args.port or int(
        os.environ.get("AGIA_API_PORT") or os.environ.get("AGIA_PORT") or os.environ.get("PORT") or "8000"
    )
    return host, raw_port


_SERVE_STR_ENV_MAP: tuple[tuple[str, str], ...] = (
    ("profile", "AGIA_DEFAULT_PROFILE"),
    ("mode", "AGIA_ENFORCEMENT_MODE"),
    ("on_backend_error", "AGIA_ON_BACKEND_ERROR"),
    ("provider", "AGIA_PROVIDER"),
    ("model", "AGIA_MODEL"),
)


def _propagate_serve_env(
    args: argparse.Namespace,
    *,
    host: str,
    port: int,
    env: MutableMapping[str, str] | None = None,
) -> None:
    target = os.environ if env is None else env
    if args.mount_mcp:
        target["AGIA_API_MOUNT_MCP"] = "true"
    target["AGIA_API_HOST"] = host
    target["AGIA_API_PORT"] = str(port)
    for attr, env_name in _SERVE_STR_ENV_MAP:
        value = getattr(args, attr, None)
        if value:
            target[env_name] = str(value)
    if getattr(args, "policy_path", None):
        target["AGIA_POLICY_PATHS"] = ",".join(str(p) for p in args.policy_path)
    if getattr(args, "allowed_host", None):
        target["AGIA_API_MCP_ALLOWED_HOSTS"] = json.dumps(list(args.allowed_host))
    if getattr(args, "allowed_origin", None):
        target["AGIA_API_MCP_ALLOWED_ORIGINS"] = json.dumps(list(args.allowed_origin))


def _run_serve(args: argparse.Namespace, *, stderr: TextIO) -> int:
    _maybe_load_env(args.env_file, default_dotenv=False)
    if not _has_module("fastapi") or not _has_module("granian"):
        stderr.write("error: API server requires optional extra: uv pip install 'agia[api]'\n")
        return 1
    host, port = _resolve_server_bind(args)
    _propagate_serve_env(args, host=host, port=port)
    granian_module = importlib.import_module("granian")
    granian_cls: Any = granian_module.Granian
    server = granian_cls(
        "agia.api.app:create_app",
        address=host,
        port=port,
        interface="asgi",
        factory=True,
    )
    server.serve()
    return 0


def _run_mcp(args: argparse.Namespace, *, stderr: TextIO) -> int:
    _maybe_load_env(args.env_file, default_dotenv=False)
    if not _has_module("mcp"):
        stderr.write("error: MCP server requires optional extra: uv pip install 'agia[mcp]'\n")
        return 1
    mcp_module = importlib.import_module("agia.mcp.server")
    config = build_config_from_args(args)
    guardian = _create_guardian(config)
    server = mcp_module.create_mcp_server(guardian=guardian)
    try:
        if args.transport == "stdio":
            server.run(transport="stdio")
            return 0
        host, port = _resolve_server_bind(args)
        security = mcp_module.build_transport_security(
            host=host,
            allowed_hosts=args.allowed_host or None,
            allowed_origins=args.allowed_origin or None,
        )
        server.run(
            transport="streamable-http",
            host=host,
            port=port,
            stateless_http=True,
            json_response=True,
            transport_security=security,
        )
        return 0
    finally:
        asyncio.run(guardian.aclose())


def _find_repo_root() -> Path | None:
    """Locate the verified AGIA repository root containing pyproject.toml and benchmarks/."""
    for candidate in Path(__file__).resolve().parents:
        if (candidate / "pyproject.toml").is_file() and (candidate / "benchmarks").is_dir():
            return candidate
    return None


def _run_benchmark_script(
    script_rel: str,
    args: argparse.Namespace,
    *,
    stderr: TextIO,
    repo_root: Path | None = None,
) -> int:
    _maybe_load_env(args.env_file, default_dotenv=True)
    root = repo_root if repo_root is not None else _find_repo_root()
    script_path = (root / script_rel).resolve() if root is not None else None
    if (
        script_path is None
        or root is None
        or not script_path.is_relative_to(root.resolve())
        or not script_path.is_file()
    ):
        stderr.write(f"error: benchmark script not found at {script_rel}\n")
        return 1
    extra_args = list(getattr(args, "script_args", ()))
    if extra_args and extra_args[0] == "--":
        extra_args = extra_args[1:]
    completed = subprocess.run([sys.executable, str(script_path), *extra_args], check=False)
    return int(completed.returncode)


def _add_runtime_parsers(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    p_hook = subparsers.add_parser("hook", help="Run as a stdin/stdout security hook for a coding harness")
    p_hook.add_argument("--harness", choices=list(HARNESS_NAMES), default="generic")
    p_hook.add_argument("--profile", default=None)
    p_hook.add_argument("--mode", choices=["enforce", "shadow"], default=None)
    p_hook.add_argument("--on-backend-error", choices=["fail_closed", "fail_open"], default=None)
    p_hook.add_argument("--policy-path", action="append", default=None)
    p_hook.add_argument("--provider", choices=["aistudio", "vertex"], default=None)
    p_hook.add_argument("--model", default=None)
    p_hook.add_argument("--env-file", default=None)

    p_serve = subparsers.add_parser("serve", help="Run the FastAPI HTTP guardrail server (requires agia[api])")
    p_serve.add_argument("--host", default=None, help="Bind host (default: $HOST or 127.0.0.1)")
    p_serve.add_argument("--port", type=int, default=None, help="Bind port (default: $PORT or 8000)")
    p_serve.add_argument("--mount-mcp", action="store_true", help="Mount MCP Streamable HTTP at /mcp")
    p_serve.add_argument("--allowed-host", action="append", default=None)
    p_serve.add_argument("--allowed-origin", action="append", default=None)
    p_serve.add_argument("--profile", default=None)
    p_serve.add_argument("--mode", choices=["enforce", "shadow"], default=None)
    p_serve.add_argument("--on-backend-error", choices=["fail_closed", "fail_open"], default=None)
    p_serve.add_argument("--policy-path", action="append", default=None)
    p_serve.add_argument("--provider", choices=["aistudio", "vertex"], default=None)
    p_serve.add_argument("--model", default=None)
    p_serve.add_argument("--env-file", default=None)

    p_mcp = subparsers.add_parser("mcp", help="Run the AGIA MCP server (requires agia[mcp])")
    p_mcp.add_argument("--transport", choices=["stdio", "streamable-http"], default="stdio")
    p_mcp.add_argument("--host", default=None)
    p_mcp.add_argument("--port", type=int, default=None)
    p_mcp.add_argument("--allowed-host", action="append", default=None)
    p_mcp.add_argument("--allowed-origin", action="append", default=None)
    p_mcp.add_argument("--profile", default=None)
    p_mcp.add_argument("--mode", choices=["enforce", "shadow"], default=None)
    p_mcp.add_argument("--on-backend-error", choices=["fail_closed", "fail_open"], default=None)
    p_mcp.add_argument("--policy-path", action="append", default=None)
    p_mcp.add_argument("--provider", choices=["aistudio", "vertex"], default=None)
    p_mcp.add_argument("--model", default=None)
    p_mcp.add_argument("--env-file", default=None)

    p_bench = subparsers.add_parser("bench", add_help=False, help="Run reproducible IT-security benchmarks")
    p_bench.add_argument("--env-file", default=None)
    p_bench.add_argument("script_args", nargs=argparse.REMAINDER)

    p_cal = subparsers.add_parser(
        "calibrate", add_help=False, help="Calibrate YAML check thresholds on the calibration split"
    )
    p_cal.add_argument("--env-file", default=None)
    p_cal.add_argument("script_args", nargs=argparse.REMAINDER)


def build_parser() -> argparse.ArgumentParser:
    """Construct the root argparse CLI parser for AGIA."""
    parser = argparse.ArgumentParser(
        prog="agia",
        description="AGIA: AI Guardrail for Intelligent Agents built on Google Gemini Decision 1.",
    )
    parser.add_argument("--version", action="version", version=f"agia {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_check = subparsers.add_parser(
        "check", help="Evaluate text or multimodal attachments against AGIA security policies"
    )
    p_check.add_argument("text", nargs="?", default=None, help="Text to inspect (or '-' for stdin)")
    p_check.add_argument("--file", default=None, help="Read input text from a UTF-8 file")
    p_check.add_argument(
        "--attachment",
        action="append",
        default=None,
        help="Path to an image or PDF file to inspect (repeatable)",
    )
    p_check.add_argument(
        "--resolution",
        choices=["low", "medium", "high", "ultra_high"],
        default="low",
        help="Media resolution for --attachment files (default: low)",
    )
    p_check.add_argument("--profile", default=None, help="Named policy profile (e.g. default, strict)")
    p_check.add_argument("--checks", nargs="+", default=None, help="Explicit subset of check IDs")
    p_check.add_argument("--mode", choices=["enforce", "shadow"], default=None, help="Enforcement mode")
    p_check.add_argument("--on-backend-error", choices=["fail_closed", "fail_open"], default=None)
    p_check.add_argument("--policy-path", action="append", default=None, help="Extra YAML pack file or dir")
    p_check.add_argument("--provider", choices=["aistudio", "vertex"], default=None)
    p_check.add_argument("--model", default=None)
    p_check.add_argument("--format", dest="output_format", choices=["text", "json"], default="text")
    p_check.add_argument("--env-file", default=None, help="Explicit .env file to load")

    p_checks = subparsers.add_parser("checks", help="Inspect or validate YAML policy packs")
    checks_sub = p_checks.add_subparsers(dest="checks_command", required=True)
    p_checks_list = checks_sub.add_parser("list", help="List registered checks and profiles")
    p_checks_list.add_argument("--policy-path", action="append", default=None)
    p_checks_list.add_argument("--enabled-only", action="store_true")
    p_checks_list.add_argument("--format", dest="output_format", choices=["text", "json"], default="text")

    p_checks_val = checks_sub.add_parser("validate", help="Validate built-in and custom YAML packs")
    p_checks_val.add_argument("--policy-path", action="append", default=None)

    p_doctor = subparsers.add_parser("doctor", help="Check local configuration, policies, extras, and connectivity")
    p_doctor.add_argument("--live", action="store_true", help="Run a tiny live gemini-decision-1 probe")
    p_doctor.add_argument("--policy-path", action="append", default=None)
    p_doctor.add_argument("--provider", choices=["aistudio", "vertex"], default=None)
    p_doctor.add_argument("--model", default=None)
    p_doctor.add_argument("--format", dest="output_format", choices=["text", "json"], default="text")
    p_doctor.add_argument("--env-file", default=None, help="Explicit .env file to load (defaults to .env if present)")

    _add_runtime_parsers(subparsers)
    return parser


def _dispatch(
    args: argparse.Namespace,
    *,
    guardian: Any | None,
    stdin: TextIO,
    stdout: TextIO,
    stderr: TextIO,
) -> int:
    command = args.command
    if command == "check":
        _maybe_load_env(args.env_file, default_dotenv=False)
        text = _read_check_input(args, stdin=stdin)
        return asyncio.run(_run_check(args, text=text, guardian=guardian, stdout=stdout, stderr=stderr))
    if command == "checks":
        if args.checks_command == "list":
            return _run_checks_list(args, stdout=stdout)
        return _run_checks_validate(args, stdout=stdout, stderr=stderr)
    if command == "doctor":
        return asyncio.run(_run_doctor(args, guardian=guardian, stdout=stdout, stderr=stderr))
    if command == "hook":
        return asyncio.run(_run_hook(args, guardian=guardian, stdin=stdin, stdout=stdout))
    if command == "serve":
        return _run_serve(args, stderr=stderr)
    if command == "mcp":
        return _run_mcp(args, stderr=stderr)
    if command == "bench":
        return _run_benchmark_script("benchmarks/run_benchmark.py", args, stderr=stderr)
    if command == "calibrate":
        return _run_benchmark_script("benchmarks/calibrate.py", args, stderr=stderr)
    stderr.write(f"error: unknown command {command!r}\n")
    return 1


def _parse_passthrough_args(
    raw_argv: Sequence[str],
    parser: argparse.ArgumentParser,
) -> argparse.Namespace | None:
    """Parse bench/calibrate pass-through args preserving flag order while extracting --env-file."""
    if not raw_argv or raw_argv[0] not in {"bench", "calibrate"}:
        return None
    command = raw_argv[0]
    env_file: str | None = None
    script_args: list[str] = []
    idx = 1
    while idx < len(raw_argv):
        arg = raw_argv[idx]
        if arg == "--":
            script_args.extend(raw_argv[idx + 1 :])
            break
        if arg == "--env-file":
            if idx + 1 >= len(raw_argv):
                parser.error("--env-file requires a value")
            env_file = raw_argv[idx + 1]
            idx += 2
            continue
        if arg.startswith("--env-file="):
            env_file = arg.split("=", 1)[1]
            idx += 1
            continue
        script_args.append(arg)
        idx += 1
    return argparse.Namespace(command=command, env_file=env_file, script_args=script_args)


def main(
    argv: Sequence[str] | None = None,
    *,
    guardian: Any | None = None,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> int:
    """CLI entrypoint returning process exit code (0=ok, 1=error, 2=blocked)."""
    ensure_stderr_logging(json_output=True)
    parser = build_parser()
    raw_argv = list(argv) if argv is not None else sys.argv[1:]
    passthrough = _parse_passthrough_args(raw_argv, parser)
    args = passthrough if passthrough is not None else parser.parse_args(raw_argv)
    in_stream = stdin if stdin is not None else sys.stdin
    out_stream = stdout if stdout is not None else sys.stdout
    err_stream = stderr if stderr is not None else sys.stderr
    try:
        return _dispatch(args, guardian=guardian, stdin=in_stream, stdout=out_stream, stderr=err_stream)
    except (AgiaError, FileNotFoundError, ValueError) as exc:
        err_stream.write(f"error: {exc}\n")
        return 1
