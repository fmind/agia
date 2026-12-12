"""Command-line interface for AGIA (stdlib argparse, zero extra dependencies)."""

from __future__ import annotations

import argparse
import asyncio
import importlib
import importlib.util
import json
import os
import sys
from collections.abc import MutableMapping, Sequence
from pathlib import Path
from typing import Any, TextIO

from pydantic import ValidationError

from agia import AgiaGuardian, __version__
from agia.cli.env import (
    build_config_from_args,
    load_env_file,
    maybe_load_env,
    merged_policy_paths,
    resolve_server_bind,
)
from agia.config import AgiaConfig, BackendErrorPolicy, EnforcementMode
from agia.exceptions import AgiaError, BackendUnavailableError, PolicyConfigError
from agia.integrations.harnesses import (
    BLOCK_EXIT_CODE,
    HARNESS_NAMES,
    HarnessName,
    format_hook_error_response,
    run_hook_stdin,
)
from agia.models import Attachment, DecisionQuestion, GuardRequest, GuardResult
from agia.observability import ensure_stderr_logging
from agia.policy.registry import PolicyRegistry

_resolve_server_bind = resolve_server_bind  # Re-exported for compatibility.
_ = load_env_file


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
    mode_arg: EnforcementMode | None = args.mode if args.mode in ("enforce", "shadow") else None
    try:
        request = GuardRequest(
            text=text or None,
            attachments=attachments,
            profile=args.profile,
            checks=args.checks or None,
            enforcement_mode=mode_arg,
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
    registry = PolicyRegistry(paths=merged_policy_paths(args.policy_path))
    checks = registry.list_checks(enabled_only=args.enabled_only)
    profiles = registry.list_profiles()
    if args.output_format == "json":
        payload = {
            "policy_digest": registry.policy_digest(),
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

    stdout.write(f"Checks ({len(checks)}, digest={registry.policy_digest()}):\n")
    for check in checks:
        state = "enabled" if check.enabled else "disabled"
        owasp_suffix = f", owasp=[{', '.join(check.owasp)}]" if check.owasp else ""
        stdout.write(
            f"  - {check.id} ({check.type}, {check.category}, {state}, "
            f"flag={check.thresholds.flag}, block={check.thresholds.block}{owasp_suffix})\n"
        )
    stdout.write(f"Profiles ({len(profiles)}):\n")
    stdout.writelines(
        f"  - {prof.name} ({prof.enforcement_mode or 'inherit'}, {len(prof.checks)} checks)\n" for prof in profiles
    )
    return 0


def _run_checks_validate(args: argparse.Namespace, *, stdout: TextIO, stderr: TextIO) -> int:
    try:
        registry = PolicyRegistry(paths=merged_policy_paths(args.policy_path))
        warnings = registry.validate()
    except PolicyConfigError as exc:
        stderr.write(f"policy validation failed: {exc}\n")
        return 1
    stdout.write(
        f"OK: {len(registry.list_checks())} checks and {len(registry.list_profiles())} profiles validated "
        f"(digest={registry.policy_digest()}).\n"
    )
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
    maybe_load_env(args.env_file, default_dotenv=True)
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


def _sanitize_hook_error_reason(exc: Exception) -> str:
    if isinstance(exc, ValidationError):
        return "AGIA fail-closed error: invalid hook input structure"
    if isinstance(exc, AgiaError | FileNotFoundError):
        return f"AGIA fail-closed error: {exc}"
    return f"AGIA fail-closed error ({type(exc).__name__})"


async def _run_hook(
    args: argparse.Namespace,
    *,
    guardian: Any | None,
    stdin: TextIO,
    stdout: TextIO,
) -> int:
    harness: HarnessName = args.harness
    requested_mode: EnforcementMode | None = args.mode if args.mode in ("enforce", "shadow") else None
    effective_mode: EnforcementMode = requested_mode or "enforce"
    owns_guardian = guardian is None
    active: Any | None = None
    on_backend_error: BackendErrorPolicy = "fail_closed"
    try:
        maybe_load_env(args.env_file, default_dotenv=False)
        raw_stdin = stdin.read()
        config = build_config_from_args(args)
        effective_mode = requested_mode or config.enforcement_mode
        on_backend_error = config.on_backend_error
        active = guardian if guardian is not None else _create_guardian(config)
        payload, exit_code = await run_hook_stdin(
            active,
            harness=harness,
            raw_stdin=raw_stdin,
            profile=args.profile,
            enforcement_mode=requested_mode,
        )
    except Exception as exc:
        is_retryable_fail_open = (
            isinstance(exc, BackendUnavailableError) and exc.retryable and on_backend_error == "fail_open"
        )
        if effective_mode != "shadow" and not is_retryable_fail_open:
            err_payload, err_code = format_hook_error_response(
                harness,
                reason=_sanitize_hook_error_reason(exc),
            )
            stdout.write(json.dumps(err_payload) + "\n")
            return err_code
        raise
    finally:
        if owns_guardian and active is not None:
            await active.aclose()

    stdout.write(json.dumps(payload) + "\n")
    return exit_code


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
    if getattr(args, "allow_request_overrides", False):
        target["AGIA_API_ALLOW_REQUEST_OVERRIDES"] = "true"
    target["AGIA_API_HOST"] = host
    target["AGIA_API_PORT"] = str(port)
    for attr, env_name in _SERVE_STR_ENV_MAP:
        value = getattr(args, attr, None)
        if value:
            target[env_name] = str(value)
    if getattr(args, "policy_path", None):
        existing = [p.strip() for p in target.get("AGIA_POLICY_PATHS", "").split(",") if p.strip()]
        merged = list(dict.fromkeys([*existing, *(str(p) for p in args.policy_path)]))
        target["AGIA_POLICY_PATHS"] = ",".join(merged)
    if getattr(args, "allowed_host", None):
        hosts_json = json.dumps(list(args.allowed_host))
        target["AGIA_API_ALLOWED_HOSTS"] = hosts_json
        target["AGIA_API_MCP_ALLOWED_HOSTS"] = hosts_json
    if getattr(args, "allowed_origin", None):
        target["AGIA_API_MCP_ALLOWED_ORIGINS"] = json.dumps(list(args.allowed_origin))


def _run_serve(args: argparse.Namespace, *, stderr: TextIO) -> int:
    maybe_load_env(args.env_file, default_dotenv=False)
    if not _has_module("fastapi") or not _has_module("granian"):
        stderr.write("error: API server requires optional extra: uv pip install 'agia[api]'\n")
        return 1
    host, port = resolve_server_bind(args)
    _propagate_serve_env(args, host=host, port=port)
    granian_module = importlib.import_module("granian")
    granian_cls: Any = granian_module.Granian
    granian_kwargs: dict[str, Any] = {
        "address": host,
        "port": port,
        "interface": "asgi",
        "factory": True,
    }
    workers = getattr(args, "workers", None)
    if workers is not None:
        granian_kwargs["workers"] = int(workers)
    server = granian_cls("agia.api.app:create_app", **granian_kwargs)
    server.serve()
    return 0


def _run_mcp(args: argparse.Namespace, *, stderr: TextIO) -> int:
    maybe_load_env(args.env_file, default_dotenv=False)
    if not _has_module("mcp"):
        stderr.write("error: MCP server requires optional extra: uv pip install 'agia[mcp]'\n")
        return 1
    mcp_module = importlib.import_module("agia.mcp.server")
    config = build_config_from_args(args)
    allow_overrides = bool(getattr(args, "allow_request_overrides", False))
    server = mcp_module.create_mcp_server(config=config, allow_request_overrides=allow_overrides)
    if args.transport == "stdio":
        server.run(transport="stdio")
        return 0
    host, port = resolve_server_bind(args)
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


async def _run_calibrate(
    args: argparse.Namespace,
    *,
    guardian: Any | None,
    stdout: TextIO,
    stderr: TextIO,
) -> int:
    maybe_load_env(args.env_file, default_dotenv=False)
    if args.max_usd <= 0.0:
        stderr.write("error: --max-usd must be > 0\n")
        return 1
    if not (0.0 <= args.val_ratio < 0.8):
        stderr.write("error: --val-ratio must be in [0.0, 0.8)\n")
        return 1

    from agia.calibration import (
        DryRunFakeBackend,
        format_opt_metric,
        load_custom_jsonl_samples,
        render_calibration_markdown,
        run_calibration_pipeline,
    )

    samples = load_custom_jsonl_samples(Path(args.input_jsonl))
    config = build_config_from_args(args).model_copy(update={"short_circuit_on_precheck_block": False})
    apply_paths = tuple(config.policy_paths) if args.apply else ()
    if args.apply and not apply_paths:
        stderr.write("error: --apply requires at least one --policy-path (or AGIA_POLICY_PATHS) YAML file/dir\n")
        return 1

    owns_guardian = guardian is None
    if guardian is not None:
        active = guardian
    elif args.dry_run:
        active = AgiaGuardian(config=config, backend=DryRunFakeBackend())
    else:
        active = _create_guardian(config)

    try:
        report = await run_calibration_pipeline(
            active,
            samples,
            split_label="custom",
            target_fpr=args.target_fpr,
            max_usd=args.max_usd,
            concurrency=args.concurrency,
            profile_override=args.profile,
            val_ratio=args.val_ratio,
            dry_run=bool(args.dry_run),
            apply_paths=apply_paths,
        )
    finally:
        if owns_guardian:
            await active.aclose()

    out_dir = Path(".cache/benchmarks")
    json_path = Path(args.output_json) if args.output_json else out_dir / "calibration_custom.json"
    md_path = Path(args.output_md) if args.output_md else out_dir / "calibration_custom.md"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_calibration_markdown(report), encoding="utf-8")

    overall = report["overall_metrics"]
    joint = report["joint_calibrated_overall"]
    total_spend = float(report.get("total_spend_usd", overall["total_cost_usd"]))
    stdout.write(
        f"Calibration complete ({overall['total']} trials, feasible={report['feasible']}, "
        f"cost=${total_spend:.6f}, budget_tripped={report['budget_tripped']}).\n"
        f"Joint-cal: P={format_opt_metric(joint['precision'])} R={format_opt_metric(joint['recall'])} "
        f"F1={format_opt_metric(joint['f1'])} FPR={format_opt_metric(joint['fpr'], percent=True)}\n"
        f"Wrote {json_path} and {md_path}\n"
    )
    if report["applied_files"]:
        stdout.write(f"Applied thresholds to: {', '.join(report['applied_files'])}\n")
    elif report.get("apply_skipped_reason"):
        stderr.write(f"warning: --apply skipped ({report['apply_skipped_reason']})\n")
    return 0


def _add_common_config_args(
    parser: argparse.ArgumentParser,
    *,
    include_profile: bool = True,
    include_mode: bool = True,
    include_error_policy: bool = True,
    env_help: str | None = None,
) -> None:
    if include_profile:
        parser.add_argument("--profile", default=None, help="Named policy profile (e.g. default, strict)")
    if include_mode:
        parser.add_argument("--mode", choices=["enforce", "shadow"], default=None, help="Enforcement mode")
    if include_error_policy:
        parser.add_argument("--on-backend-error", choices=["fail_closed", "fail_open"], default=None)
    parser.add_argument("--policy-path", action="append", default=None, help="Extra YAML pack file or dir")
    parser.add_argument("--provider", choices=["aistudio", "vertex"], default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--env-file", default=None, help=env_help or "Explicit .env file to load")


def _add_runtime_parsers(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    p_hook = subparsers.add_parser("hook", help="Run as a stdin/stdout security hook for a coding harness")
    p_hook.add_argument("--harness", choices=list(HARNESS_NAMES), default="generic")
    _add_common_config_args(p_hook)

    p_serve = subparsers.add_parser("serve", help="Run the FastAPI HTTP guardrail server (requires agia[api])")
    p_serve.add_argument("--host", default=None, help="Bind host (default: $HOST or 127.0.0.1)")
    p_serve.add_argument("--port", type=int, default=None, help="Bind port (default: $PORT or 8000)")
    p_serve.add_argument("--workers", type=int, default=None, help="Granian ASGI worker count")
    p_serve.add_argument("--mount-mcp", action="store_true", help="Mount MCP Streamable HTTP at /mcp")
    p_serve.add_argument(
        "--allow-request-overrides",
        action="store_true",
        help="Allow per-request shadow mode, custom check lists, and threshold overrides (disabled by default)",
    )
    p_serve.add_argument("--allowed-host", action="append", default=None)
    p_serve.add_argument("--allowed-origin", action="append", default=None)
    _add_common_config_args(p_serve)

    p_mcp = subparsers.add_parser("mcp", help="Run the AGIA MCP server (requires agia[mcp])")
    p_mcp.add_argument("--transport", choices=["stdio", "streamable-http"], default="stdio")
    p_mcp.add_argument("--host", default=None)
    p_mcp.add_argument("--port", type=int, default=None)
    p_mcp.add_argument("--allowed-host", action="append", default=None)
    p_mcp.add_argument("--allowed-origin", action="append", default=None)
    p_mcp.add_argument(
        "--allow-request-overrides",
        action="store_true",
        help="Allow MCP tool callers to pass custom check subsets or non-tool profiles (disabled by default)",
    )
    _add_common_config_args(p_mcp)

    p_cal = subparsers.add_parser(
        "calibrate",
        help="Calibrate check thresholds on a labeled JSONL dataset (works from installed wheel)",
    )
    p_cal.add_argument("--input", dest="input_jsonl", required=True, help="Labeled JSONL dataset path")
    p_cal.add_argument("--target-fpr", type=float, default=0.025, help="Target max combined FPR (default: 0.025)")
    p_cal.add_argument(
        "--val-ratio",
        type=float,
        default=0.30,
        help="Held-out validation split ratio inside custom JSONL (default: 0.30; 0.0 disables)",
    )
    p_cal.add_argument("--max-usd", type=float, default=0.50, help="Hard USD spend cap")
    p_cal.add_argument("--concurrency", type=int, default=6, help="Concurrent batch size")
    p_cal.add_argument("--dry-run", action="store_true", help="Run offline using DryRunFakeBackend")
    p_cal.add_argument("--apply", action="store_true", help="Apply calibrated thresholds to --policy-path packs")
    p_cal.add_argument("--output-json", default=None, help="Path for JSON calibration report")
    p_cal.add_argument("--output-md", default=None, help="Path for Markdown calibration report")
    _add_common_config_args(p_cal, include_mode=False, include_error_policy=False)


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
    p_check.add_argument("--checks", nargs="+", default=None, help="Explicit subset of check IDs")
    p_check.add_argument("--format", dest="output_format", choices=["text", "json"], default="text")
    _add_common_config_args(p_check)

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
    p_doctor.add_argument("--format", dest="output_format", choices=["text", "json"], default="text")
    _add_common_config_args(
        p_doctor,
        include_profile=False,
        include_mode=False,
        include_error_policy=False,
        env_help="Explicit .env file to load (defaults to .env if present)",
    )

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
        maybe_load_env(args.env_file, default_dotenv=False)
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
    if command == "calibrate":
        return asyncio.run(_run_calibrate(args, guardian=guardian, stdout=stdout, stderr=stderr))
    stderr.write(f"error: unknown command {command!r}\n")
    return 1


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
    args = parser.parse_args(raw_argv)
    in_stream = stdin if stdin is not None else sys.stdin
    out_stream = stdout if stdout is not None else sys.stdout
    err_stream = stderr if stderr is not None else sys.stderr
    try:
        return _dispatch(args, guardian=guardian, stdin=in_stream, stdout=out_stream, stderr=err_stream)
    except (AgiaError, FileNotFoundError, OSError, ValueError) as exc:
        err_stream.write(f"error: {exc}\n")
        return 1
