"""Shared `.env` allowlist loading, CLI config overlay, and server bind resolution."""

from __future__ import annotations

import argparse
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from agia.config import AgiaConfig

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


def maybe_load_env(env_file: str | None, *, default_dotenv: bool = False) -> None:
    """Load an explicit `--env-file` or optional CWD `.env` into `os.environ`."""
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


def merged_policy_paths(cli_paths: Sequence[str] | None) -> tuple[Path, ...]:
    """Merge `AGIA_POLICY_PATHS` from environment with explicit CLI `--policy-path` values."""
    base = AgiaConfig.from_env().policy_paths
    extra = tuple(Path(p) for p in (cli_paths or ()))
    return (*base, *extra)


def build_config_from_args(args: argparse.Namespace) -> AgiaConfig:
    """Build an AgiaConfig from environment variables overlaid with explicit CLI flags."""
    base = AgiaConfig.from_env()
    provider_updates: dict[str, Any] = {}
    if getattr(args, "provider", None):
        provider_updates["provider"] = str(args.provider)
    if getattr(args, "model", None):
        provider_updates["model"] = str(args.model)

    config_updates: dict[str, Any] = {}
    if provider_updates:
        config_updates["provider"] = {**base.provider.model_dump(), **provider_updates}
    if getattr(args, "profile", None):
        config_updates["default_profile"] = str(args.profile)
    if getattr(args, "mode", None):
        config_updates["enforcement_mode"] = str(args.mode)
    if getattr(args, "on_backend_error", None):
        config_updates["on_backend_error"] = str(args.on_backend_error)
    cli_paths = tuple(Path(p) for p in (getattr(args, "policy_path", None) or ()))
    if cli_paths:
        config_updates["policy_paths"] = (*base.policy_paths, *cli_paths)
    if not config_updates:
        return base
    return AgiaConfig.model_validate({**base.model_dump(), **config_updates})


def resolve_server_bind(args: argparse.Namespace) -> tuple[str, int]:
    """Resolve bind `(host, port)` from CLI args and standard AGIA/server env vars."""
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
