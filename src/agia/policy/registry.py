"""Layered policy pack loader with non-destructive merge semantics."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from importlib.resources import files
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from agia.config import DECISIONS_MAX_QUESTIONS, EnforcementMode
from agia.exceptions import InputValidationError, PolicyConfigError
from agia.models import ThresholdOverride
from agia.policy.schema import CheckDefinition, PolicyPack, ProfileDefinition

_YAML_SUFFIXES: frozenset[str] = frozenset({".yaml", ".yml"})
_BASE_LOCKED_TOOL_PROFILES: frozenset[str] = frozenset({"agent_tool_guard", "strict"})


def resolve_default_tool_profile(default_profile: str) -> str:
    """Return the default profile for tool-call surfaces without downgrading hardened servers."""
    return "agent_tool_guard" if default_profile == "default" else default_profile


def enforce_server_policy_lock(
    registry: PolicyRegistry,
    *,
    default_profile: str,
    server_enforcement_mode: EnforcementMode,
    allow_request_overrides: bool,
    profile: str | None,
    enforcement_mode: EnforcementMode | None = None,
    checks: Sequence[str] | None = None,
    threshold_overrides: Mapping[str, ThresholdOverride] | None = None,
    is_tool_call: bool = False,
) -> None:
    """Enforce server-side policy lock across HTTP and MCP endpoints when overrides are disabled."""
    if allow_request_overrides:
        return
    if enforcement_mode == "shadow" or checks is not None or bool(threshold_overrides):
        raise InputValidationError(
            "Per-request policy overrides (shadow mode, custom check lists, or threshold overrides) "
            "are disabled on this server.",
            code="policy_override_forbidden",
            status_code=403,
        )
    if profile is None:
        return
    resolved = registry.get_profile(profile)
    if server_enforcement_mode != "shadow" and resolved.enforcement_mode == "shadow":
        raise InputValidationError(
            f"Shadow profile {profile!r} is disabled on an enforcing server.",
            code="policy_override_forbidden",
            status_code=403,
        )
    if not is_tool_call:
        if profile != default_profile:
            raise InputValidationError(
                f"Profile override {profile!r} is disabled on this server "
                f"(locked to server profile {default_profile!r}).",
                code="policy_override_forbidden",
                status_code=403,
            )
        return
    allowed_tool = _BASE_LOCKED_TOOL_PROFILES if default_profile == "default" else frozenset({default_profile})
    if profile not in allowed_tool:
        raise InputValidationError(
            f"Profile {profile!r} is not permitted for tool-call evaluation on this server.",
            code="policy_override_forbidden",
            status_code=403,
        )


def _merge_profile_overrides(
    profile_name: str,
    parent_overrides: Mapping[str, ThresholdOverride],
    child_overrides: Mapping[str, ThresholdOverride],
) -> dict[str, ThresholdOverride]:
    merged: dict[str, ThresholdOverride] = dict(parent_overrides)
    for cid, child_ov in child_overrides.items():
        parent_ov = merged.get(cid)
        if parent_ov is None:
            merged[cid] = child_ov
            continue
        merged_flag = child_ov.flag if child_ov.flag is not None else parent_ov.flag
        merged_block = child_ov.block if child_ov.block is not None else parent_ov.block
        if merged_flag is not None and merged_block is not None and merged_flag > merged_block:
            msg = (
                f"Profile {profile_name!r} merged threshold_override for {cid!r} has "
                f"flag ({merged_flag}) > block ({merged_block})"
            )
            raise PolicyConfigError(msg)
        merged[cid] = ThresholdOverride(flag=merged_flag, block=merged_block)
    return merged


def _parse_yaml_pack(raw_text: str, source: str) -> PolicyPack:
    try:
        loaded: Any = yaml.safe_load(raw_text)
    except yaml.YAMLError as exc:
        msg = f"Invalid YAML in policy pack {source}: {exc}"
        raise PolicyConfigError(msg) from exc
    if not isinstance(loaded, dict):
        msg = f"Policy pack {source} must deserialize to a YAML mapping"
        raise PolicyConfigError(msg)
    try:
        return PolicyPack.model_validate(loaded)
    except ValidationError as exc:
        msg = f"Schema validation failed for policy pack {source}: {exc}"
        raise PolicyConfigError(msg) from exc


class PolicyRegistry:
    """Layered registry: built-in packs -> user paths -> inline overrides."""

    def __init__(
        self,
        *,
        load_builtins: bool = True,
        paths: Sequence[Path | str] = (),
        inline_packs: Sequence[PolicyPack] = (),
    ) -> None:
        self._checks: dict[str, CheckDefinition] = {}
        self._profiles: dict[str, ProfileDefinition] = {}
        self._loaded_packs: list[PolicyPack] = []
        self._digest: str | None = None
        self._resolved_profiles: dict[str, ProfileDefinition] = {}

        if load_builtins:
            self.load_builtin_packs()
        for path in paths:
            self.load_path(Path(path))
        for pack in inline_packs:
            self.register_pack(pack)

    def _invalidate_cache(self) -> None:
        self._digest = None
        self._resolved_profiles.clear()

    def load_builtin_packs(self) -> int:
        """Load built-in YAML packs bundled in `agia.packs`."""
        packs_root = files("agia").joinpath("packs")
        if not packs_root.is_dir():
            return 0
        entries = sorted(
            (
                item
                for item in packs_root.iterdir()
                if item.is_file() and Path(item.name).suffix.lower() in _YAML_SUFFIXES
            ),
            key=lambda item: item.name,
        )
        loaded = 0
        for entry in entries:
            pack = _parse_yaml_pack(entry.read_text(encoding="utf-8"), source=f"builtin:{entry.name}")
            self.register_pack(pack)
            loaded += 1
        return loaded

    def load_path(self, path: Path | str) -> int:
        """Load a single YAML pack file or every YAML file in a directory."""
        target = Path(path)
        if not target.exists():
            msg = f"Policy path does not exist: {target}"
            raise PolicyConfigError(msg)
        if target.is_file():
            pack = _parse_yaml_pack(target.read_text(encoding="utf-8"), source=str(target))
            self.register_pack(pack)
            return 1
        if target.is_dir():
            yaml_files = sorted(
                (child for child in target.iterdir() if child.is_file() and child.suffix.lower() in _YAML_SUFFIXES),
                key=lambda child: child.name,
            )
            loaded = 0
            for yaml_file in yaml_files:
                pack = _parse_yaml_pack(yaml_file.read_text(encoding="utf-8"), source=str(yaml_file))
                self.register_pack(pack)
                loaded += 1
            return loaded
        msg = f"Policy path must be a file or directory: {target}"
        raise PolicyConfigError(msg)

    def register_pack(self, pack: PolicyPack) -> None:
        """Merge a PolicyPack non-destructively (higher layers override matching IDs)."""
        self._loaded_packs.append(pack)
        for check in pack.checks:
            self._checks[check.id] = check
        for profile in pack.profiles:
            self._profiles[profile.name] = profile
        self._invalidate_cache()

    def register_check(self, check: CheckDefinition) -> None:
        """Register or override a single CheckDefinition inline."""
        self._checks[check.id] = check
        self._invalidate_cache()

    def register_profile(self, profile: ProfileDefinition) -> None:
        """Register or override a single ProfileDefinition inline."""
        self._profiles[profile.name] = profile
        self._invalidate_cache()

    def get_check(self, check_id: str) -> CheckDefinition:
        """Return a check definition by ID or raise PolicyConfigError."""
        if check_id not in self._checks:
            msg = f"Unknown check id: {check_id!r}"
            raise PolicyConfigError(msg)
        return self._checks[check_id]

    def list_checks(self, *, enabled_only: bool = False) -> list[CheckDefinition]:
        """Return all registered check definitions."""
        checks = list(self._checks.values())
        if enabled_only:
            return [check for check in checks if check.enabled]
        return checks

    def _get_raw_profile(self, name: str) -> ProfileDefinition:
        if name not in self._profiles:
            msg = f"Unknown profile: {name!r}"
            raise PolicyConfigError(msg)
        return self._profiles[name]

    def _resolve_profile(self, name: str, *, _seen: frozenset[str] = frozenset()) -> ProfileDefinition:
        if not _seen and name in self._resolved_profiles:
            return self._resolved_profiles[name]
        profile = self._get_raw_profile(name)
        if profile.extends is None:
            if not _seen:
                self._resolved_profiles[name] = profile
            return profile
        if name in _seen:
            msg = f"Profile inheritance cycle detected involving {name!r}"
            raise PolicyConfigError(msg)
        parent = self._resolve_profile(profile.extends, _seen=_seen | {name})
        excluded = set(profile.exclude_checks)
        merged_checks = [cid for cid in parent.checks if cid not in excluded]
        for cid in profile.checks:
            if cid not in merged_checks:
                merged_checks.append(cid)
        if not merged_checks:
            msg = f"Profile {profile.name!r} resolved to zero checks after exclusions"
            raise PolicyConfigError(msg)
        if len(merged_checks) > DECISIONS_MAX_QUESTIONS:
            msg = f"Profile {profile.name!r} has {len(merged_checks)} checks (max {DECISIONS_MAX_QUESTIONS})"
            raise PolicyConfigError(msg)
        merged_overrides = _merge_profile_overrides(
            profile.name,
            parent.threshold_overrides,
            profile.threshold_overrides,
        )
        resolved = ProfileDefinition(
            name=profile.name,
            description=profile.description or parent.description,
            checks=merged_checks,
            enforcement_mode=profile.enforcement_mode or parent.enforcement_mode,
            threshold_overrides=merged_overrides,
        )
        if not _seen:
            self._resolved_profiles[name] = resolved
        return resolved

    def get_profile(self, name: str) -> ProfileDefinition:
        """Return a profile definition by name (with inheritance resolved) or raise PolicyConfigError."""
        return self._resolve_profile(name)

    def list_profiles(self) -> list[ProfileDefinition]:
        """Return all registered profile definitions with inheritance resolved."""
        return [self._resolve_profile(name) for name in self._profiles]

    def list_packs(self) -> list[PolicyPack]:
        """Return a copy of all loaded PolicyPack objects in load order."""
        return list(self._loaded_packs)

    def policy_digest(self) -> str:
        """Return a deterministic 16-char SHA-256 provenance digest of active checks and profiles."""
        if self._digest is None:
            canonical = {
                "checks": [self._checks[k].model_dump(mode="json") for k in sorted(self._checks)],
                "profiles": [self._profiles[k].model_dump(mode="json") for k in sorted(self._profiles)],
            }
            raw = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
            self._digest = hashlib.sha256(raw).hexdigest()[:16]
        return self._digest

    def validate(self) -> list[str]:
        """Validate cross-references and inheritance between profiles and checks; return warnings or raise."""
        warnings: list[str] = []
        for name, raw_profile in self._profiles.items():
            resolved = self._resolve_profile(name)
            if len(resolved.checks) > DECISIONS_MAX_QUESTIONS:
                msg = f"Profile {resolved.name!r} has {len(resolved.checks)} checks (max {DECISIONS_MAX_QUESTIONS})"
                raise PolicyConfigError(msg)
            for check_id in (*resolved.checks, *raw_profile.exclude_checks):
                if check_id not in self._checks:
                    msg = f"Profile {resolved.name!r} references unknown check id {check_id!r}"
                    raise PolicyConfigError(msg)
            warnings.extend(
                f"Profile {resolved.name!r} includes disabled check {check_id!r}"
                for check_id in resolved.checks
                if not self._checks[check_id].enabled
            )
            for override_id in resolved.threshold_overrides:
                if override_id not in self._checks:
                    msg = f"Profile {resolved.name!r} threshold_override references unknown check id {override_id!r}"
                    raise PolicyConfigError(msg)
        return warnings

    def resolve_checks(
        self,
        *,
        profile: str | None = None,
        check_ids: Sequence[str] | None = None,
    ) -> tuple[list[CheckDefinition], ProfileDefinition | None]:
        """Resolve the ordered list of checks to evaluate for a request."""
        resolved_profile: ProfileDefinition | None = None
        if check_ids is not None:
            ids = list(dict.fromkeys(check_ids))
            if not ids:
                msg = "check_ids must contain at least one check id"
                raise PolicyConfigError(msg)
            if profile is not None:
                resolved_profile = self._resolve_profile(profile)
            resolved = [self.get_check(cid) for cid in ids]
            disabled = [c.id for c in resolved if not c.enabled]
            if disabled:
                msg = f"Explicitly requested disabled check(s): {', '.join(disabled)}"
                raise PolicyConfigError(msg)
        elif profile is not None:
            resolved_profile = self._resolve_profile(profile)
            resolved = [self.get_check(cid) for cid in resolved_profile.checks if self.get_check(cid).enabled]
        else:
            resolved = self.list_checks(enabled_only=True)

        if len(resolved) > DECISIONS_MAX_QUESTIONS:
            msg = f"Resolved check count ({len(resolved)}) exceeds Decisions API limit ({DECISIONS_MAX_QUESTIONS})"
            raise PolicyConfigError(msg)
        return resolved, resolved_profile
