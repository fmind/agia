"""Layered policy pack loader with non-destructive merge semantics."""

from __future__ import annotations

from collections.abc import Sequence
from importlib.resources import files
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from agia.config import DECISIONS_MAX_QUESTIONS
from agia.exceptions import PolicyConfigError
from agia.policy.schema import CheckDefinition, PolicyPack, ProfileDefinition

_YAML_SUFFIXES: frozenset[str] = frozenset({".yaml", ".yml"})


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

        if load_builtins:
            self.load_builtin_packs()
        for path in paths:
            self.load_path(Path(path))
        for pack in inline_packs:
            self.register_pack(pack)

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

    def register_check(self, check: CheckDefinition) -> None:
        """Register or override a single CheckDefinition inline."""
        self._checks[check.id] = check

    def register_profile(self, profile: ProfileDefinition) -> None:
        """Register or override a single ProfileDefinition inline."""
        self._profiles[profile.name] = profile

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

    def get_profile(self, name: str) -> ProfileDefinition:
        """Return a profile definition by name or raise PolicyConfigError."""
        if name not in self._profiles:
            msg = f"Unknown profile: {name!r}"
            raise PolicyConfigError(msg)
        return self._profiles[name]

    def list_profiles(self) -> list[ProfileDefinition]:
        """Return all registered profile definitions."""
        return list(self._profiles.values())

    def list_packs(self) -> list[PolicyPack]:
        """Return a copy of all loaded PolicyPack objects in load order."""
        return list(self._loaded_packs)

    def validate(self) -> list[str]:
        """Validate cross-references between profiles and checks; return warnings or raise."""
        warnings: list[str] = []
        for profile in self._profiles.values():
            if len(profile.checks) > DECISIONS_MAX_QUESTIONS:
                msg = f"Profile {profile.name!r} has {len(profile.checks)} checks (max {DECISIONS_MAX_QUESTIONS})"
                raise PolicyConfigError(msg)
            for check_id in profile.checks:
                if check_id not in self._checks:
                    msg = f"Profile {profile.name!r} references unknown check id {check_id!r}"
                    raise PolicyConfigError(msg)
                if not self._checks[check_id].enabled:
                    warnings.append(f"Profile {profile.name!r} includes disabled check {check_id!r}")
            for override_id in profile.threshold_overrides:
                if override_id not in self._checks:
                    msg = f"Profile {profile.name!r} threshold_override references unknown check id {override_id!r}"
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
            if profile is not None and profile in self._profiles:
                resolved_profile = self._profiles[profile]
            resolved = [self.get_check(cid) for cid in ids]
        elif profile is not None:
            resolved_profile = self.get_profile(profile)
            resolved = [self.get_check(cid) for cid in resolved_profile.checks if self.get_check(cid).enabled]
        else:
            resolved = self.list_checks(enabled_only=True)

        if len(resolved) > DECISIONS_MAX_QUESTIONS:
            msg = f"Resolved check count ({len(resolved)}) exceeds Decisions API limit ({DECISIONS_MAX_QUESTIONS})"
            raise PolicyConfigError(msg)
        return resolved, resolved_profile
