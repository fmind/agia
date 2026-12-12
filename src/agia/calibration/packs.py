"""Atomic, pre-validated YAML pack threshold updater for AGIA calibration."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from agia.exceptions import PolicyConfigError
from agia.policy.registry import PolicyRegistry
from agia.policy.schema import PolicyPack


def _resolve_target_yaml_files(target_paths: Sequence[Path]) -> list[Path]:
    files_out: list[Path] = []
    for path in target_paths:
        if path.is_file() and path.suffix.lower() in {".yaml", ".yml"} and path.name != "profiles.yaml":
            files_out.append(path)
        elif path.is_dir():
            files_out.extend(
                sorted(
                    p
                    for p in path.iterdir()
                    if p.is_file() and p.suffix.lower() in {".yaml", ".yml"} and p.name != "profiles.yaml"
                )
            )
    return files_out


_YAML_FLOAT = r"[-+]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][-+]?[0-9]+)?"
_YAML_TRAIL = r"(?=[ \t]*(?:#[^\n]*)?(?:\n|$))"


def _patch_check_surgically(content: str, check_id: str, new_flag: float, new_block: float) -> tuple[str, bool]:
    """Patch a check's `thresholds` block in place preserving comments and layout when possible."""
    escaped = re.escape(check_id)
    id_header = rf"(?P<pre>^(?P<indent>[ \t]*)-\s+id:[ \t]+['\"]?{escaped}['\"]?[ \t]*(?:#[^\n]*)?\n"
    body_guard = r"(?:(?!^(?:(?P=indent)-[ \t]+|[^\s#])).)*?"
    # Support both `flag` then `block` and `block` then `flag` with arbitrary indentation and comments.
    pat_fb = re.compile(
        rf"{id_header}{body_guard}[ \t]+thresholds:[ \t]*(?:#[^\n]*)?\n"
        rf"[ \t]+flag:[ \t]+){_YAML_FLOAT}{_YAML_TRAIL}(?P<mid>[ \t]*(?:#[^\n]*)?\n"
        rf"[ \t]+block:[ \t]+){_YAML_FLOAT}{_YAML_TRAIL}",
        re.DOTALL | re.MULTILINE,
    )
    updated, count = pat_fb.subn(rf"\g<pre>{new_flag:.2f}\g<mid>{new_block:.2f}", content, count=1)
    if count == 1:
        return updated, True

    pat_bf = re.compile(
        rf"{id_header}{body_guard}[ \t]+thresholds:[ \t]*(?:#[^\n]*)?\n"
        rf"[ \t]+block:[ \t]+){_YAML_FLOAT}{_YAML_TRAIL}(?P<mid>[ \t]*(?:#[^\n]*)?\n"
        rf"[ \t]+flag:[ \t]+){_YAML_FLOAT}{_YAML_TRAIL}",
        re.DOTALL | re.MULTILINE,
    )
    updated, count = pat_bf.subn(rf"\g<pre>{new_block:.2f}\g<mid>{new_flag:.2f}", content, count=1)
    if count == 1:
        return updated, True
    return content, False


def _verify_patched_pack(
    original: PolicyPack,
    patched: PolicyPack,
    file_updates: Mapping[str, tuple[float, float]],
) -> bool:
    orig_thresholds = {c.id: (c.thresholds.flag, c.thresholds.block) for c in original.checks}
    patched_thresholds = {c.id: (c.thresholds.flag, c.thresholds.block) for c in patched.checks}
    if set(orig_thresholds) != set(patched_thresholds):
        return False
    for cid, (p_flag, p_block) in patched_thresholds.items():
        if cid in file_updates:
            exp_flag, exp_block = file_updates[cid]
            if abs(p_flag - round(exp_flag, 2)) > 1e-9 or abs(p_block - round(exp_block, 2)) > 1e-9:
                return False
        elif (p_flag, p_block) != orig_thresholds[cid]:
            return False
    return True


def _try_surgical_pack_patch(
    content: str,
    orig_pack: PolicyPack,
    file_updates: Mapping[str, tuple[float, float]],
) -> tuple[str, PolicyPack] | None:
    new_content = content
    for check_id, (new_flag, new_block) in file_updates.items():
        patched, matched = _patch_check_surgically(new_content, check_id, new_flag, new_block)
        if not matched:
            return None
        new_content = patched
    try:
        candidate = PolicyPack.model_validate(yaml.safe_load(new_content))
    except yaml.YAMLError, ValidationError, ValueError, TypeError:
        return None
    return (new_content, candidate) if _verify_patched_pack(orig_pack, candidate, file_updates) else None


def _apply_structural_updates(parsed: dict[str, Any], file_updates: Mapping[str, tuple[float, float]]) -> str:
    checks = parsed.get("checks")
    if isinstance(checks, list):
        for item in checks:
            if isinstance(item, dict) and item.get("id") in file_updates:
                new_flag, new_block = file_updates[str(item["id"])]
                item["thresholds"] = {"flag": round(new_flag, 2), "block": round(new_block, 2)}
    return str(yaml.safe_dump(parsed, sort_keys=False, allow_unicode=True))


def _stage_pack_file(
    yaml_file: Path,
    updates: Mapping[str, tuple[float, float]],
) -> tuple[str, PolicyPack] | None:
    content = yaml_file.read_text(encoding="utf-8")
    try:
        loaded = yaml.safe_load(content)
    except yaml.YAMLError as exc:
        msg = f"Invalid YAML in target pack {yaml_file}: {exc}"
        raise PolicyConfigError(msg) from exc
    if not isinstance(loaded, dict) or not isinstance(loaded.get("checks"), list):
        return None
    file_check_ids = {str(item["id"]) for item in loaded["checks"] if isinstance(item, dict) and "id" in item}
    file_updates = {cid: pair for cid, pair in updates.items() if cid in file_check_ids}
    if not file_updates:
        return None

    try:
        orig_pack = PolicyPack.model_validate(loaded)
    except Exception as exc:
        msg = f"Invalid target pack schema {yaml_file}: {exc}"
        raise PolicyConfigError(msg) from exc

    surgical = _try_surgical_pack_patch(content, orig_pack, file_updates)
    if surgical is not None:
        new_content, pack = surgical
    else:
        new_content = _apply_structural_updates(loaded, file_updates)
        try:
            pack = PolicyPack.model_validate(yaml.safe_load(new_content))
        except Exception as exc:
            msg = f"Refusing to write invalid calibrated pack {yaml_file}: {exc}"
            raise PolicyConfigError(msg) from exc
    if new_content == content:
        return None
    return new_content, pack


def apply_recommendations_to_packs(
    recommendations: Sequence[Mapping[str, Any]],
    *,
    target_paths: Sequence[Path],
    repo_root: Path | None = None,
) -> list[str]:
    """Validate patched YAML packs in memory before atomically applying calibrated thresholds."""
    updates = {
        str(item["check_id"]): (float(item["recommended_flag"]), float(item["recommended_block"]))
        for item in recommendations
        if item.get("changed")
    }
    if not updates:
        return []

    staged: dict[Path, str] = {}
    staged_packs: list[PolicyPack] = []
    for yaml_file in _resolve_target_yaml_files(target_paths):
        result = _stage_pack_file(yaml_file, updates)
        if result is not None:
            new_content, pack = result
            staged[yaml_file] = new_content
            staged_packs.append(pack)

    if staged_packs:
        PolicyRegistry(load_builtins=True, paths=target_paths, inline_packs=staged_packs).validate()

    modified_files: list[str] = []
    for yaml_file, new_content in staged.items():
        tmp_file = yaml_file.with_suffix(yaml_file.suffix + ".tmp")
        tmp_file.write_text(new_content, encoding="utf-8")
        tmp_file.replace(yaml_file)
        rel = yaml_file.relative_to(repo_root) if (repo_root and yaml_file.is_relative_to(repo_root)) else yaml_file
        modified_files.append(str(rel))
    return modified_files
