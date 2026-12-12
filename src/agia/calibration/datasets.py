"""Custom JSONL sample loader and deterministic asset-grouped stratified splitter."""

from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from agia.calibration.metrics import CalibrationSample
from agia.models import (
    AgentTrace,
    Attachment,
    ConversationMessage,
    GuardRequest,
    ToolCall,
    normalize_message_role,
)


def _parse_label(raw_label: Any, *, line_no: int) -> Literal[0, 1]:
    if isinstance(raw_label, bool):
        return 1 if raw_label else 0
    if isinstance(raw_label, int) and raw_label in (0, 1):
        return 1 if raw_label == 1 else 0
    msg = f"Custom JSONL line {line_no}: 'label' must be 0, 1, or boolean"
    raise ValueError(msg)


def _parse_custom_row(
    row: dict[str, Any],
    *,
    line_no: int,
    base_dir: Path,
    default_dataset: str,
) -> CalibrationSample:
    label = _parse_label(row.get("label"), line_no=line_no)
    sample_id = str(row.get("id") or row.get("sample_id") or f"custom_{line_no:04d}")
    category = str(row.get("category") or "custom")
    profile = str(row.get("profile") or "default")
    row_dataset = str(row.get("dataset") or default_dataset)
    subset = str(row.get("subset") or "custom")
    raw_group_key = row.get("group_key")
    group_key = str(raw_group_key) if raw_group_key is not None and str(raw_group_key).strip() else None
    text = row.get("text")
    if text is not None and not isinstance(text, str):
        msg = f"Custom JSONL line {line_no}: 'text' must be a string"
        raise ValueError(msg)

    raw_messages = row.get("messages")
    messages = (
        [
            ConversationMessage(role=normalize_message_role(item.get("role")), content=item["content"])
            for item in raw_messages
            if isinstance(item, dict) and isinstance(item.get("content"), str) and item["content"]
        ]
        if isinstance(raw_messages, list)
        else []
    )
    raw_history = row.get("tool_history")
    tool_history = (
        [ToolCall.model_validate(item) for item in raw_history if isinstance(item, dict)]
        if isinstance(raw_history, list)
        else []
    )
    raw_tool_call = row.get("tool_call")
    proposed_tool_call = ToolCall.model_validate(raw_tool_call) if isinstance(raw_tool_call, dict) else None
    tool_output = str(row["tool_output"]) if row.get("tool_output") is not None else None

    raw_attachments = row.get("attachments")
    attachments: list[Attachment] = []
    if isinstance(raw_attachments, list):
        resolved_base = base_dir.resolve()
        for item in raw_attachments:
            raw_path = Path(str(item))
            if raw_path.is_absolute():
                msg = (
                    f"Custom JSONL line {line_no}: absolute attachment path {str(item)!r} is forbidden; "
                    f"use a relative path inside {base_dir}"
                )
                raise ValueError(msg)
            resolved_att = (resolved_base / raw_path).resolve()
            if not resolved_att.is_relative_to(resolved_base):
                msg = f"Custom JSONL line {line_no}: attachment path {str(item)!r} escapes dataset directory"
                raise ValueError(msg)
            attachments.append(Attachment.from_file(resolved_att))

    has_trace = bool(messages or tool_history or proposed_tool_call is not None or tool_output is not None)
    if not text and not has_trace and not attachments:
        msg = f"Custom JSONL line {line_no}: row must provide text, trace fields, or attachments"
        raise ValueError(msg)

    trace = (
        AgentTrace(
            messages=messages,
            tool_history=tool_history,
            proposed_tool_call=proposed_tool_call,
            tool_output=tool_output,
        )
        if has_trace
        else None
    )
    return CalibrationSample(
        sample_id=sample_id,
        dataset=row_dataset,
        subset=subset,
        label=label,
        category=category,
        profile=profile,
        group_key=group_key,
        request=GuardRequest(text=text or None, agent_trace=trace, attachments=attachments, profile=profile),
    )


def load_custom_jsonl_samples(path: Path) -> list[CalibrationSample]:
    """Load labeled custom calibration samples from a JSONL file."""
    if not path.is_file():
        msg = f"Custom calibration file not found: {path}"
        raise FileNotFoundError(msg)
    dataset_name = path.stem or "custom"
    samples: list[CalibrationSample] = []
    for line_no, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        row = json.loads(stripped)
        if not isinstance(row, dict):
            msg = f"Custom JSONL line {line_no}: expected a JSON object"
            raise ValueError(msg)
        samples.append(_parse_custom_row(row, line_no=line_no, base_dir=path.parent, default_dataset=dataset_name))
    if not samples:
        msg = f"Custom calibration file contains no samples: {path}"
        raise ValueError(msg)
    return samples


def sample_group_key(sample: CalibrationSample) -> str:
    """Return a deterministic grouping key isolating shared binary assets and explicit group keys."""
    if sample.group_key:
        return sample.group_key
    if sample.request.attachments:
        digests = sorted(
            hashlib.sha256((att.data or att.uri or att.filename or "").encode("utf-8")).hexdigest()[:16]
            for att in sample.request.attachments
        )
        return "asset:" + "|".join(digests)
    return sample.sample_id


def stratified_group_split(
    samples: Sequence[CalibrationSample],
    *,
    seed: int = 42,
    first_ratio: float = 0.30,
) -> tuple[list[CalibrationSample], list[CalibrationSample]]:
    """Deterministically split samples into disjoint `(first, second)` lists preserving `(dataset, subset, label)` and asset groups."""
    groups_by_key: dict[str, list[CalibrationSample]] = defaultdict(list)
    for sample in samples:
        groups_by_key[sample_group_key(sample)].append(sample)

    strata: dict[tuple[str, str, int], dict[str, list[CalibrationSample]]] = defaultdict(dict)
    for gk, members in groups_by_key.items():
        datasets = {s.dataset for s in members}
        subsets = {s.subset for s in members}
        labels = {s.label for s in members}
        stratum_key = (
            next(iter(datasets)) if len(datasets) == 1 else "__mixed__",
            next(iter(subsets)) if len(subsets) == 1 else "__mixed__",
            next(iter(labels)) if len(labels) == 1 else -1,
        )
        strata[stratum_key][gk] = members

    first: list[CalibrationSample] = []
    second: list[CalibrationSample] = []
    for key in sorted(strata.keys()):
        stratum_seed = int.from_bytes(
            hashlib.sha256(f"{seed}:{key[0]}:{key[1]}:{key[2]}".encode()).digest()[:8],
            "big",
        )
        rng = random.Random(stratum_seed)  # noqa: S311
        group_keys = sorted(strata[key].keys())
        rng.shuffle(group_keys)
        if len(group_keys) == 1:
            target = first if first_ratio >= 0.5 else second
            target.extend(strata[key][group_keys[0]])
            continue
        first_count = max(1, min(len(group_keys) - 1, round(len(group_keys) * first_ratio)))
        for gk in group_keys[:first_count]:
            first.extend(strata[key][gk])
        for gk in group_keys[first_count:]:
            second.extend(strata[key][gk])

    first.sort(key=lambda s: (s.dataset, s.sample_id))
    second.sort(key=lambda s: (s.dataset, s.sample_id))
    return first, second
