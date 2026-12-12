"""Shared internal helpers for AGIA agent-framework and harness integrations."""

from __future__ import annotations

import json
from typing import Any

from agia.models import GuardResult


def stringify_value(value: Any) -> str:
    """Deterministically stringify arbitrary SDK objects or payloads for guardrail inspection."""
    return value if isinstance(value, str) else json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)


def parse_tool_args(raw_args: Any) -> dict[str, Any]:
    """Normalize dict, JSON string, or non-dict tool arguments into a non-lossy dict."""
    if isinstance(raw_args, dict):
        return dict(raw_args)
    if isinstance(raw_args, str):
        if not raw_args.strip():
            return {}
        try:
            loaded = json.loads(raw_args)
            if isinstance(loaded, dict):
                return loaded
        except ValueError:
            pass
        return {"raw": raw_args}
    if raw_args is not None:
        return {"raw": raw_args}
    return {}


def build_tool_block_payload(
    block_message: str,
    result: GuardResult,
    *,
    default_reason: str = "tool_policy_violation",
    include_blocked_checks: bool = False,
) -> dict[str, Any]:
    """Build a uniform, audit-correlatable tool-block response dict across SDK adapters."""
    payload: dict[str, Any] = {
        "error": block_message,
        "blocked_by": "agia",
        "verdict": result.verdict,
        "request_id": result.request_id,
        "reason": result.reason or default_reason,
    }
    if include_blocked_checks:
        payload["blocked"] = True
        payload["blocked_checks"] = [c.check_id for c in result.checks if c.verdict == "block"]
    return payload
