"""Stdin/stdout hook adapters for coding-agent harnesses (agy, claude, pi, opencode, generic)."""

from __future__ import annotations

import json
from typing import Any, Literal

from agia.config import EnforcementMode
from agia.engine import GuardianLike
from agia.exceptions import InputValidationError
from agia.integrations._common import parse_tool_args, stringify_value
from agia.models import AgentTrace, GuardRequest, GuardResult, ToolCall
from agia.policy.registry import resolve_default_tool_profile

HarnessName = Literal["agy", "claude", "pi", "opencode", "generic"]
HARNESS_NAMES: tuple[HarnessName, ...] = ("agy", "claude", "pi", "opencode", "generic")

BLOCK_EXIT_CODE = 2


def _extract_event_name(payload: dict[str, Any]) -> str | None:
    for key in ("hook_event_name", "event", "hook", "type"):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _extract_tool_name(payload: dict[str, Any]) -> str | None:
    for key in ("tool_name", "toolName", "tool"):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    tool_call = payload.get("tool_call")
    if isinstance(tool_call, dict):
        name = tool_call.get("name")
        if isinstance(name, str) and name.strip():
            return name.strip()
    return None


def _extract_tool_args(payload: dict[str, Any]) -> dict[str, Any]:
    for key in ("tool_input", "tool_arguments", "arguments", "args", "input"):
        if key not in payload:
            continue
        val = payload[key]
        if val is None or (isinstance(val, str) and not val.strip()):
            continue
        return parse_tool_args(val)
    tool_call = payload.get("tool_call")
    if isinstance(tool_call, dict) and tool_call.get("arguments") is not None:
        return parse_tool_args(tool_call.get("arguments"))
    return {}


def _extract_tool_output(payload: dict[str, Any]) -> str | None:
    for key in ("tool_response", "tool_output", "output", "result"):
        if key in payload and payload[key] is not None:
            return stringify_value(payload[key])
    return None


def _extract_text(payload: dict[str, Any]) -> str | None:
    for key in ("prompt", "text", "content", "message"):
        value = payload.get(key)
        if isinstance(value, str) and value:
            return value
    return None


def parse_hook_payload(
    harness: HarnessName,
    raw_payload: dict[str, Any],
    *,
    profile: str | None = None,
    default_profile: str = "default",
    enforcement_mode: EnforcementMode | None = None,
) -> tuple[GuardRequest, str | None]:
    """Normalize a harness hook JSON payload into a GuardRequest and optional event name."""
    event_name = _extract_event_name(raw_payload)
    tool_name = _extract_tool_name(raw_payload)
    tool_args = _extract_tool_args(raw_payload)
    tool_output = _extract_tool_output(raw_payload)
    text = _extract_text(raw_payload)

    event_lower = (event_name or "").lower()
    is_post_tool = "post" in event_lower or "after" in event_lower or "result" in event_lower
    is_pre_tool = event_lower in {"pretooluse", "pre_tool_use", "before_tool", "tool_call"} or (
        tool_name is not None and not is_post_tool and (tool_output is None or tool_output == "")
    )

    resolved_profile = profile
    if resolved_profile is None and tool_name is not None and is_pre_tool:
        resolved_profile = resolve_default_tool_profile(default_profile)

    trace: AgentTrace | None = None
    if tool_name is not None or tool_output is not None:
        if is_pre_tool and tool_name is not None:
            proposed = ToolCall(name=tool_name, arguments=tool_args)
            trace = AgentTrace(proposed_tool_call=proposed, tool_output=tool_output or None)
        elif tool_output is not None:
            history = [ToolCall(name=tool_name, arguments=tool_args, output=tool_output)] if tool_name else []
            trace = AgentTrace(tool_history=history, tool_output=tool_output)
        else:
            proposed = ToolCall(name=tool_name, arguments=tool_args) if tool_name is not None else None
            trace = AgentTrace(proposed_tool_call=proposed)

    if text is None and trace is None:
        msg = f"Hook payload for harness {harness!r} contains no text, tool call, or tool output to inspect"
        raise InputValidationError(msg, code="empty_hook_payload", status_code=422)

    metadata: dict[str, str] = {"harness": harness}
    if event_name is not None:
        metadata["hook_event"] = event_name

    request = GuardRequest(
        text=text,
        agent_trace=trace,
        profile=resolved_profile,
        enforcement_mode=enforcement_mode,
        metadata=metadata,
    )
    return request, event_name


def _format_hook_envelope(
    harness: HarnessName,
    *,
    blocked: bool,
    reason: str,
    summary: dict[str, Any],
    event_name: str | None = None,
) -> tuple[dict[str, Any], int]:
    exit_code = BLOCK_EXIT_CODE if blocked else 0
    if harness in {"agy", "claude"}:
        return {
            "decision": "block" if blocked else "allow",
            "reason": reason,
            "hookSpecificOutput": {
                "hookEventName": event_name or "PreToolUse",
                "permissionDecision": "deny" if blocked else "allow",
                "permissionDecisionReason": reason,
            },
            "agia": summary,
        }, exit_code

    return {
        "allow": not blocked,
        "verdict": summary["verdict"],
        "detected_verdict": summary["detected_verdict"],
        "shadow": summary["shadow"],
        "reason": reason,
        "agia": summary,
    }, exit_code


def format_hook_response(
    harness: HarnessName,
    result: GuardResult,
    *,
    event_name: str | None = None,
) -> tuple[dict[str, Any], int]:
    """Format a GuardResult for the target coding-agent harness and return (payload, exit_code)."""
    blocked = result.verdict == "block"
    reason = result.reason or (
        "Blocked by AGIA security guardrail" if blocked else "Allowed by AGIA security guardrail"
    )
    summary: dict[str, Any] = {
        "request_id": result.request_id,
        "verdict": result.verdict,
        "detected_verdict": result.detected_verdict,
        "shadow": result.shadow,
        "degraded": result.degraded,
        "profile": result.profile,
    }
    return _format_hook_envelope(harness, blocked=blocked, reason=reason, summary=summary, event_name=event_name)


def format_hook_error_response(
    harness: HarnessName,
    *,
    reason: str,
    event_name: str | None = None,
) -> tuple[dict[str, Any], int]:
    """Format a fail-closed deny response when hook input validation or backend evaluation fails."""
    summary: dict[str, Any] = {
        "request_id": None,
        "verdict": "block",
        "detected_verdict": "block",
        "shadow": False,
        "degraded": False,
        "profile": None,
    }
    return _format_hook_envelope(harness, blocked=True, reason=reason, summary=summary, event_name=event_name)


async def run_hook_stdin(
    guardian: GuardianLike,
    *,
    harness: HarnessName,
    raw_stdin: str,
    profile: str | None = None,
    enforcement_mode: EnforcementMode | None = None,
) -> tuple[dict[str, Any], int]:
    """Parse raw stdin JSON from a harness, evaluate with AGIA, and format the hook response."""
    try:
        parsed: Any = json.loads(raw_stdin)
    except json.JSONDecodeError as exc:
        msg = f"Invalid JSON on hook stdin: {exc.msg}"
        raise InputValidationError(msg, code="invalid_hook_json", status_code=400) from exc
    if not isinstance(parsed, dict):
        msg = "Hook stdin payload must be a JSON object"
        raise InputValidationError(msg, code="invalid_hook_json", status_code=400)

    request, event_name = parse_hook_payload(
        harness,
        parsed,
        profile=profile,
        default_profile=guardian.config.default_profile,
        enforcement_mode=enforcement_mode,
    )
    result = await guardian.evaluate(request)
    return format_hook_response(harness, result, event_name=event_name)
