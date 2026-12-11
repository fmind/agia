"""Stdin/stdout hook adapters for coding-agent harnesses (agy, claude, pi, opencode, generic)."""

from __future__ import annotations

import json
from typing import Any, Literal, Protocol

from agia.config import EnforcementMode
from agia.exceptions import InputValidationError
from agia.models import AgentTrace, GuardRequest, GuardResult, ToolCall

HarnessName = Literal["agy", "claude", "pi", "opencode", "generic"]
HARNESS_NAMES: tuple[HarnessName, ...] = ("agy", "claude", "pi", "opencode", "generic")

BLOCK_EXIT_CODE = 2


class _GuardianLike(Protocol):
    async def evaluate(self, request: GuardRequest) -> GuardResult: ...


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
        value = payload.get(key)
        if isinstance(value, dict):
            return dict(value)
    tool_call = payload.get("tool_call")
    if isinstance(tool_call, dict):
        args = tool_call.get("arguments")
        if isinstance(args, dict):
            return dict(args)
    return {}


def _extract_tool_output(payload: dict[str, Any]) -> str | None:
    for key in ("tool_response", "tool_output", "output", "result"):
        if key in payload and payload[key] is not None:
            value = payload[key]
            if isinstance(value, str):
                return value
            return json.dumps(value, sort_keys=True, default=str)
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
    enforcement_mode: EnforcementMode | None = None,
) -> tuple[GuardRequest, str | None]:
    """Normalize a harness hook JSON payload into a GuardRequest and optional event name."""
    event_name = _extract_event_name(raw_payload)
    tool_name = _extract_tool_name(raw_payload)
    tool_args = _extract_tool_args(raw_payload)
    tool_output = _extract_tool_output(raw_payload)
    text = _extract_text(raw_payload)

    resolved_profile = profile
    if resolved_profile is None:
        raw_profile = raw_payload.get("profile")
        if isinstance(raw_profile, str) and raw_profile.strip():
            resolved_profile = raw_profile.strip()
        elif tool_name is not None and tool_output is None:
            resolved_profile = "agent_tool_guard"

    trace: AgentTrace | None = None
    if tool_name is not None or tool_output is not None:
        proposed = ToolCall(name=tool_name, arguments=tool_args) if tool_name is not None else None
        trace = AgentTrace(proposed_tool_call=proposed, tool_output=tool_output)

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


def format_hook_response(
    harness: HarnessName,
    result: GuardResult,
    *,
    event_name: str | None = None,
) -> tuple[dict[str, Any], int]:
    """Format a GuardResult for the target coding-agent harness and return (payload, exit_code)."""
    blocked = result.verdict == "block"
    exit_code = BLOCK_EXIT_CODE if blocked else 0
    reason = result.reason or (
        "Blocked by AGIA security guardrail" if blocked else "Allowed by AGIA security guardrail"
    )
    summary = {
        "request_id": result.request_id,
        "verdict": result.verdict,
        "detected_verdict": result.detected_verdict,
        "shadow": result.shadow,
        "degraded": result.degraded,
        "profile": result.profile,
    }

    if harness in {"agy", "claude"}:
        decision = "block" if blocked else "allow"
        permission = "deny" if blocked else "allow"
        payload: dict[str, Any] = {
            "decision": decision,
            "reason": reason,
            "hookSpecificOutput": {
                "hookEventName": event_name or "PreToolUse",
                "permissionDecision": permission,
                "permissionDecisionReason": reason,
            },
            "agia": summary,
        }
        return payload, exit_code

    return {
        "allow": not blocked,
        "verdict": result.verdict,
        "detected_verdict": result.detected_verdict,
        "shadow": result.shadow,
        "reason": reason,
        "agia": summary,
    }, exit_code


async def run_hook_stdin(
    guardian: _GuardianLike,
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
        enforcement_mode=enforcement_mode,
    )
    result = await guardian.evaluate(request)
    return format_hook_response(harness, result, event_name=event_name)
