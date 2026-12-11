"""Zero-dependency-import Google ADK callback factories for AGIA."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from typing import Any, Protocol

from agia.config import EnforcementMode
from agia.models import AgentTrace, ConversationMessage, GuardRequest, GuardResult, MessageRole, ToolCall


class _GuardianLike(Protocol):
    async def evaluate(self, request: GuardRequest) -> GuardResult: ...

    async def evaluate_tool_call(
        self,
        tool_call: ToolCall,
        *,
        trace: AgentTrace | None = None,
        profile: str = "agent_tool_guard",
        checks: list[str] | None = None,
        enforcement_mode: EnforcementMode | None = None,
    ) -> GuardResult: ...


def _extract_part_text(part: Any) -> str | None:
    if isinstance(part, str):
        return part
    if isinstance(part, dict):
        text = part.get("text")
        return str(text) if text is not None else None
    text = getattr(part, "text", None)
    return str(text) if text is not None else None


def _normalize_role(raw_role: Any) -> MessageRole:
    role = str(raw_role or "user").lower()
    if role == "model":
        return "assistant"
    if role == "system":
        return "system"
    if role == "assistant":
        return "assistant"
    if role == "tool":
        return "tool"
    return "user"


def _extract_llm_request(llm_request: Any) -> tuple[str | None, list[ConversationMessage]]:
    """Extract optional system context and messages from a duck-typed ADK LlmRequest."""
    system_context: str | None = None
    config = getattr(llm_request, "config", None)
    if config is not None:
        sys_inst = getattr(config, "system_instruction", None)
        if isinstance(sys_inst, str) and sys_inst.strip():
            system_context = sys_inst

    contents = getattr(llm_request, "contents", None)
    if contents is None and isinstance(llm_request, dict):
        contents = llm_request.get("contents")
        raw_sys = llm_request.get("system_instruction")
        if isinstance(raw_sys, str) and raw_sys.strip():
            system_context = raw_sys

    messages: list[ConversationMessage] = []
    if isinstance(contents, list):
        for content in contents:
            role_raw = content.get("role") if isinstance(content, dict) else getattr(content, "role", "user")
            parts = content.get("parts") if isinstance(content, dict) else getattr(content, "parts", None)
            texts: list[str] = []
            if isinstance(parts, list):
                for part in parts:
                    part_text = _extract_part_text(part)
                    if part_text:
                        texts.append(part_text)
            elif isinstance(content, str):
                texts.append(content)
            if texts:
                role = _normalize_role(role_raw)
                messages.append(ConversationMessage(role=role, content="\n".join(texts)))
    return system_context, messages


def _stringify_tool_output(tool_response: Any) -> str:
    if isinstance(tool_response, str):
        return tool_response
    try:
        return json.dumps(tool_response, sort_keys=True, default=str)
    except TypeError:
        return str(tool_response)


def make_before_model_callback(
    guardian: _GuardianLike,
    *,
    profile: str | None = None,
    checks: list[str] | None = None,
    enforcement_mode: EnforcementMode | None = None,
    block_message: str = "Request blocked by AGIA security guardrail.",
    block_response_factory: Callable[[GuardResult], Any] | None = None,
) -> Callable[[Any, Any], Awaitable[Any | None]]:
    """Create an async ADK `before_model_callback` that blocks unsafe prompts."""

    async def before_model_callback(callback_context: Any, llm_request: Any) -> Any | None:
        _ = callback_context
        system_context, messages = _extract_llm_request(llm_request)
        if not messages:
            raw_text = getattr(llm_request, "text", None)
            if isinstance(raw_text, str) and raw_text:
                request = GuardRequest(
                    text=raw_text,
                    profile=profile,
                    checks=checks,
                    enforcement_mode=enforcement_mode,
                )
            else:
                return None
        else:
            request = GuardRequest(
                agent_trace=AgentTrace(system_context=system_context, messages=messages),
                profile=profile,
                checks=checks,
                enforcement_mode=enforcement_mode,
            )

        result = await guardian.evaluate(request)
        if result.verdict != "block":
            return None
        if block_response_factory is not None:
            return block_response_factory(result)
        return {
            "content": {"role": "model", "parts": [{"text": block_message}]},
            "blocked_by": "agia",
            "request_id": result.request_id,
            "reason": result.reason or "policy_violation",
        }

    return before_model_callback


def make_before_tool_callback(
    guardian: _GuardianLike,
    *,
    profile: str = "agent_tool_guard",
    checks: list[str] | None = None,
    enforcement_mode: EnforcementMode | None = None,
    block_message: str = "Tool call blocked by AGIA security guardrail.",
) -> Callable[[Any, dict[str, Any], Any], Awaitable[dict[str, Any] | None]]:
    """Create an async ADK `before_tool_callback` that inspects proposed tool calls."""

    async def before_tool_callback(
        tool: Any,
        args: dict[str, Any],
        tool_context: Any,
    ) -> dict[str, Any] | None:
        _ = tool_context
        tool_name = str(getattr(tool, "name", tool))
        call = ToolCall(name=tool_name, arguments=dict(args))
        result = await guardian.evaluate_tool_call(
            call,
            profile=profile,
            checks=checks,
            enforcement_mode=enforcement_mode,
        )
        if result.verdict != "block":
            return None
        return {
            "error": block_message,
            "blocked_by": "agia",
            "verdict": result.verdict,
            "request_id": result.request_id,
            "reason": result.reason or "tool_policy_violation",
        }

    return before_tool_callback


def make_after_tool_callback(
    guardian: _GuardianLike,
    *,
    profile: str | None = None,
    checks: list[str] | None = None,
    enforcement_mode: EnforcementMode | None = None,
    block_message: str = "Tool output redacted by AGIA security guardrail.",
) -> Callable[[Any, dict[str, Any], Any, Any], Awaitable[dict[str, Any] | None]]:
    """Create an async ADK `after_tool_callback` that screens untrusted tool outputs."""

    async def after_tool_callback(
        tool: Any,
        args: dict[str, Any],
        tool_context: Any,
        tool_response: Any,
    ) -> dict[str, Any] | None:
        _ = tool_context
        tool_name = str(getattr(tool, "name", tool))
        output_text = _stringify_tool_output(tool_response)
        trace = AgentTrace(
            proposed_tool_call=ToolCall(name=tool_name, arguments=dict(args)),
            tool_output=output_text,
        )
        result = await guardian.evaluate(
            GuardRequest(
                agent_trace=trace,
                profile=profile,
                checks=checks,
                enforcement_mode=enforcement_mode,
            )
        )
        if result.verdict != "block":
            return None
        return {
            "error": block_message,
            "blocked_by": "agia",
            "verdict": result.verdict,
            "request_id": result.request_id,
            "reason": result.reason or "tool_output_policy_violation",
        }

    return after_tool_callback
