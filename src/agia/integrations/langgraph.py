"""Lightweight zero-dependency-import LangGraph guard helpers for AGIA."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from typing import Any, Literal, Protocol

from agia.config import EnforcementMode
from agia.models import AgentTrace, ConversationMessage, GuardRequest, GuardResult, MessageRole, ToolCall, Verdict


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


def _to_message_role(raw_role: Any) -> MessageRole:
    role = str(raw_role or "user").lower()
    if role in {"human", "user"}:
        return "user"
    if role in {"ai", "assistant", "model"}:
        return "assistant"
    if role == "system":
        return "system"
    if role == "tool":
        return "tool"
    return "user"


def _extract_messages(raw_value: Any) -> list[ConversationMessage]:
    messages: list[ConversationMessage] = []
    if not isinstance(raw_value, list):
        return messages
    for item in raw_value:
        if isinstance(item, dict):
            role = _to_message_role(item.get("role") or item.get("type"))
            content = item.get("content")
            if isinstance(content, str) and content:
                messages.append(ConversationMessage(role=role, content=content))
        else:
            role = _to_message_role(getattr(item, "role", None) or getattr(item, "type", None))
            content = getattr(item, "content", None)
            if isinstance(content, str) and content:
                messages.append(ConversationMessage(role=role, content=content))
    return messages


def make_guard_node(
    guardian: _GuardianLike,
    *,
    profile: str | None = None,
    checks: list[str] | None = None,
    enforcement_mode: EnforcementMode | None = None,
    input_key: str = "messages",
    state_verdict_key: str = "agia_verdict",
    state_result_key: str = "agia_result",
) -> Callable[[Mapping[str, Any]], Awaitable[dict[str, Any]]]:
    """Create an async LangGraph node that evaluates state messages or text."""

    async def guard_node(state: Mapping[str, Any]) -> dict[str, Any]:
        raw_input = state.get(input_key)
        if isinstance(raw_input, str) and raw_input:
            request = GuardRequest(
                text=raw_input,
                profile=profile,
                checks=checks,
                enforcement_mode=enforcement_mode,
            )
        else:
            messages = _extract_messages(raw_input)
            if not messages:
                return {state_verdict_key: "allow", state_result_key: None}
            request = GuardRequest(
                agent_trace=AgentTrace(messages=messages),
                profile=profile,
                checks=checks,
                enforcement_mode=enforcement_mode,
            )

        result = await guardian.evaluate(request)
        return {
            state_verdict_key: result.verdict,
            state_result_key: result.model_dump(mode="json"),
        }

    return guard_node


def make_tool_guard(
    guardian: _GuardianLike,
    *,
    profile: str = "agent_tool_guard",
    checks: list[str] | None = None,
    enforcement_mode: EnforcementMode | None = None,
    block_message: str = "Tool execution blocked by AGIA security guardrail.",
) -> Callable[
    [str, dict[str, Any], Callable[[dict[str, Any]], Awaitable[Any]], AgentTrace | None],
    Awaitable[Any],
]:
    """Create an async wrapper that guards a tool invocation before executing it."""

    async def guarded_call(
        tool_name: str,
        arguments: dict[str, Any],
        executor: Callable[[dict[str, Any]], Awaitable[Any]],
        trace: AgentTrace | None = None,
    ) -> Any:
        call = ToolCall(name=tool_name, arguments=dict(arguments))
        result = await guardian.evaluate_tool_call(
            call,
            trace=trace,
            profile=profile,
            checks=checks,
            enforcement_mode=enforcement_mode,
        )
        if result.verdict == "block":
            return {
                "error": block_message,
                "blocked_by": "agia",
                "verdict": result.verdict,
                "request_id": result.request_id,
                "reason": result.reason or "tool_policy_violation",
            }
        return await executor(arguments)

    return guarded_call


def route_on_verdict(
    state: Mapping[str, Any],
    *,
    verdict_key: str = "agia_verdict",
) -> Literal["allow", "flag", "block"]:
    """Conditional edge router for LangGraph based on AGIA's stored verdict."""
    verdict: Any = state.get(verdict_key, "allow")
    valid: tuple[Verdict, ...] = ("allow", "flag", "block")
    if verdict in valid:
        return verdict
    return "block"
