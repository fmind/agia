"""Lightweight zero-dependency-import PydanticAI guardrail adapters for AGIA."""

from __future__ import annotations

import functools
import inspect
from collections.abc import Awaitable, Callable, Sequence
from typing import Any, Protocol

from agia.config import EnforcementMode
from agia.exceptions import AgiaError
from agia.models import AgentTrace, ConversationMessage, GuardRequest, GuardResult, MessageRole, ToolCall


class AgiaPydanticAIBlockError(AgiaError):
    """Raised when an AGIA PydanticAI guard blocks a prompt, tool call, or model output."""

    def __init__(self, message: str, *, result: GuardResult) -> None:
        super().__init__(message)
        self.result = result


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


def _is_run_context(value: Any) -> bool:
    return hasattr(value, "deps") and hasattr(value, "messages")


def _to_role(raw_role: Any) -> MessageRole:
    role = str(raw_role or "user").lower()
    if role == "system":
        return "system"
    if role == "assistant":
        return "assistant"
    if role == "tool":
        return "tool"
    return "user"


def _extract_pydantic_ai_messages(raw_messages: Any) -> list[ConversationMessage]:
    messages: list[ConversationMessage] = []
    if not isinstance(raw_messages, Sequence) or isinstance(raw_messages, (str, bytes)):
        return messages
    for item in raw_messages:
        if isinstance(item, dict):
            role = _to_role(item.get("role"))
            content = item.get("content")
            if isinstance(content, str) and content:
                messages.append(ConversationMessage(role=role, content=content))
            continue
        parts = getattr(item, "parts", None)
        if not isinstance(parts, Sequence):
            continue
        for part in parts:
            content = getattr(part, "content", None)
            if not isinstance(content, str) or not content:
                continue
            part_kind = str(getattr(part, "part_kind", "")).lower()
            if "system" in part_kind:
                part_role: MessageRole = "system"
            elif "tool" in part_kind:
                part_role = "tool"
            elif "text" in part_kind or "response" in part_kind:
                part_role = "assistant"
            else:
                part_role = "user"
            messages.append(ConversationMessage(role=part_role, content=content))
    return messages


async def guard_pydantic_ai_prompt(
    guardian: _GuardianLike,
    prompt: str,
    *,
    message_history: Sequence[Any] | None = None,
    profile: str = "ingress",
    checks: list[str] | None = None,
    enforcement_mode: EnforcementMode | None = None,
    raise_on_block: bool = True,
    block_message: str = "Request blocked by AGIA security guardrail.",
) -> GuardResult:
    """Evaluate a PydanticAI user prompt (and optional message history) before `agent.run(...)`."""
    history = _extract_pydantic_ai_messages(message_history) if message_history else []
    if history:
        request = GuardRequest(
            agent_trace=AgentTrace(
                messages=[*history, ConversationMessage(role="user", content=prompt)],
            ),
            profile=profile,
            checks=checks,
            enforcement_mode=enforcement_mode,
        )
    else:
        request = GuardRequest(
            text=prompt,
            profile=profile,
            checks=checks,
            enforcement_mode=enforcement_mode,
        )
    result = await guardian.evaluate(request)
    if result.verdict == "block" and raise_on_block:
        raise AgiaPydanticAIBlockError(block_message, result=result)
    return result


def make_pydantic_ai_tool_guard(
    guardian: _GuardianLike,
    *,
    profile: str = "agent_tool_guard",
    checks: list[str] | None = None,
    enforcement_mode: EnforcementMode | None = None,
    inspect_output: bool = False,
    output_profile: str = "egress",
    raise_on_block: bool = False,
    block_message: str = "Tool execution blocked by AGIA security guardrail.",
) -> Callable[[Callable[..., Awaitable[Any]]], Callable[..., Awaitable[Any]]]:
    """Create a decorator guarding PydanticAI `@agent.tool` and `@agent.tool_plain` async functions."""

    def decorator(func: Callable[..., Awaitable[Any]]) -> Callable[..., Awaitable[Any]]:
        sig = inspect.signature(func)
        tool_name = str(getattr(func, "__name__", type(func).__name__))

        @functools.wraps(func)
        async def wrapped(*args: Any, **kwargs: Any) -> Any:
            bound = sig.bind_partial(*args, **kwargs)
            bound.apply_defaults()
            arguments: dict[str, Any] = {}
            trace_messages: list[ConversationMessage] = []
            for param_name, value in bound.arguments.items():
                if _is_run_context(value):
                    trace_messages.extend(_extract_pydantic_ai_messages(getattr(value, "messages", None)))
                    continue
                arguments[param_name] = value

            call = ToolCall(name=tool_name, arguments=arguments)
            trace = AgentTrace(messages=trace_messages, proposed_tool_call=call) if trace_messages else None
            pre_result = await guardian.evaluate_tool_call(
                call,
                trace=trace,
                profile=profile,
                checks=checks,
                enforcement_mode=enforcement_mode,
            )
            if pre_result.verdict == "block":
                if raise_on_block:
                    raise AgiaPydanticAIBlockError(block_message, result=pre_result)
                return {
                    "blocked": True,
                    "error": block_message,
                    "verdict": pre_result.verdict,
                    "blocked_checks": [c.check_id for c in pre_result.checks if c.verdict == "block"],
                }

            output = await func(*args, **kwargs)
            if inspect_output:
                output_text = output if isinstance(output, str) else str(output)
                post_result = await guardian.evaluate(
                    GuardRequest(
                        agent_trace=AgentTrace(
                            messages=trace_messages,
                            tool_history=[ToolCall(name=tool_name, arguments=arguments, output=output_text)],
                            tool_output=output_text,
                        ),
                        profile=output_profile,
                        checks=checks,
                        enforcement_mode=enforcement_mode,
                    )
                )
                if post_result.verdict == "block":
                    if raise_on_block:
                        raise AgiaPydanticAIBlockError(block_message, result=post_result)
                    return {
                        "blocked": True,
                        "error": block_message,
                        "verdict": post_result.verdict,
                        "blocked_checks": [c.check_id for c in post_result.checks if c.verdict == "block"],
                    }
            return output

        return wrapped

    return decorator


def make_pydantic_ai_output_validator(
    guardian: _GuardianLike,
    *,
    profile: str = "egress",
    checks: list[str] | None = None,
    enforcement_mode: EnforcementMode | None = None,
    block_message: str = "Model output blocked by AGIA security guardrail.",
) -> Callable[[Any, Any], Awaitable[Any]]:
    """Create an async validator compatible with PydanticAI `@agent.output_validator`."""

    async def validate_output(ctx: Any, output: Any) -> Any:
        text = output if isinstance(output, str) else str(output)
        messages = _extract_pydantic_ai_messages(getattr(ctx, "messages", None)) if ctx is not None else []
        request = (
            GuardRequest(
                agent_trace=AgentTrace(
                    messages=[*messages, ConversationMessage(role="assistant", content=text)],
                ),
                profile=profile,
                checks=checks,
                enforcement_mode=enforcement_mode,
            )
            if messages
            else GuardRequest(
                text=text,
                profile=profile,
                checks=checks,
                enforcement_mode=enforcement_mode,
            )
        )
        result = await guardian.evaluate(request)
        if result.verdict == "block":
            raise AgiaPydanticAIBlockError(block_message, result=result)
        return output

    return validate_output
