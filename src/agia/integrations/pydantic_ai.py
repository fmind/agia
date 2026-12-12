"""Lightweight zero-dependency-import PydanticAI guardrail adapters for AGIA."""

from __future__ import annotations

import base64
import functools
import inspect
from collections.abc import Awaitable, Callable, Sequence
from typing import Any

from agia.config import EnforcementMode
from agia.engine import GuardianLike
from agia.exceptions import AgiaError
from agia.integrations._common import build_tool_block_payload, parse_tool_args, stringify_value
from agia.models import (
    AgentTrace,
    Attachment,
    ConversationMessage,
    GuardRequest,
    GuardResult,
    MessageRole,
    ToolCall,
    normalize_message_role,
)


class AgiaPydanticAIBlockError(AgiaError):
    """Raised when an AGIA PydanticAI guard blocks a prompt, tool call, or model output."""

    def __init__(self, message: str, *, result: GuardResult) -> None:
        super().__init__(message)
        self.result = result


def _is_run_context(value: Any) -> bool:
    return hasattr(value, "deps") and hasattr(value, "messages")


def _extract_part_content(
    content: Any,
    attachments: list[Attachment],
) -> str | None:
    if isinstance(content, str):
        return content or None
    if isinstance(content, Sequence) and not isinstance(content, (bytes, bytearray)):
        chunks: list[str] = []
        for sub in content:
            if isinstance(sub, str) and sub:
                chunks.append(sub)
            elif (
                hasattr(sub, "data")
                and hasattr(sub, "media_type")
                and isinstance(sub.data, bytes)
                and len(sub.data) > 0
                and isinstance(sub.media_type, str)
                and sub.media_type.strip()
            ):
                attachments.append(
                    Attachment(
                        mime_type=sub.media_type.strip(),
                        data=base64.b64encode(sub.data).decode("ascii"),
                    )
                )
            elif sub is not None:
                chunks.append(stringify_value(sub))
        return "\n".join(chunks) if chunks else None
    if content is not None:
        return stringify_value(content)
    return None


def _part_kind_to_role(part_kind: str) -> MessageRole:
    if "system" in part_kind:
        return "system"
    if "tool" in part_kind:
        return "tool"
    if "text" in part_kind or "response" in part_kind:
        return "assistant"
    return "user"


def _consume_pydantic_ai_part(
    part: Any,
    messages: list[ConversationMessage],
    tool_history: list[ToolCall],
    attachments: list[Attachment],
) -> None:
    part_kind = str(getattr(part, "part_kind", "")).lower()
    if part_kind == "tool-call":
        tool_name = str(getattr(part, "tool_name", None) or "unknown")
        args_fn = getattr(part, "args_as_dict", None)
        if callable(args_fn):
            try:
                raw_args = args_fn()
            except ValueError, AssertionError, TypeError:
                raw_args = getattr(part, "args", None)
        else:
            raw_args = getattr(part, "args", None)
        tool_history.append(ToolCall(name=tool_name, arguments=parse_tool_args(raw_args)))
        return
    if part_kind == "tool-return":
        tool_name = str(getattr(part, "tool_name", None) or "tool")
        out_text = _extract_part_content(getattr(part, "content", None), attachments) or ""
        tool_history.append(ToolCall(name=tool_name, output=out_text))
        if out_text:
            messages.append(ConversationMessage(role="tool", content=out_text))
        return
    text = _extract_part_content(getattr(part, "content", None), attachments)
    if text:
        messages.append(ConversationMessage(role=_part_kind_to_role(part_kind), content=text))


def _extract_pydantic_ai_history(
    raw_messages: Any,
) -> tuple[list[ConversationMessage], list[ToolCall], list[Attachment]]:
    messages: list[ConversationMessage] = []
    tool_history: list[ToolCall] = []
    attachments: list[Attachment] = []
    if not isinstance(raw_messages, Sequence) or isinstance(raw_messages, (str, bytes)):
        return messages, tool_history, attachments
    for item in raw_messages:
        if isinstance(item, dict):
            role = normalize_message_role(item.get("role"))
            text = _extract_part_content(item.get("content"), attachments)
            if text:
                messages.append(ConversationMessage(role=role, content=text))
            continue
        parts = getattr(item, "parts", None)
        if isinstance(parts, Sequence):
            for part in parts:
                _consume_pydantic_ai_part(part, messages, tool_history, attachments)
    return messages, tool_history, attachments


async def guard_pydantic_ai_prompt(
    guardian: GuardianLike,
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
    history, tool_history, attachments = (
        _extract_pydantic_ai_history(message_history) if message_history else ([], [], [])
    )
    if history or tool_history:
        request = GuardRequest(
            agent_trace=AgentTrace(
                messages=[*history, ConversationMessage(role="user", content=prompt)],
                tool_history=tool_history,
            ),
            attachments=attachments,
            profile=profile,
            checks=checks,
            enforcement_mode=enforcement_mode,
        )
    else:
        request = GuardRequest(
            text=prompt,
            attachments=attachments,
            profile=profile,
            checks=checks,
            enforcement_mode=enforcement_mode,
        )
    result = await guardian.evaluate(request)
    if result.verdict == "block" and raise_on_block:
        raise AgiaPydanticAIBlockError(block_message, result=result)
    return result


def make_pydantic_ai_tool_guard(
    guardian: GuardianLike,
    *,
    profile: str | None = None,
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
            trace_tool_history: list[ToolCall] = []
            for param_name, value in bound.arguments.items():
                if _is_run_context(value):
                    msgs, hist, _ = _extract_pydantic_ai_history(getattr(value, "messages", None))
                    trace_messages.extend(msgs)
                    trace_tool_history.extend(hist)
                    continue
                arguments[param_name] = value

            call = ToolCall(name=tool_name, arguments=arguments)
            trace = (
                AgentTrace(
                    messages=trace_messages,
                    tool_history=trace_tool_history,
                    proposed_tool_call=call,
                )
                if (trace_messages or trace_tool_history)
                else None
            )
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
                return build_tool_block_payload(block_message, pre_result, include_blocked_checks=True)

            output = await func(*args, **kwargs)
            if inspect_output:
                output_text = stringify_value(output)
                post_result = await guardian.evaluate(
                    GuardRequest(
                        agent_trace=AgentTrace(
                            messages=trace_messages,
                            tool_history=[
                                *trace_tool_history,
                                ToolCall(name=tool_name, arguments=arguments, output=output_text),
                            ],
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
                    return build_tool_block_payload(
                        block_message,
                        post_result,
                        default_reason="tool_output_policy_violation",
                        include_blocked_checks=True,
                    )
            return output

        return wrapped

    return decorator


def make_pydantic_ai_output_validator(
    guardian: GuardianLike,
    *,
    profile: str = "egress",
    checks: list[str] | None = None,
    enforcement_mode: EnforcementMode | None = None,
    block_message: str = "Model output blocked by AGIA security guardrail.",
) -> Callable[[Any, Any], Awaitable[Any]]:
    """Create an async validator compatible with PydanticAI `@agent.output_validator`."""

    async def validate_output(ctx: Any, output: Any) -> Any:
        text = stringify_value(output)
        messages, tool_history, _ = (
            _extract_pydantic_ai_history(getattr(ctx, "messages", None)) if ctx is not None else ([], [], [])
        )
        request = (
            GuardRequest(
                agent_trace=AgentTrace(
                    messages=[*messages, ConversationMessage(role="assistant", content=text)],
                    tool_history=tool_history,
                ),
                profile=profile,
                checks=checks,
                enforcement_mode=enforcement_mode,
            )
            if (messages or tool_history)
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
