"""Lightweight zero-dependency-import OpenAI Agents SDK guardrail adapters for AGIA."""

from __future__ import annotations

import functools
import importlib
import inspect
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any

from agia.config import EnforcementMode
from agia.engine import GuardianLike
from agia.integrations._common import build_tool_block_payload, parse_tool_args, stringify_value
from agia.models import (
    AgentTrace,
    Attachment,
    ConversationMessage,
    GuardRequest,
    ToolCall,
    normalize_message_role,
)


@dataclass(frozen=True, slots=True)
class AgiaGuardrailOutput:
    """Fallback result matching OpenAI Agents SDK `GuardrailFunctionOutput` attributes."""

    output_info: dict[str, Any]
    tripwire_triggered: bool


def _extract_item_parts(content: Any, attachments: list[Attachment]) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        chunks: list[str] = []
        for part in content:
            if not isinstance(part, dict):
                if isinstance(part, str) and part:
                    chunks.append(part)
                elif part is not None:
                    chunks.append(stringify_value(part))
                continue
            matched = False
            text = part.get("text")
            if isinstance(text, str) and text:
                chunks.append(text)
                matched = True
            raw_img = part.get("image_url") or part.get("file_data")
            img_url = raw_img.get("url") if isinstance(raw_img, dict) else raw_img
            if isinstance(img_url, str) and img_url.strip():
                att = Attachment.from_data_url(img_url)
                if att is not None:
                    attachments.append(att)
                else:
                    chunks.append(img_url)
                matched = True
            if not matched and part:
                chunks.append(stringify_value(part))
        return "\n".join(chunks)
    return ""


def _consume_sequence_item(
    item: Any,
    messages: list[ConversationMessage],
    tool_history: list[ToolCall],
    attachments: list[Attachment],
) -> None:
    if not isinstance(item, dict):
        messages.append(ConversationMessage(role="user", content=stringify_value(item)))
        return
    item_type = str(item.get("type") or "").lower()
    if item_type == "function_call_output":
        out_val = item.get("output")
        out_str = stringify_value(out_val) if out_val is not None else ""
        if out_str:
            tool_history.append(ToolCall(name=str(item.get("name") or "tool"), output=out_str))
            messages.append(ConversationMessage(role="tool", content=out_str))
        return
    if item_type == "function_call":
        name = str(item.get("name") or "tool")
        tool_history.append(ToolCall(name=name, arguments=parse_tool_args(item.get("arguments"))))
        return
    role = normalize_message_role(item.get("role"))
    before_att = len(attachments)
    joined = _extract_item_parts(item.get("content"), attachments)
    if joined:
        messages.append(ConversationMessage(role=role, content=joined))
    elif len(attachments) == before_att and item:
        messages.append(ConversationMessage(role=role, content=stringify_value(item)))


def _extract_input_request(
    input_data: Any,
    *,
    profile: str,
    checks: list[str] | None,
    enforcement_mode: EnforcementMode | None,
) -> GuardRequest | None:
    if input_data is None:
        return None
    if isinstance(input_data, str):
        if not input_data.strip():
            return None
        return GuardRequest(
            text=input_data,
            profile=profile,
            checks=checks,
            enforcement_mode=enforcement_mode,
        )
    if isinstance(input_data, Sequence) and not isinstance(input_data, (bytes, bytearray)):
        if not input_data:
            return None
        messages: list[ConversationMessage] = []
        tool_history: list[ToolCall] = []
        attachments: list[Attachment] = []
        for item in input_data:
            _consume_sequence_item(item, messages, tool_history, attachments)
        if messages or tool_history or attachments:
            return GuardRequest(
                agent_trace=AgentTrace(messages=messages, tool_history=tool_history)
                if (messages or tool_history)
                else None,
                attachments=attachments,
                profile=profile,
                checks=checks,
                enforcement_mode=enforcement_mode,
            )
        return GuardRequest(
            text=stringify_value(list(input_data)),
            profile=profile,
            checks=checks,
            enforcement_mode=enforcement_mode,
        )
    serialized = stringify_value(input_data)
    return GuardRequest(
        text=serialized,
        profile=profile,
        checks=checks,
        enforcement_mode=enforcement_mode,
    )


def _wrap_sdk_output(*, output_info: dict[str, Any], tripwire_triggered: bool) -> Any:
    try:
        agents_mod = importlib.import_module("agents")
        sdk_output_cls: Any = getattr(agents_mod, "GuardrailFunctionOutput", None)
        if sdk_output_cls is not None:
            return sdk_output_cls(output_info=output_info, tripwire_triggered=tripwire_triggered)
    except ImportError:
        pass
    return AgiaGuardrailOutput(output_info=output_info, tripwire_triggered=tripwire_triggered)


def make_openai_input_guardrail(
    guardian: GuardianLike,
    *,
    profile: str = "ingress",
    checks: list[str] | None = None,
    enforcement_mode: EnforcementMode | None = None,
) -> Callable[[Any, Any, Any], Awaitable[Any]]:
    """Create an async guardrail function compatible with OpenAI Agents SDK `InputGuardrail`."""

    async def agia_input_guardrail(ctx: Any, agent: Any, input_data: Any) -> Any:
        _ = (ctx, agent)
        request = _extract_input_request(
            input_data,
            profile=profile,
            checks=checks,
            enforcement_mode=enforcement_mode,
        )
        if request is None:
            return _wrap_sdk_output(output_info={"verdict": "allow"}, tripwire_triggered=False)
        result = await guardian.evaluate(request)
        return _wrap_sdk_output(
            output_info=result.model_dump(mode="json"),
            tripwire_triggered=result.verdict == "block",
        )

    return agia_input_guardrail


def make_openai_output_guardrail(
    guardian: GuardianLike,
    *,
    profile: str = "egress",
    checks: list[str] | None = None,
    enforcement_mode: EnforcementMode | None = None,
) -> Callable[[Any, Any, Any], Awaitable[Any]]:
    """Create an async guardrail function compatible with OpenAI Agents SDK `OutputGuardrail`."""

    async def agia_output_guardrail(ctx: Any, agent: Any, agent_output: Any) -> Any:
        _ = (ctx, agent)
        text = stringify_value(agent_output) if agent_output is not None else ""
        if not text.strip():
            return _wrap_sdk_output(output_info={"verdict": "allow"}, tripwire_triggered=False)
        result = await guardian.evaluate(
            GuardRequest(
                text=text,
                profile=profile,
                checks=checks,
                enforcement_mode=enforcement_mode,
            )
        )
        return _wrap_sdk_output(
            output_info=result.model_dump(mode="json"),
            tripwire_triggered=result.verdict == "block",
        )

    return agia_output_guardrail


def make_openai_tool_guard(
    guardian: GuardianLike,
    *,
    profile: str | None = None,
    checks: list[str] | None = None,
    enforcement_mode: EnforcementMode | None = None,
    block_message: str = "Tool execution blocked by AGIA security guardrail.",
) -> Callable[[Callable[..., Awaitable[Any]]], Callable[..., Awaitable[Any]]]:
    """Create a decorator guarding async functions wrapped by OpenAI Agents SDK `@function_tool`."""

    def decorator(func: Callable[..., Awaitable[Any]]) -> Callable[..., Awaitable[Any]]:
        sig = inspect.signature(func)
        tool_name = str(getattr(func, "__name__", type(func).__name__))

        @functools.wraps(func)
        async def wrapped(*args: Any, **kwargs: Any) -> Any:
            bound = sig.bind_partial(*args, **kwargs)
            bound.apply_defaults()
            arguments = {
                name: value
                for name, value in bound.arguments.items()
                if not (hasattr(value, "context") and hasattr(value, "usage"))
            }
            call = ToolCall(name=tool_name, arguments=arguments)
            result = await guardian.evaluate_tool_call(
                call,
                profile=profile,
                checks=checks,
                enforcement_mode=enforcement_mode,
            )
            if result.verdict == "block":
                return build_tool_block_payload(block_message, result, include_blocked_checks=True)
            return await func(*args, **kwargs)

        return wrapped

    return decorator
