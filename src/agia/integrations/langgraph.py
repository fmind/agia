"""Lightweight zero-dependency-import LangGraph guard helpers for AGIA."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from typing import Any, Literal

from agia.config import EnforcementMode
from agia.engine import GuardianLike
from agia.integrations._common import build_tool_block_payload, parse_tool_args, stringify_value
from agia.models import (
    AgentTrace,
    Attachment,
    ConversationMessage,
    GuardRequest,
    ToolCall,
    Verdict,
    normalize_message_role,
)


def _extract_dict_block(block: dict[str, Any], chunks: list[str], attachments: list[Attachment]) -> None:
    matched = False
    text = block.get("text")
    if isinstance(text, str) and text:
        chunks.append(text)
        matched = True
    img_url = block.get("image_url") or block.get("url")
    raw_url = img_url.get("url") if isinstance(img_url, dict) else img_url
    if isinstance(raw_url, str) and raw_url.strip():
        att = Attachment.from_data_url(raw_url)
        if att is not None:
            attachments.append(att)
        else:
            chunks.append(raw_url)
        matched = True
    b64_val = block.get("base64") or block.get("data")
    mime_val = block.get("mime_type") or block.get("media_type")
    if isinstance(b64_val, str) and b64_val.strip() and isinstance(mime_val, str) and mime_val.strip():
        attachments.append(Attachment(mime_type=mime_val.strip(), data=b64_val))
        matched = True
    source = block.get("source")
    if isinstance(source, dict):
        s_data = source.get("data")
        s_mime = source.get("media_type") or source.get("mime_type")
        if isinstance(s_data, str) and s_data.strip() and isinstance(s_mime, str) and s_mime.strip():
            attachments.append(Attachment(mime_type=s_mime.strip(), data=s_data))
            matched = True
    if not matched and block:
        chunks.append(stringify_value(block))


def _extract_content_parts(content: Any, attachments: list[Attachment]) -> str | None:
    if isinstance(content, str):
        return content or None
    if isinstance(content, list):
        chunks: list[str] = []
        for block in content:
            if isinstance(block, str) and block:
                chunks.append(block)
            elif isinstance(block, dict):
                _extract_dict_block(block, chunks, attachments)
            elif block is not None:
                chunks.append(stringify_value(block))
        return "\n".join(chunks) if chunks else None
    if content is not None:
        return stringify_value(content)
    return None


def _extract_tool_calls(item: Any) -> list[ToolCall]:
    raw_calls = item.get("tool_calls") if isinstance(item, dict) else getattr(item, "tool_calls", None)
    if not isinstance(raw_calls, list):
        return []
    extracted: list[ToolCall] = []
    for call in raw_calls:
        if isinstance(call, dict):
            fn = call.get("function") if isinstance(call.get("function"), dict) else None
            name = str(call.get("name") or (fn.get("name") if fn else None) or "unknown")
            raw_args = (
                call["args"]
                if "args" in call and call["args"] is not None
                else (
                    call["arguments"]
                    if "arguments" in call and call["arguments"] is not None
                    else (fn.get("arguments") if fn else None)
                )
            )
            extracted.append(ToolCall(name=name, arguments=parse_tool_args(raw_args)))
        elif call is not None:
            fn = getattr(call, "function", None)
            name = str(getattr(call, "name", None) or getattr(fn, "name", None) or "unknown")
            raw_args = getattr(call, "args", None)
            if raw_args is None:
                raw_args = getattr(call, "arguments", None)
            if raw_args is None and fn is not None:
                raw_args = getattr(fn, "arguments", None)
            extracted.append(ToolCall(name=name, arguments=parse_tool_args(raw_args)))
    return extracted


def _extract_messages(raw_value: Any) -> tuple[list[ConversationMessage], list[ToolCall], list[Attachment]]:
    messages: list[ConversationMessage] = []
    tool_history: list[ToolCall] = []
    attachments: list[Attachment] = []
    if not isinstance(raw_value, list):
        return messages, tool_history, attachments
    for item in raw_value:
        if isinstance(item, tuple) and len(item) == 2:
            role = normalize_message_role(item[0])
            text = _extract_content_parts(item[1], attachments)
        elif isinstance(item, dict):
            role = normalize_message_role(item.get("role") or item.get("type"))
            text = _extract_content_parts(item.get("content"), attachments)
            tool_history.extend(_extract_tool_calls(item))
        else:
            role = normalize_message_role(getattr(item, "role", None) or getattr(item, "type", None))
            text = _extract_content_parts(getattr(item, "content", None), attachments)
            tool_history.extend(_extract_tool_calls(item))
        if text:
            messages.append(ConversationMessage(role=role, content=text))
    return messages, tool_history, attachments


def make_guard_node(
    guardian: GuardianLike,
    *,
    profile: str | None = None,
    checks: list[str] | None = None,
    enforcement_mode: EnforcementMode | None = None,
    input_key: str = "messages",
    state_verdict_key: str = "agia_verdict",
    state_result_key: str = "agia_result",
) -> Callable[[Mapping[str, Any]], Awaitable[dict[str, Any]]]:
    """Create an async LangGraph node that evaluates state messages, content blocks, or text."""

    async def guard_node(state: Mapping[str, Any]) -> dict[str, Any]:
        raw_input = state.get(input_key)
        if raw_input is None or raw_input in ("", []):
            return {state_verdict_key: "allow", state_result_key: None}
        if isinstance(raw_input, str):
            request = GuardRequest(
                text=raw_input,
                profile=profile,
                checks=checks,
                enforcement_mode=enforcement_mode,
            )
        else:
            messages, tool_history, attachments = _extract_messages(raw_input)
            if messages or tool_history or attachments:
                request = GuardRequest(
                    agent_trace=AgentTrace(messages=messages, tool_history=tool_history)
                    if (messages or tool_history)
                    else None,
                    attachments=attachments,
                    profile=profile,
                    checks=checks,
                    enforcement_mode=enforcement_mode,
                )
            else:
                request = GuardRequest(
                    text=stringify_value(raw_input),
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
    guardian: GuardianLike,
    *,
    profile: str | None = None,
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
            return build_tool_block_payload(block_message, result, default_reason="tool_policy_violation")
        return await executor(arguments)

    return guarded_call


def route_on_verdict(
    state: Mapping[str, Any],
    *,
    verdict_key: str = "agia_verdict",
) -> Literal["allow", "flag", "block"]:
    """Conditional edge router for LangGraph based on AGIA's stored verdict (fails closed if missing)."""
    verdict: Any = state.get(verdict_key)
    valid: tuple[Verdict, ...] = ("allow", "flag", "block")
    if verdict in valid:
        return verdict
    return "block"
