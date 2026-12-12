"""Zero-dependency-import Google ADK callback factories for AGIA."""

from __future__ import annotations

import base64
import importlib
from collections.abc import Awaitable, Callable
from typing import Any

from agia.config import EnforcementMode
from agia.engine import GuardianLike
from agia.integrations._common import build_tool_block_payload, stringify_value
from agia.models import (
    AgentTrace,
    Attachment,
    ConversationMessage,
    GuardRequest,
    GuardResult,
    ToolCall,
    normalize_message_role,
)


def _extract_inline_attachment(part: Any) -> Attachment | None:
    inline = part.get("inline_data") if isinstance(part, dict) else getattr(part, "inline_data", None)
    if inline is None:
        return None
    mime = inline.get("mime_type") if isinstance(inline, dict) else getattr(inline, "mime_type", None)
    data = inline.get("data") if isinstance(inline, dict) else getattr(inline, "data", None)
    if not isinstance(mime, str) or not mime.strip() or data is None:
        return None
    if isinstance(data, bytes):
        if not data:
            return None
        b64 = base64.b64encode(data).decode("ascii")
    elif isinstance(data, str) and data.strip():
        b64 = data
    else:
        return None
    return Attachment(mime_type=mime.strip(), data=b64)


def _field(obj: Any, key: str) -> Any:
    return obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)


def _extract_tool_part(part: Any, tool_history: list[ToolCall]) -> bool:
    matched = False
    fn_call = _field(part, "function_call")
    if fn_call is not None:
        name = _field(fn_call, "name")
        args = _field(fn_call, "args")
        if name:
            tool_history.append(ToolCall(name=str(name), arguments=dict(args) if isinstance(args, dict) else {}))
            matched = True
    fn_resp = _field(part, "function_response")
    if fn_resp is not None:
        name = _field(fn_resp, "name")
        resp = _field(fn_resp, "response")
        if name or resp is not None:
            tool_history.append(ToolCall(name=str(name or "tool"), output=stringify_value(resp)))
            matched = True
    return matched


def _extract_part(part: Any, texts: list[str], tool_history: list[ToolCall], attachments: list[Attachment]) -> None:
    if isinstance(part, str):
        if part:
            texts.append(part)
        return
    matched = _extract_tool_part(part, tool_history)
    text = _field(part, "text")
    if text is not None and str(text):
        texts.append(str(text))
        matched = True
    att = _extract_inline_attachment(part)
    if att is not None:
        attachments.append(att)
        matched = True
    for extra_field in ("file_data", "executable_code", "code_execution_result"):
        extra = _field(part, extra_field)
        if extra is not None:
            texts.append(stringify_value(extra))
            matched = True
    if not matched and part is not None:
        raw = stringify_value(part)
        if raw and raw not in {"{}", "[]", "null", '""'}:
            texts.append(raw)


def _extract_contents(
    contents: Any,
) -> tuple[list[ConversationMessage], list[ToolCall], list[Attachment]]:
    messages: list[ConversationMessage] = []
    tool_history: list[ToolCall] = []
    attachments: list[Attachment] = []
    if not isinstance(contents, list):
        return messages, tool_history, attachments
    for content in contents:
        role_raw = content.get("role") if isinstance(content, dict) else getattr(content, "role", "user")
        parts = content.get("parts") if isinstance(content, dict) else getattr(content, "parts", None)
        texts: list[str] = []
        if isinstance(parts, list):
            for part in parts:
                _extract_part(part, texts, tool_history, attachments)
        elif isinstance(content, str) and content:
            texts.append(content)
        if texts:
            messages.append(ConversationMessage(role=normalize_message_role(role_raw), content="\n".join(texts)))
    return messages, tool_history, attachments


def _extract_llm_request(
    llm_request: Any,
) -> tuple[str | None, list[ConversationMessage], list[ToolCall], list[Attachment], bool]:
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

    has_raw_contents = isinstance(contents, list) and len(contents) > 0
    messages, tool_history, attachments = _extract_contents(contents)
    return system_context, messages, tool_history, attachments, has_raw_contents


def _extract_tool_context_trace(tool_context: Any) -> AgentTrace | None:
    inv_ctx = getattr(tool_context, "_invocation_context", None)
    session = getattr(inv_ctx, "session", None)
    events = getattr(session, "events", None)
    if not isinstance(events, list) or not events:
        return None
    raw_contents = [getattr(ev, "content", None) for ev in events if getattr(ev, "content", None) is not None]
    messages, tool_history, _ = _extract_contents(raw_contents)
    if not messages and not tool_history:
        return None
    return AgentTrace(messages=messages, tool_history=tool_history)


def _build_adk_block_response(block_message: str, result: GuardResult) -> Any:
    try:
        adk_models = importlib.import_module("google.adk.models")
        genai_types = importlib.import_module("google.genai.types")
        llm_resp_cls = getattr(adk_models, "LlmResponse", None)
        content_cls = getattr(genai_types, "Content", None)
        part_cls = getattr(genai_types, "Part", None)
        if llm_resp_cls is not None and content_cls is not None and part_cls is not None:
            return llm_resp_cls(content=content_cls(role="model", parts=[part_cls(text=block_message)]))
    except ImportError:
        pass
    return {
        "content": {"role": "model", "parts": [{"text": block_message}]},
        "blocked_by": "agia",
        "request_id": result.request_id,
        "reason": result.reason or "policy_violation",
    }


def make_before_model_callback(
    guardian: GuardianLike,
    *,
    profile: str | None = None,
    checks: list[str] | None = None,
    enforcement_mode: EnforcementMode | None = None,
    block_message: str = "Request blocked by AGIA security guardrail.",
    block_response_factory: Callable[[GuardResult], Any] | None = None,
) -> Callable[[Any, Any], Awaitable[Any | None]]:
    """Create an async ADK `before_model_callback` that blocks unsafe prompts and attachments."""

    async def before_model_callback(callback_context: Any, llm_request: Any) -> Any | None:
        _ = callback_context
        system_context, messages, tool_history, attachments, has_raw_contents = _extract_llm_request(llm_request)
        if messages or tool_history or attachments:
            trace = (
                AgentTrace(system_context=system_context, messages=messages, tool_history=tool_history)
                if (messages or tool_history)
                else None
            )
            request = GuardRequest(
                agent_trace=trace,
                attachments=attachments,
                profile=profile,
                checks=checks,
                enforcement_mode=enforcement_mode,
            )
        else:
            raw_text = llm_request.get("text") if isinstance(llm_request, dict) else getattr(llm_request, "text", None)
            if isinstance(raw_text, str) and raw_text:
                request = GuardRequest(
                    text=raw_text,
                    profile=profile,
                    checks=checks,
                    enforcement_mode=enforcement_mode,
                )
            elif has_raw_contents:
                request = GuardRequest(
                    text=stringify_value(getattr(llm_request, "contents", llm_request)),
                    profile=profile,
                    checks=checks,
                    enforcement_mode=enforcement_mode,
                )
            else:
                return None

        result = await guardian.evaluate(request)
        if result.verdict != "block":
            return None
        if block_response_factory is not None:
            return block_response_factory(result)
        return _build_adk_block_response(block_message, result)

    return before_model_callback


def make_before_tool_callback(
    guardian: GuardianLike,
    *,
    profile: str | None = None,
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
        tool_name = str(getattr(tool, "name", tool))
        call = ToolCall(name=tool_name, arguments=dict(args))
        trace = _extract_tool_context_trace(tool_context)
        result = await guardian.evaluate_tool_call(
            call,
            trace=trace,
            profile=profile,
            checks=checks,
            enforcement_mode=enforcement_mode,
        )
        if result.verdict != "block":
            return None
        return build_tool_block_payload(block_message, result, default_reason="tool_policy_violation")

    return before_tool_callback


def make_after_tool_callback(
    guardian: GuardianLike,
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
        output_text = stringify_value(tool_response)
        trace = AgentTrace(
            tool_history=[ToolCall(name=tool_name, arguments=dict(args), output=output_text)],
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
        return build_tool_block_payload(block_message, result, default_reason="tool_output_policy_violation")

    return after_tool_callback
