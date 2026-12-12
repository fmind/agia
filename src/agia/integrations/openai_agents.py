"""Lightweight zero-dependency-import OpenAI Agents SDK guardrail adapters for AGIA."""

from __future__ import annotations

import functools
import importlib
import inspect
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from agia.config import EnforcementMode
from agia.models import AgentTrace, ConversationMessage, GuardRequest, GuardResult, MessageRole, ToolCall


@dataclass(frozen=True, slots=True)
class AgiaGuardrailOutput:
    """Fallback result matching OpenAI Agents SDK `GuardrailFunctionOutput` attributes."""

    output_info: dict[str, Any]
    tripwire_triggered: bool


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


def _to_role(raw_role: Any) -> MessageRole:
    role = str(raw_role or "user").lower()
    if role == "system":
        return "system"
    if role == "assistant":
        return "assistant"
    if role == "tool":
        return "tool"
    return "user"


def _extract_input_request(
    input_data: Any,
    *,
    profile: str,
    checks: list[str] | None,
    enforcement_mode: EnforcementMode | None,
) -> GuardRequest | None:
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
        messages: list[ConversationMessage] = []
        for item in input_data:
            if not isinstance(item, dict):
                continue
            role = _to_role(item.get("role"))
            content = item.get("content")
            if isinstance(content, str) and content:
                messages.append(ConversationMessage(role=role, content=content))
            elif isinstance(content, list):
                joined = "\n".join(
                    str(part.get("text", ""))
                    for part in content
                    if isinstance(part, dict) and isinstance(part.get("text"), str) and part.get("text")
                )
                if joined:
                    messages.append(ConversationMessage(role=role, content=joined))
        if messages:
            return GuardRequest(
                agent_trace=AgentTrace(messages=messages),
                profile=profile,
                checks=checks,
                enforcement_mode=enforcement_mode,
            )
    return None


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
    guardian: _GuardianLike,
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
    guardian: _GuardianLike,
    *,
    profile: str = "egress",
    checks: list[str] | None = None,
    enforcement_mode: EnforcementMode | None = None,
) -> Callable[[Any, Any, Any], Awaitable[Any]]:
    """Create an async guardrail function compatible with OpenAI Agents SDK `OutputGuardrail`."""

    async def agia_output_guardrail(ctx: Any, agent: Any, agent_output: Any) -> Any:
        _ = (ctx, agent)
        text = agent_output if isinstance(agent_output, str) else str(agent_output)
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
    guardian: _GuardianLike,
    *,
    profile: str = "agent_tool_guard",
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
                return {
                    "blocked": True,
                    "error": block_message,
                    "verdict": result.verdict,
                    "blocked_checks": [c.check_id for c in result.checks if c.verdict == "block"],
                }
            return await func(*args, **kwargs)

        return wrapped

    return decorator
