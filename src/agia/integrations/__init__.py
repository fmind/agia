"""Agent framework and coding-harness integrations for AGIA."""

from __future__ import annotations

from agia.integrations.adk import (
    make_after_tool_callback,
    make_before_model_callback,
    make_before_tool_callback,
)
from agia.integrations.harnesses import (
    HARNESS_NAMES,
    HarnessName,
    format_hook_response,
    parse_hook_payload,
    run_hook_stdin,
)
from agia.integrations.langgraph import (
    make_guard_node,
    make_tool_guard,
    route_on_verdict,
)
from agia.integrations.openai_agents import (
    AgiaGuardrailOutput,
    make_openai_input_guardrail,
    make_openai_output_guardrail,
    make_openai_tool_guard,
)
from agia.integrations.pydantic_ai import (
    AgiaPydanticAIBlockError,
    guard_pydantic_ai_prompt,
    make_pydantic_ai_output_validator,
    make_pydantic_ai_tool_guard,
)

__all__ = [
    "HARNESS_NAMES",
    "AgiaGuardrailOutput",
    "AgiaPydanticAIBlockError",
    "HarnessName",
    "format_hook_response",
    "guard_pydantic_ai_prompt",
    "make_after_tool_callback",
    "make_before_model_callback",
    "make_before_tool_callback",
    "make_guard_node",
    "make_openai_input_guardrail",
    "make_openai_output_guardrail",
    "make_openai_tool_guard",
    "make_pydantic_ai_output_validator",
    "make_pydantic_ai_tool_guard",
    "make_tool_guard",
    "parse_hook_payload",
    "route_on_verdict",
    "run_hook_stdin",
]
