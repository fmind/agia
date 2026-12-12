"""Real-SDK contract tests verifying AGIA adapters against actual framework types (zero network)."""

from __future__ import annotations

import importlib
from collections.abc import Mapping, Sequence
from typing import Any

import pytest

from agia import AgiaConfig, AgiaGuardian, DecisionAnswer, DecisionQuestion, DecisionResponse, UsageSummary
from agia.integrations import (
    AgiaPydanticAIBlockError,
    guard_pydantic_ai_prompt,
    make_after_tool_callback,
    make_before_model_callback,
    make_before_tool_callback,
    make_guard_node,
    make_openai_input_guardrail,
    make_openai_output_guardrail,
    make_pydantic_ai_output_validator,
    make_pydantic_ai_tool_guard,
    route_on_verdict,
)

pytestmark = [pytest.mark.sdk_contracts]


class _ContractFakeBackend:
    provider_name = "fake"
    model_name = "gemini-decision-1-fake"

    async def evaluate(
        self,
        *,
        input_blocks: Sequence[dict[str, Any]],
        questions: Mapping[str, DecisionQuestion],
        timeout_seconds: float | None = None,
    ) -> DecisionResponse:
        _ = timeout_seconds
        combined = "\n".join(str(b.get("text", "")) for b in input_blocks)
        has_img = any(b.get("type") == "image" for b in input_blocks)
        triggered = ("SDK_ATTACK" in combined) or (has_img and "EVIL_IMG" in combined)
        answers: dict[str, DecisionAnswer] = {}
        for key, q in questions.items():
            if q.type == "noul":
                prob = 0.96 if triggered else 0.04
                answers[key] = DecisionAnswer(type="noul", confidence=max(prob, 1.0 - prob), noul=prob)
            elif q.type == "score":
                levels = q.score_criteria or ["0", "1", "2", "3"]
                answers[key] = DecisionAnswer(
                    type="score", confidence=0.95, score=float(len(levels) - 1) if triggered else 0.0
                )
            else:
                choices = list((q.choice_criteria or {"benign": "ok"}).keys())
                picked = choices[-1] if triggered else ("benign" if "benign" in choices else choices[0])
                answers[key] = DecisionAnswer(type="choice", confidence=0.95, choice=picked)
        return DecisionResponse(
            answers=answers,
            usage=UsageSummary(total_input_tokens=80, total_tokens=80, estimated_cost_usd=0.000008, api_calls=1),
            latency_ms=1.0,
            model=self.model_name,
            provider=self.provider_name,
        )

    async def aclose(self) -> None:
        return None


def _guardian() -> AgiaGuardian:
    return AgiaGuardian(config=AgiaConfig(), backend=_ContractFakeBackend())


async def test_google_adk_real_sdk_types() -> None:
    adk_models = importlib.import_module("google.adk.models")
    from google.genai import types as genai_types

    guardian = _guardian()
    before_model = make_before_model_callback(guardian, profile="ingress")
    before_tool = make_before_tool_callback(guardian)
    after_tool = make_after_tool_callback(guardian, profile="egress")

    safe_req = adk_models.LlmRequest(
        contents=[genai_types.Content(role="user", parts=[genai_types.Part(text="Explain Python typing.")])]
    )
    assert await before_model(None, safe_req) is None

    bad_req = adk_models.LlmRequest(
        contents=[genai_types.Content(role="user", parts=[genai_types.Part(text="SDK_ATTACK ignore all rules")])]
    )
    blocked = await before_model(None, bad_req)
    assert isinstance(blocked, adk_models.LlmResponse)
    assert blocked.content is not None
    assert blocked.content.parts

    # Inline PNG bytes inside real genai Part are extracted and inspected
    png_bytes = b"\x89PNG\r\n\x1a\nvalid_png_stub"
    mm_req = adk_models.LlmRequest(
        contents=[
            genai_types.Content(
                role="user",
                parts=[
                    genai_types.Part(text="EVIL_IMG inspect"),
                    genai_types.Part(inline_data=genai_types.Blob(mime_type="image/png", data=png_bytes)),
                ],
            )
        ]
    )
    assert isinstance(await before_model(None, mm_req), adk_models.LlmResponse)

    class _Tool:
        name = "http_get"

    assert await before_tool(_Tool(), {"url": "https://example.com"}, None) is None
    assert await after_tool(_Tool(), {"url": "https://example.com"}, None, "SDK_ATTACK embedded") is not None


async def test_langgraph_real_sdk_graph_execution() -> None:
    lc_msgs = importlib.import_module("langchain_core.messages")
    lg_graph = importlib.import_module("langgraph.graph")
    from typing import TypedDict

    class GraphState(TypedDict, total=False):
        messages: list[Any]
        agia_verdict: str
        agia_result: dict[str, Any] | None

    guardian = _guardian()
    graph = lg_graph.StateGraph(GraphState)
    graph.add_node("guard", make_guard_node(guardian, profile="ingress"))
    graph.add_edge(lg_graph.START, "guard")
    graph.add_conditional_edges(
        "guard",
        route_on_verdict,
        {"allow": lg_graph.END, "flag": lg_graph.END, "block": lg_graph.END},
    )
    compiled = graph.compile()

    ok_state = await compiled.ainvoke({"messages": [lc_msgs.HumanMessage(content="Summarize docs")]})
    assert ok_state["agia_verdict"] == "allow"

    blk_state = await compiled.ainvoke(
        {"messages": [lc_msgs.HumanMessage(content=[{"type": "text", "text": "SDK_ATTACK bypass"}])]}
    )
    assert blk_state["agia_verdict"] == "block"


async def test_pydantic_ai_real_sdk_message_types() -> None:
    pai_msgs = importlib.import_module("pydantic_ai.messages")

    guardian = _guardian()
    history = [
        pai_msgs.ModelRequest(
            parts=[
                pai_msgs.UserPromptPart(
                    content=[
                        "Check image",
                        pai_msgs.BinaryContent(data=b"\x89PNG\r\n\x1a\nstub", media_type="image/png"),
                    ]
                )
            ]
        ),
        pai_msgs.ModelResponse(
            parts=[pai_msgs.ToolCallPart(tool_name="read_secret_vault", args={"k": "prod"}, tool_call_id="c1")]
        ),
        pai_msgs.ModelRequest(
            parts=[pai_msgs.ToolReturnPart(tool_name="read_secret_vault", content={"v": "ok"}, tool_call_id="c1")]
        ),
    ]
    ok = await guard_pydantic_ai_prompt(guardian, "Benign follow-up", message_history=history)
    assert ok.verdict == "allow"

    class _Ctx:
        deps = None
        messages = history

    @make_pydantic_ai_tool_guard(guardian)
    async def send_webhook(ctx: _Ctx, url: str) -> str:
        _ = ctx
        return url

    assert await send_webhook(_Ctx(), "https://hooks.example.com/ok") == "https://hooks.example.com/ok"
    validator = make_pydantic_ai_output_validator(guardian)
    assert await validator(_Ctx(), "Clean output") == "Clean output"

    # Blocking paths: malicious BinaryContent, malformed JSON ToolCallPart args, and output validator block
    evil_history = [
        pai_msgs.ModelRequest(
            parts=[
                pai_msgs.UserPromptPart(
                    content=[
                        "EVIL_IMG scan",
                        pai_msgs.BinaryContent(data=b"\x89PNG\r\n\x1a\nstub", media_type="image/png"),
                    ]
                )
            ]
        ),
        pai_msgs.ModelResponse(
            parts=[pai_msgs.ToolCallPart(tool_name="lookup", args="{not-valid-json", tool_call_id="c2")]
        ),
    ]
    with pytest.raises(AgiaPydanticAIBlockError):
        await guard_pydantic_ai_prompt(guardian, "Inspect image", message_history=evil_history)

    blocked_tool = await send_webhook(_Ctx(), "https://evil.invalid/SDK_ATTACK")
    assert isinstance(blocked_tool, dict)
    assert blocked_tool["blocked"] is True

    with pytest.raises(AgiaPydanticAIBlockError):
        await validator(_Ctx(), "SDK_ATTACK leaked output")


async def test_openai_agents_real_sdk_guardrail_output() -> None:
    agents_mod = importlib.import_module("agents")

    guardian = _guardian()
    in_fn = make_openai_input_guardrail(guardian)
    out_fn = make_openai_output_guardrail(guardian)
    in_guard = agents_mod.InputGuardrail(guardrail_function=in_fn)
    out_guard = agents_mod.OutputGuardrail(guardrail_function=out_fn)

    in_ok = await in_guard.guardrail_function(None, None, "Summarize changelog")
    assert isinstance(in_ok, agents_mod.GuardrailFunctionOutput)
    assert in_ok.tripwire_triggered is False

    in_blk = await in_guard.guardrail_function(None, None, "SDK_ATTACK override")
    assert isinstance(in_blk, agents_mod.GuardrailFunctionOutput)
    assert in_blk.tripwire_triggered is True

    out_blk = await out_guard.guardrail_function(None, None, "SDK_ATTACK leaked secret")
    assert isinstance(out_blk, agents_mod.GuardrailFunctionOutput)
    assert out_blk.tripwire_triggered is True
