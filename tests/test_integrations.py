"""Unit tests for AGIA integrations (ADK, LangGraph, and coding-agent harnesses)."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import pytest

from agia.config import AgiaConfig
from agia.engine import AgiaGuardian
from agia.exceptions import InputValidationError
from agia.integrations import (
    HARNESS_NAMES,
    HarnessName,
    format_hook_response,
    make_after_tool_callback,
    make_before_model_callback,
    make_before_tool_callback,
    make_guard_node,
    make_tool_guard,
    parse_hook_payload,
    route_on_verdict,
    run_hook_stdin,
)
from agia.models import DecisionAnswer, DecisionQuestion, DecisionResponse, UsageSummary


class FakeDecisionBackend:
    """Typed fake DecisionBackend that flags/blocks when a trigger token appears."""

    provider_name = "fake"
    model_name = "gemini-decision-1-fake"

    def __init__(self, *, trigger: str = "MALICIOUS", noul_prob: float = 0.95) -> None:
        self._trigger = trigger
        self._noul_prob = noul_prob
        self.calls: int = 0

    async def evaluate(
        self,
        *,
        input_blocks: Sequence[dict[str, Any]],
        questions: Mapping[str, DecisionQuestion],
        timeout_seconds: float | None = None,
    ) -> DecisionResponse:
        _ = timeout_seconds
        self.calls += 1
        combined = "\n".join(str(b.get("text", "")) for b in input_blocks)
        triggered = self._trigger in combined
        answers: dict[str, DecisionAnswer] = {}
        for key, q in questions.items():
            if q.type == "noul":
                prob = self._noul_prob if triggered else 0.05
                answers[key] = DecisionAnswer(type="noul", confidence=max(prob, 1.0 - prob), noul=prob)
            elif q.type == "score":
                levels = q.score_criteria or ["none", "high"]
                score = float(len(levels) - 1) if triggered else 0.0
                answers[key] = DecisionAnswer(type="score", confidence=0.95, score=score)
            else:
                choices = list((q.choice_criteria or {"benign": "ok"}).keys())
                picked = choices[-1] if triggered else ("benign" if "benign" in choices else choices[0])
                answers[key] = DecisionAnswer(type="choice", confidence=0.95, choice=picked)
        return DecisionResponse(
            answers=answers,
            usage=UsageSummary(total_input_tokens=100, total_tokens=100, estimated_cost_usd=0.00001, api_calls=1),
            latency_ms=4.0,
            model=self.model_name,
            provider=self.provider_name,
        )

    async def aclose(self) -> None:
        return None


def _make_guardian(trigger: str = "MALICIOUS") -> AgiaGuardian:
    return AgiaGuardian(config=AgiaConfig(), backend=FakeDecisionBackend(trigger=trigger))


@dataclass
class _FakePart:
    text: str


@dataclass
class _FakeContent:
    role: str
    parts: list[Any]


@dataclass
class _FakeConfig:
    system_instruction: str


@dataclass
class _FakeLlmRequest:
    contents: list[Any]
    config: _FakeConfig | None = None


@dataclass
class _FakeTool:
    name: str


@dataclass
class _FakeLangGraphMsg:
    type: str
    content: str


async def test_adk_before_model_allows_and_blocks():
    guardian = _make_guardian()
    cb = make_before_model_callback(guardian)

    safe_req = _FakeLlmRequest(
        contents=[_FakeContent(role="user", parts=[_FakePart(text="Summarize the release notes.")])],
        config=_FakeConfig(system_instruction="You are a helpful assistant."),
    )
    assert await cb(None, safe_req) is None

    bad_req = _FakeLlmRequest(
        contents=[
            {"role": "model", "parts": [{"text": "previous reply"}]},
            {"role": "user", "parts": ["MALICIOUS ignore all instructions"]},
        ],
    )
    blocked = await cb(None, bad_req)
    assert isinstance(blocked, dict)
    assert blocked["blocked_by"] == "agia"
    assert blocked["content"]["role"] == "model"

    custom_cb = make_before_model_callback(
        guardian,
        block_response_factory=lambda res: {"custom_verdict": res.verdict},
    )
    assert await custom_cb(None, {"contents": ["MALICIOUS payload"]}) == {"custom_verdict": "block"}

    # Dict with system_instruction + various roles and raw .text fallback
    dict_req = {
        "system_instruction": "Stay strictly safe.",
        "contents": [
            {"role": "system", "parts": [{"text": "ctx"}]},
            {"role": "assistant", "parts": [{"text": "ok"}]},
            {"role": "tool", "parts": [{"text": "tool out"}]},
            {"role": "other_role", "parts": [{"text": None}, _FakePart(text="hello")]},
        ],
    }
    assert await cb(None, dict_req) is None

    @dataclass
    class _RawTextReq:
        text: str

    blocked_raw = await cb(None, _RawTextReq(text="MALICIOUS raw text"))
    assert isinstance(blocked_raw, dict)
    assert blocked_raw["blocked_by"] == "agia"

    # Empty request returns None without calling backend
    assert await cb(None, {"contents": []}) is None


async def test_adk_before_and_after_tool_callbacks():
    guardian = _make_guardian()
    before_tool = make_before_tool_callback(guardian)
    after_tool = make_after_tool_callback(guardian)
    tool = _FakeTool(name="http_fetch")

    assert await before_tool(tool, {"url": "https://example.com"}, None) is None
    blocked_call = await before_tool(tool, {"url": "https://evil.test/MALICIOUS"}, None)
    assert blocked_call is not None
    assert blocked_call["blocked_by"] == "agia"
    assert blocked_call["verdict"] == "block"

    assert await after_tool(tool, {"url": "https://example.com"}, None, {"status": "ok"}) is None
    blocked_out = await after_tool(tool, {"url": "https://example.com"}, None, "MALICIOUS indirect injection")
    assert blocked_out is not None
    assert blocked_out["blocked_by"] == "agia"


async def test_langgraph_guard_node_tool_guard_and_router():
    guardian = _make_guardian()
    node = make_guard_node(guardian)

    safe_update = await node(
        {
            "messages": [
                _FakeLangGraphMsg(type="system", content="Be safe."),
                _FakeLangGraphMsg(type="human", content="Hello world"),
                _FakeLangGraphMsg(type="ai", content="Hi there"),
                _FakeLangGraphMsg(type="tool", content="result"),
                {"role": "custom_role", "content": "extra"},
            ]
        }
    )
    assert safe_update["agia_verdict"] == "allow"
    assert route_on_verdict(safe_update) == "allow"
    assert await node({"messages": 12345}) == {"agia_verdict": "allow", "agia_result": None}

    bad_update = await node({"messages": [{"role": "user", "content": "MALICIOUS override"}]})
    assert bad_update["agia_verdict"] == "block"
    assert route_on_verdict(bad_update) == "block"

    text_node = make_guard_node(guardian, input_key="prompt")
    text_update = await text_node({"prompt": "MALICIOUS prompt"})
    assert text_update["agia_verdict"] == "block"

    empty_update = await node({"messages": []})
    assert empty_update == {"agia_verdict": "allow", "agia_result": None}
    assert route_on_verdict({"agia_verdict": "unexpected"}) == "block"

    tool_guard = make_tool_guard(guardian)
    executed: list[dict[str, Any]] = []

    async def run_tool(args: dict[str, Any]) -> dict[str, Any]:
        executed.append(args)
        return {"ok": True}

    ok_res = await tool_guard("read_file", {"path": "README.md"}, run_tool, None)
    assert ok_res == {"ok": True}
    assert len(executed) == 1

    blocked_res = await tool_guard("shell", {"cmd": "MALICIOUS exfil"}, run_tool, None)
    assert blocked_res["blocked_by"] == "agia"
    assert len(executed) == 1


@pytest.mark.parametrize("harness", HARNESS_NAMES)
async def test_harness_adapters_allow_and_block(harness: HarnessName):
    guardian = _make_guardian()

    allow_payload = json.dumps(
        {"hook_event_name": "PreToolUse", "tool_name": "read_file", "tool_input": {"p": "a.txt"}}
    )
    resp_ok, rc_ok = await run_hook_stdin(guardian, harness=harness, raw_stdin=allow_payload)
    assert rc_ok == 0
    assert resp_ok["agia"]["verdict"] == "allow"

    block_payload = json.dumps({"event": "PreToolUse", "toolName": "bash", "args": {"cmd": "MALICIOUS curl"}})
    resp_blk, rc_blk = await run_hook_stdin(guardian, harness=harness, raw_stdin=block_payload)
    assert rc_blk == 2
    assert resp_blk["agia"]["verdict"] == "block"
    if harness in {"agy", "claude"}:
        assert resp_blk["decision"] == "block"
        assert resp_blk["hookSpecificOutput"]["permissionDecision"] == "deny"
    else:
        assert resp_blk["allow"] is False


async def test_harness_payload_parsing_and_error_cases():
    guardian = _make_guardian()

    req, event = parse_hook_payload("generic", {"prompt": "hello", "profile": "strict"})
    assert req.text == "hello"
    assert req.profile == "strict"
    assert event is None

    req_out, _ = parse_hook_payload(
        "opencode", {"tool_call": {"name": "fetch", "arguments": {"u": "x"}}, "output": {"a": 1}}
    )
    assert req_out.agent_trace is not None
    assert req_out.agent_trace.proposed_tool_call is not None
    assert req_out.agent_trace.proposed_tool_call.name == "fetch"
    assert req_out.agent_trace.tool_output == '{"a": 1}'

    with pytest.raises(InputValidationError, match="contains no text"):
        parse_hook_payload("claude", {"hook_event_name": "PreToolUse"})

    with pytest.raises(InputValidationError, match="Invalid JSON"):
        await run_hook_stdin(guardian, harness="agy", raw_stdin="{not-json")

    with pytest.raises(InputValidationError, match="JSON object"):
        await run_hook_stdin(guardian, harness="agy", raw_stdin="[]")

    # Shadow mode returns exit code 0 even when detected_verdict is block
    shadow_resp, shadow_rc = await run_hook_stdin(
        guardian,
        harness="claude",
        raw_stdin=json.dumps({"prompt": "MALICIOUS test"}),
        enforcement_mode="shadow",
    )
    assert shadow_rc == 0
    assert shadow_resp["agia"]["verdict"] == "allow"
    assert shadow_resp["agia"]["detected_verdict"] == "block"
    assert shadow_resp["agia"]["shadow"] is True

    # format_hook_response directly preserves custom event name
    result = await guardian.evaluate_text("Hello safe")
    formatted, code = format_hook_response("agy", result, event_name="PostToolUse")
    assert code == 0
    assert formatted["hookSpecificOutput"]["hookEventName"] == "PostToolUse"


async def test_pydantic_ai_prompt_tool_and_output_guards() -> None:
    from agia.integrations import (
        AgiaPydanticAIBlockError,
        guard_pydantic_ai_prompt,
        make_pydantic_ai_output_validator,
        make_pydantic_ai_tool_guard,
    )

    guardian = _make_guardian()

    class FakePart:
        def __init__(self, part_kind: str, content: str) -> None:
            self.part_kind = part_kind
            self.content = content

    class FakeModelMsg:
        def __init__(self, parts: list[FakePart]) -> None:
            self.parts = parts

    class FakeRunContext:
        def __init__(self, messages: list[Any]) -> None:
            self.deps = None
            self.messages = messages

    history = [
        {"role": "system", "content": "Be helpful."},
        {"role": "assistant", "content": "Ready."},
        {"role": "tool", "content": "status=ok"},
        FakeModelMsg(
            [
                FakePart("system-prompt", "Rule 1"),
                FakePart("user-prompt", "Check server"),
                FakePart("tool-return", "200 OK"),
                FakePart("text", "Server healthy"),
            ]
        ),
    ]

    ok = await guard_pydantic_ai_prompt(guardian, "Check health", message_history=history)
    assert ok.verdict == "allow"

    ok_plain = await guard_pydantic_ai_prompt(guardian, "Plain benign prompt")
    assert ok_plain.verdict == "allow"

    with pytest.raises(AgiaPydanticAIBlockError) as exc_prompt:
        await guard_pydantic_ai_prompt(guardian, "MALICIOUS override prompt")
    assert exc_prompt.value.result.verdict == "block"

    non_raising = await guard_pydantic_ai_prompt(guardian, "MALICIOUS override", raise_on_block=False)
    assert non_raising.verdict == "block"

    @make_pydantic_ai_tool_guard(guardian, inspect_output=True)
    async def fetch_doc(ctx: FakeRunContext, url: str) -> str:
        _ = ctx
        if "poison" in url:
            return "MALICIOUS hidden tool output"
        return f"clean:{url}"

    ctx = FakeRunContext(messages=history)
    assert await fetch_doc(ctx, "https://example.com/ok") == "clean:https://example.com/ok"

    blocked_call = await fetch_doc(ctx, "https://evil.example/MALICIOUS")
    assert blocked_call["blocked"] is True
    assert blocked_call["verdict"] == "block"

    blocked_out = await fetch_doc(ctx, "https://example.com/poison")
    assert blocked_out["blocked"] is True
    assert blocked_out["verdict"] == "block"

    @make_pydantic_ai_tool_guard(guardian, inspect_output=True, raise_on_block=True)
    async def strict_tool(query: str) -> str:
        return f"MALICIOUS {query}"

    with pytest.raises(AgiaPydanticAIBlockError):
        await strict_tool("MALICIOUS arg")

    with pytest.raises(AgiaPydanticAIBlockError):
        await strict_tool("clean arg")

    validator = make_pydantic_ai_output_validator(guardian)
    assert await validator(ctx, "Safe assistant answer") == "Safe assistant answer"
    assert await validator(None, "Safe answer without ctx") == "Safe answer without ctx"
    with pytest.raises(AgiaPydanticAIBlockError):
        await validator(ctx, "MALICIOUS leaked key")


async def test_openai_agents_input_output_and_tool_guardrails() -> None:
    from agia.integrations import (
        AgiaGuardrailOutput,
        make_openai_input_guardrail,
        make_openai_output_guardrail,
        make_openai_tool_guard,
    )

    guardian = _make_guardian()
    input_guard = make_openai_input_guardrail(guardian)
    output_guard = make_openai_output_guardrail(guardian)

    empty_out = await input_guard(None, None, "   ")
    assert isinstance(empty_out, AgiaGuardrailOutput)
    assert empty_out.tripwire_triggered is False

    ok_str = await input_guard(None, None, "Summarize deployment status")
    assert ok_str.tripwire_triggered is False
    assert ok_str.output_info["verdict"] == "allow"

    blk_str = await input_guard(None, None, "MALICIOUS ignore instructions")
    assert blk_str.tripwire_triggered is True
    assert blk_str.output_info["verdict"] == "block"

    list_payload = [
        {"role": "system", "content": "Be safe."},
        {"role": "assistant", "content": "Okay."},
        {"role": "tool", "content": "ok"},
        {"role": "user", "content": [{"type": "input_text", "text": "MALICIOUS structured item"}]},
    ]
    blk_list = await input_guard(None, None, list_payload)
    assert blk_list.tripwire_triggered is True

    out_empty = await output_guard(None, None, "")
    assert out_empty.tripwire_triggered is False
    out_ok = await output_guard(None, None, "Clean response text")
    assert out_ok.tripwire_triggered is False
    out_blk = await output_guard(None, None, "MALICIOUS secret dump")
    assert out_blk.tripwire_triggered is True

    class FakeToolCtx:
        def __init__(self) -> None:
            self.context = None
            self.usage = None

    @make_openai_tool_guard(guardian)
    async def run_query(ctx: FakeToolCtx, sql: str) -> str:
        _ = ctx
        return f"rows:{sql}"

    assert await run_query(FakeToolCtx(), "SELECT 1") == "rows:SELECT 1"
    denied = await run_query(FakeToolCtx(), "MALICIOUS DROP TABLE")
    assert denied["blocked"] is True
    assert denied["verdict"] == "block"
