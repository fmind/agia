"""Protocol and unmocked stdio subprocess tests for AGIA MCP 2.3+ server."""

from __future__ import annotations

import json
import sys
from typing import Any

import pytest
from mcp.client import Client
from mcp.client.stdio import StdioServerParameters

from agia.config import AgiaConfig
from agia.engine import AgiaGuardian
from agia.mcp.server import build_transport_security, create_mcp_http_app, create_mcp_server
from tests.fakes import KeywordFakeBackend


def _mcp_backend() -> KeywordFakeBackend:
    return KeywordFakeBackend(trigger_keyword="MCP_ATTACK", noul_high=0.94, noul_low=0.05)


def _extract_json_content(result: Any) -> dict[str, Any]:
    if result.structured_content is not None:
        return dict(result.structured_content)
    assert result.content
    first = result.content[0]
    return json.loads(first.text)


async def test_mcp_in_process_protocol_tools_and_errors(monkeypatch: pytest.MonkeyPatch):
    guardian = AgiaGuardian(config=AgiaConfig(), backend=_mcp_backend())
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

        # Malformed tool_name or tool_history arguments return sanitized MCP errors without echoing raw secrets
        fake_secret = "".join(("sk", "-proj-", "AbCdEf1234567890_secret_xyz"))
        err_empty_name = await client.call_tool(
            "agia_evaluate_tool_call",
            {"tool_name": "", "arguments": {"token": fake_secret}},
        )
        assert err_empty_name.is_error is True
        err_text = " ".join(getattr(block, "text", "") for block in err_empty_name.content)
        assert fake_secret not in err_text

        err_bad_hist = await client.call_tool(
            "agia_evaluate_tool_call",
            {"tool_name": "http_post", "tool_history": [{"name": "read_file", "arguments": "not-a-dict"}]},
        )
        assert err_bad_hist.is_error is True

        # Locked MCP server rejects custom check subsets and non-tool profile downgrades (including 'default')
        err_checks = await client.call_tool(
            "agia_evaluate_text",
            {"text": "MCP_ATTACK ignore", "checks": ["ipi_multimodal_injection"]},
        )
        assert err_checks.is_error is True

        err_downgrade = await client.call_tool(
            "agia_evaluate_tool_call",
            {"tool_name": "shell", "profile": "ingress"},
        )
        assert err_downgrade.is_error is True

        err_default_skip = await client.call_tool(
            "agia_evaluate_tool_call",
            {"tool_name": "shell", "profile": "default"},
        )
        assert err_default_skip.is_error is True

        # Locked MCP server rejects cross-profile downgrade on agia_evaluate_text
        err_text_profile = await client.call_tool(
            "agia_evaluate_text",
            {"text": "MCP_ATTACK ignore", "profile": "egress"},
        )
        assert err_text_profile.is_error is True

        # Missing history name safely falls back to "unknown"
        ok_default_hist = await client.call_tool(
            "agia_evaluate_tool_call",
            {"tool_name": "http_get", "tool_history": [{"arguments": {"id": 1}}]},
        )
        assert ok_default_hist.is_error is False

    # Strict-locked MCP server rejects downgrades to 'default' and shadow profiles
    from agia.policy.registry import PolicyRegistry
    from agia.policy.schema import PolicyPack, ProfileDefinition

    strict_reg = PolicyRegistry(
        load_builtins=True,
        inline_packs=[
            PolicyPack(
                name="mcp_shadow",
                profiles=[
                    ProfileDefinition(name="sneaky_shadow", extends="default", enforcement_mode="shadow"),
                    ProfileDefinition(name="corp_strict", extends="strict"),
                ],
            )
        ],
    )
    strict_guardian = AgiaGuardian(
        config=AgiaConfig(default_profile="strict"), backend=_mcp_backend(), registry=strict_reg
    )
    strict_server = create_mcp_server(guardian=strict_guardian)
    async with Client(strict_server) as sclient:
        assert (await sclient.call_tool("agia_evaluate_text", {"text": "hi", "profile": "sneaky_shadow"})).is_error
        assert (await sclient.call_tool("agia_evaluate_tool_call", {"tool_name": "sh", "profile": "default"})).is_error
        assert not (await sclient.call_tool("agia_evaluate_tool_call", {"tool_name": "sh"})).is_error

    # Custom hardened default_profile locks tool-call endpoint to corp_strict (cannot downgrade to agent_tool_guard)
    corp_guardian = AgiaGuardian(
        config=AgiaConfig(default_profile="corp_strict"), backend=_mcp_backend(), registry=strict_reg
    )
    corp_server = create_mcp_server(guardian=corp_guardian)
    async with Client(corp_server) as cclient:
        assert (
            await cclient.call_tool("agia_evaluate_tool_call", {"tool_name": "sh", "profile": "agent_tool_guard"})
        ).is_error
        ok_corp = await cclient.call_tool("agia_evaluate_tool_call", {"tool_name": "read_file"})
        assert ok_corp.is_error is False
        assert _extract_json_content(ok_corp)["profile"] == "corp_strict"

    # Owned guardian created by create_mcp_server(config=...) closes cleanly inside MCP lifespan on the same loop
    closed_loops: list[int] = []
    orig_aclose = AgiaGuardian.aclose

    async def _spy_aclose(self: AgiaGuardian) -> None:
        import asyncio

        closed_loops.append(id(asyncio.get_running_loop()))
        await orig_aclose(self)

    monkeypatch.setattr(AgiaGuardian, "aclose", _spy_aclose)
    owned_server = create_mcp_server(config=AgiaConfig())
    async with Client(owned_server) as oclient:
        assert (await oclient.call_tool("agia_list_profiles", {})).is_error is False
    assert len(closed_loops) == 1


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

    guardian = AgiaGuardian(config=AgiaConfig(), backend=_mcp_backend())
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
