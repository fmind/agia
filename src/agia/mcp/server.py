"""Official MCP 2.3+ server exposing AGIA guardrail checks over stdio and Streamable HTTP."""

from __future__ import annotations

import importlib
from collections.abc import Sequence
from typing import Any, Protocol

from mcp.server.mcpserver import MCPServer
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import ToolAnnotations
from starlette.applications import Starlette

from agia import __version__
from agia.config import AgiaConfig, EnforcementMode
from agia.exceptions import AgiaError
from agia.models import AgentTrace, GuardRequest, GuardResult, ToolCall
from agia.policy.registry import PolicyRegistry

_READ_ONLY_ANNOTATIONS = ToolAnnotations(
    read_only_hint=True,
    destructive_hint=False,
    idempotent_hint=True,
    open_world_hint=False,
)


class _GuardianProtocol(Protocol):
    @property
    def registry(self) -> PolicyRegistry: ...

    async def evaluate(self, request: GuardRequest) -> GuardResult: ...

    async def evaluate_text(
        self,
        text: str,
        *,
        profile: str | None = None,
        checks: list[str] | None = None,
        enforcement_mode: EnforcementMode | None = None,
    ) -> GuardResult: ...

    async def evaluate_tool_call(
        self,
        tool_call: ToolCall,
        *,
        trace: AgentTrace | None = None,
        profile: str = "agent_tool_guard",
        checks: list[str] | None = None,
        enforcement_mode: EnforcementMode | None = None,
    ) -> GuardResult: ...


def _default_guardian(config: AgiaConfig | None = None) -> _GuardianProtocol:
    engine_module = importlib.import_module("agia.engine")
    guardian_cls: Any = engine_module.AgiaGuardian
    return guardian_cls(config=config)


def build_transport_security(
    host: str = "127.0.0.1",
    *,
    allowed_hosts: Sequence[str] | None = None,
    allowed_origins: Sequence[str] | None = None,
) -> TransportSecuritySettings:
    """Build explicit DNS-rebinding protection settings for MCP Streamable HTTP.

    MCP SDK 2.2/2.3 leaves DNS-rebinding protection disabled on `0.0.0.0` unless
    explicit `TransportSecuritySettings` is supplied.
    """
    hosts = list(allowed_hosts) if allowed_hosts else ["127.0.0.1:*", "localhost:*", "[::1]:*"]
    origins = list(allowed_origins) if allowed_origins else ["http://127.0.0.1:*", "http://localhost:*"]
    wildcard_hosts = frozenset({"127.0.0.1", "localhost", "::", "", ".".join(("0", "0", "0", "0"))})
    if host not in wildcard_hosts:
        host_pattern = f"{host}:*"
        if host_pattern not in hosts:
            hosts.append(host_pattern)
    return TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=hosts,
        allowed_origins=origins,
    )


def create_mcp_server(
    guardian: _GuardianProtocol | None = None,
    *,
    config: AgiaConfig | None = None,
) -> MCPServer:
    """Create a typed MCPServer exposing AGIA guardrail evaluation and inspection tools."""
    active_guardian = guardian if guardian is not None else _default_guardian(config)
    server = MCPServer(
        name="agia",
        title="AGIA Security Guardrail",
        description="IT-security guardrail for intelligent agents powered by Google Gemini Decision 1.",
        instructions=(
            "Use agia_evaluate_text to inspect untrusted prompts or responses, "
            "agia_evaluate_tool_call to inspect proposed tool calls or tool outputs, "
            "and agia_list_checks / agia_list_profiles to inspect active security policies."
        ),
        version=__version__,
    )

    @server.tool(
        name="agia_evaluate_text",
        description="Evaluate untrusted text for IT-security threats (prompt injection, secrets, smuggling).",
        annotations=_READ_ONLY_ANNOTATIONS,
    )
    async def agia_evaluate_text(
        text: str,
        profile: str | None = None,
        checks: list[str] | None = None,
        enforcement_mode: EnforcementMode | None = None,
    ) -> dict[str, Any]:
        """Evaluate plain text against an AGIA security profile or explicit check list."""
        try:
            result = await active_guardian.evaluate_text(
                text,
                profile=profile,
                checks=checks,
                enforcement_mode=enforcement_mode,
            )
        except AgiaError as exc:
            raise ValueError(str(exc)) from exc
        return result.model_dump(mode="json")

    @server.tool(
        name="agia_evaluate_tool_call",
        description="Evaluate a proposed agent tool call and optional tool output for exfiltration or abuse.",
        annotations=_READ_ONLY_ANNOTATIONS,
    )
    async def agia_evaluate_tool_call(
        tool_name: str,
        arguments: dict[str, Any] | None = None,
        tool_output: str | None = None,
        profile: str = "agent_tool_guard",
        enforcement_mode: EnforcementMode | None = None,
    ) -> dict[str, Any]:
        """Evaluate an agent tool invocation or tool output against AGIA security policies."""
        call = ToolCall(name=tool_name, arguments=dict(arguments or {}))
        trace = AgentTrace(proposed_tool_call=call, tool_output=tool_output) if tool_output is not None else None
        try:
            result = await active_guardian.evaluate_tool_call(
                call,
                trace=trace,
                profile=profile,
                enforcement_mode=enforcement_mode,
            )
        except AgiaError as exc:
            raise ValueError(str(exc)) from exc
        return result.model_dump(mode="json")

    @server.tool(
        name="agia_list_checks",
        description="List registered AGIA security checks and their threshold configuration.",
        annotations=_READ_ONLY_ANNOTATIONS,
    )
    async def agia_list_checks(enabled_only: bool = False) -> dict[str, Any]:
        """Return metadata for registered security checks."""
        checks = active_guardian.registry.list_checks(enabled_only=enabled_only)
        items = [
            {
                "id": check.id,
                "type": check.type,
                "category": check.category,
                "description": check.description,
                "enabled": check.enabled,
                "thresholds": {"flag": check.thresholds.flag, "block": check.thresholds.block},
                "tags": list(check.tags),
            }
            for check in checks
        ]
        return {"total": len(items), "checks": items}

    @server.tool(
        name="agia_list_profiles",
        description="List named AGIA security profiles and their included checks.",
        annotations=_READ_ONLY_ANNOTATIONS,
    )
    async def agia_list_profiles() -> dict[str, Any]:
        """Return metadata for all registered policy profiles."""
        profiles = active_guardian.registry.list_profiles()
        items = [
            {
                "name": prof.name,
                "description": prof.description,
                "enforcement_mode": prof.enforcement_mode,
                "checks": list(prof.checks),
            }
            for prof in profiles
        ]
        return {"total": len(items), "profiles": items}

    return server


def create_mcp_http_app(
    server: MCPServer,
    *,
    host: str = "127.0.0.1",
    path: str = "/mcp",
    allowed_hosts: Sequence[str] | None = None,
    allowed_origins: Sequence[str] | None = None,
    max_request_body_size: int = 4_194_304,
) -> Starlette:
    """Create a stateless Streamable HTTP Starlette app with explicit DNS-rebinding protection."""
    security = build_transport_security(
        host=host,
        allowed_hosts=allowed_hosts,
        allowed_origins=allowed_origins,
    )
    return server.streamable_http_app(
        streamable_http_path=path,
        json_response=True,
        stateless_http=True,
        max_request_body_size=max_request_body_size,
        transport_security=security,
        host=host,
    )
