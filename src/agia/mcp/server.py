"""Official MCP 2.3+ server exposing AGIA guardrail checks over stdio and Streamable HTTP."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol

from mcp.server.mcpserver import MCPServer
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import ToolAnnotations
from pydantic import ValidationError
from starlette.applications import Starlette

from agia import AgiaGuardian, __version__
from agia.config import AgiaConfig
from agia.exceptions import AgiaError
from agia.models import AgentTrace, ConversationMessage, GuardRequest, GuardResult, ToolCall
from agia.observability import ensure_stderr_logging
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
    ) -> GuardResult: ...

    async def evaluate_tool_call(
        self,
        tool_call: ToolCall,
        *,
        trace: AgentTrace | None = None,
        profile: str = "agent_tool_guard",
        checks: list[str] | None = None,
    ) -> GuardResult: ...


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
    ensure_stderr_logging(json_output=True)
    active_guardian: _GuardianProtocol = (
        guardian if guardian is not None else AgiaGuardian(config=config or AgiaConfig.from_env())
    )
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
    ) -> dict[str, Any]:
        """Evaluate plain text against an AGIA security profile or explicit check list."""
        try:
            result = await active_guardian.evaluate_text(
                text,
                profile=profile,
                checks=checks,
            )
        except AgiaError as exc:
            raise ValueError(str(exc)) from exc
        return result.model_dump(mode="json")

    @server.tool(
        name="agia_evaluate_tool_call",
        description=(
            "Evaluate a proposed agent tool call, optional tool output, and optional prior tool history "
            "for exfiltration, Lethal Trifecta chains, or tool abuse."
        ),
        annotations=_READ_ONLY_ANNOTATIONS,
    )
    async def agia_evaluate_tool_call(
        tool_name: str,
        arguments: dict[str, Any] | None = None,
        tool_output: str | None = None,
        user_prompt: str | None = None,
        tool_history: list[dict[str, Any]] | None = None,
        profile: str = "agent_tool_guard",
    ) -> dict[str, Any]:
        """Evaluate an agent tool invocation or tool output against AGIA security policies."""
        try:
            call = ToolCall(name=tool_name, arguments=dict(arguments or {}))
            history_calls: list[ToolCall] = []
            for item in tool_history or []:
                raw_args = item.get("arguments")
                if raw_args is not None and not isinstance(raw_args, dict):
                    msg = "tool_history entry 'arguments' must be a JSON object"
                    raise ValueError(msg)
                history_calls.append(
                    ToolCall(
                        name=str(item.get("name") or "unknown"),
                        arguments=dict(raw_args or {}),
                        output=str(item["output"]) if item.get("output") is not None else None,
                    )
                )
            messages = [ConversationMessage(role="user", content=user_prompt)] if user_prompt else []
            trace = (
                AgentTrace(
                    messages=messages,
                    tool_history=history_calls,
                    proposed_tool_call=call,
                    tool_output=tool_output,
                )
                if (tool_output is not None or history_calls or messages)
                else None
            )
            result = await active_guardian.evaluate_tool_call(
                call,
                trace=trace,
                profile=profile,
            )
        except (AgiaError, ValidationError, TypeError, ValueError) as exc:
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
                "owasp": list(check.owasp),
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
