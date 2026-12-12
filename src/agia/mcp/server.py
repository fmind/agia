"""Official MCP 2.3+ server exposing AGIA guardrail checks over stdio and Streamable HTTP."""

from __future__ import annotations

from collections.abc import AsyncGenerator, Sequence
from contextlib import asynccontextmanager
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import ToolAnnotations
from pydantic import ValidationError
from starlette.applications import Starlette

from agia import AgiaGuardian, __version__
from agia.config import AgiaConfig
from agia.engine import GuardianLike
from agia.exceptions import AgiaError
from agia.models import AgentTrace, ConversationMessage, ToolCall
from agia.observability import ensure_stderr_logging
from agia.policy.registry import enforce_server_policy_lock, resolve_default_tool_profile

_READ_ONLY_ANNOTATIONS = ToolAnnotations(
    read_only_hint=True,
    destructive_hint=False,
    idempotent_hint=True,
    open_world_hint=False,
)


def _sanitize_validation_error(exc: ValidationError) -> str:
    """Format Pydantic validation errors with loc/type/msg only, never echoing raw input values."""
    parts = [
        f"{'.'.join(str(segment) for segment in err.get('loc', ()))}: {err.get('msg', 'invalid')} ({err.get('type', 'value_error')})"
        for err in exc.errors(include_url=False, include_input=False)
    ]
    return "Invalid input: " + "; ".join(parts) if parts else "Invalid input"


def _build_mcp_tool_trace(
    call: ToolCall,
    *,
    tool_output: str | None,
    user_prompt: str | None,
    tool_history: list[dict[str, Any]] | None,
) -> AgentTrace | None:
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
    if tool_output is None and not history_calls and not messages:
        return None
    return AgentTrace(
        messages=messages,
        tool_history=history_calls,
        proposed_tool_call=call,
        tool_output=tool_output,
    )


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
    guardian: GuardianLike | None = None,
    *,
    config: AgiaConfig | None = None,
    allow_request_overrides: bool = False,
) -> MCPServer[dict[str, Any]]:
    """Create a typed MCPServer exposing AGIA guardrail evaluation and inspection tools."""
    ensure_stderr_logging(json_output=True)
    owns_guardian = guardian is None
    active_guardian: GuardianLike = (
        guardian if guardian is not None else AgiaGuardian(config=config or AgiaConfig.from_env())
    )

    @asynccontextmanager
    async def _lifespan(_server: MCPServer[dict[str, Any]]) -> AsyncGenerator[dict[str, Any]]:
        try:
            yield {}
        finally:
            if owns_guardian:
                await active_guardian.aclose()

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
        lifespan=_lifespan,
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
            enforce_server_policy_lock(
                active_guardian.registry,
                default_profile=active_guardian.config.default_profile,
                server_enforcement_mode=active_guardian.config.enforcement_mode,
                allow_request_overrides=allow_request_overrides,
                profile=profile,
                checks=checks,
                is_tool_call=False,
            )
            result = await active_guardian.evaluate_text(
                text,
                profile=profile,
                checks=checks if allow_request_overrides else None,
            )
        except ValidationError as exc:
            raise ValueError(_sanitize_validation_error(exc)) from None
        except (AgiaError, ValueError) as exc:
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
        profile: str | None = None,
    ) -> dict[str, Any]:
        """Evaluate an agent tool invocation or tool output against AGIA security policies."""
        effective_profile = profile or resolve_default_tool_profile(active_guardian.config.default_profile)
        try:
            enforce_server_policy_lock(
                active_guardian.registry,
                default_profile=active_guardian.config.default_profile,
                server_enforcement_mode=active_guardian.config.enforcement_mode,
                allow_request_overrides=allow_request_overrides,
                profile=effective_profile,
                is_tool_call=True,
            )
            call = ToolCall(name=tool_name, arguments=dict(arguments or {}))
            trace = _build_mcp_tool_trace(
                call,
                tool_output=tool_output,
                user_prompt=user_prompt,
                tool_history=tool_history,
            )
            result = await active_guardian.evaluate_tool_call(
                call,
                trace=trace,
                profile=effective_profile,
            )
        except ValidationError as exc:
            raise ValueError(_sanitize_validation_error(exc)) from None
        except (AgiaError, TypeError, ValueError) as exc:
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
    server: MCPServer[Any],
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
