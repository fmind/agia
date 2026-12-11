"""Optional MCP server layer for AGIA (`agia[mcp]`)."""

from __future__ import annotations

from agia.mcp.server import (
    build_transport_security,
    create_mcp_http_app,
    create_mcp_server,
)

__all__ = [
    "build_transport_security",
    "create_mcp_http_app",
    "create_mcp_server",
]
