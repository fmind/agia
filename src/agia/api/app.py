"""FastAPI application factory with RFC 9457 Problem Details and pure ASGI security headers."""

import importlib
import re
import uuid
from collections.abc import AsyncGenerator, MutableMapping
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Any

import structlog
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from agia import AgiaGuardian, __version__
from agia.api.routes import build_router
from agia.config import AgiaConfig
from agia.engine import GuardianLike
from agia.exceptions import (
    BackendUnavailableError,
    InputValidationError,
    PolicyConfigError,
)
from agia.observability import ensure_stderr_logging

logger = structlog.get_logger("agia.api")
PROBLEM_MEDIA_TYPE = "application/problem+json"
_SAFE_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
_WILDCARD_BIND_IPV4 = ".".join(("0", "0", "0", "0"))
_DEFAULT_HOST_LOCKED_BINDS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1", _WILDCARD_BIND_IPV4, "::", ""})
_DEFAULT_LOOPBACK_ALLOWED_HOSTS: tuple[str, ...] = ("127.0.0.1", "localhost", "::1")
_DOCS_HTML_PATHS: frozenset[str] = frozenset({"/docs", "/docs/oauth2-redirect", "/redoc"})
_API_CSP = b"default-src 'none'"
_DOCS_CSP = (
    b"default-src 'self'; "
    b"script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
    b"style-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net https://fonts.googleapis.com; "
    b"img-src 'self' data: https://fastapi.tiangolo.com https://cdn.redoc.ly; "
    b"font-src 'self' https://cdn.jsdelivr.net https://fonts.gstatic.com; "
    b"worker-src 'self' blob:"
)

_API_DESCRIPTION = """
**AGIA** (*AI Guardrail for Intelligent Agents*) evaluates untrusted prompts,
multi-turn agent traces, tool calls, and multimodal attachments against YAML
IT-security policies using Google Gemini Decision 1 (`gemini-decision-1`).

### Perimeter Authentication

AGIA does **not** ship built-in HTTP authentication middleware. Deploy this
service behind perimeter IAM or an API gateway (Cloud Run IAM, Apigee, Envoy,
or mTLS) that authenticates callers before forwarding traffic.
""".strip()


class ApiSettings(BaseSettings):
    """Runtime settings for the AGIA FastAPI server (`AGIA_API_*` env vars)."""

    model_config = SettingsConfigDict(env_prefix="AGIA_API_", extra="forbid")

    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)
    max_body_size: int = Field(default=2_097_152, ge=1024, le=104_857_600)
    mount_mcp: bool = False
    allow_request_overrides: bool = False
    allowed_hosts: list[str] = Field(default_factory=list)
    mcp_allowed_hosts: list[str] = Field(default_factory=lambda: ["127.0.0.1:*", "localhost:*", "[::1]:*"])
    mcp_allowed_origins: list[str] = Field(default_factory=lambda: ["http://127.0.0.1:*", "http://localhost:*"])
    docs_enabled: bool = True


class ProblemDetail(BaseModel):
    """RFC 9457 Problem Details response body."""

    model_config = ConfigDict(extra="forbid")

    type: str = "about:blank"
    title: str
    status: int
    detail: str
    instance: str | None = None
    code: str | None = None
    request_id: str | None = None
    errors: list[dict[str, Any]] | None = None


def _sanitize_request_id(raw: str | None) -> str:
    if raw is not None and _SAFE_REQUEST_ID_RE.fullmatch(raw):
        return raw
    return uuid.uuid4().hex


class SecurityHeadersMiddleware:
    """Pure ASGI middleware attaching baseline security headers and X-Request-ID."""

    def __init__(self, app: ASGIApp) -> None:
        self._app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return

        incoming_id: str | None = None
        for key, value in scope.get("headers", []):
            if key.lower() == b"x-request-id":
                incoming_id = value.decode("latin-1", errors="ignore").strip()
                break
        request_id = _sanitize_request_id(incoming_id)
        state = scope.setdefault("state", {})
        if isinstance(state, MutableMapping):
            state["request_id"] = request_id

        rewriting_413 = False
        path = str(scope.get("path", "/"))

        async def send_with_headers(message: Message) -> None:
            nonlocal rewriting_413
            if message["type"] == "http.response.start":
                status_code = int(message.get("status", 200))
                headers = list(message.get("headers", []))
                content_type = next(
                    (v.decode("latin-1", errors="ignore") for k, v in headers if k.lower() == b"content-type"), ""
                )
                if status_code == 413 and not content_type.startswith(PROBLEM_MEDIA_TYPE):
                    rewriting_413 = True
                    payload = (
                        ProblemDetail(
                            type="https://agia.dev/problems/payload_too_large",
                            title="Payload Too Large",
                            status=413,
                            detail="Request body exceeds the configured maximum size limit.",
                            instance=path,
                            code="payload_too_large",
                            request_id=request_id,
                        )
                        .model_dump_json(exclude_none=True)
                        .encode("utf-8")
                    )
                    new_headers: list[tuple[bytes, bytes]] = [
                        (b"content-type", PROBLEM_MEDIA_TYPE.encode("ascii")),
                        (b"content-length", str(len(payload)).encode("ascii")),
                        (b"x-content-type-options", b"nosniff"),
                        (b"cache-control", b"no-store"),
                        (b"content-security-policy", b"default-src 'none'"),
                        (b"x-request-id", request_id.encode("ascii")),
                    ]
                    await send({"type": "http.response.start", "status": 413, "headers": new_headers})
                    await send({"type": "http.response.body", "body": payload, "more_body": False})
                    return

                existing = {k.lower() for k, _ in headers}
                is_docs_html = path in _DOCS_HTML_PATHS and status_code == 200 and content_type.startswith("text/html")
                csp_value = _DOCS_CSP if is_docs_html else _API_CSP
                defaults: tuple[tuple[bytes, bytes], ...] = (
                    (b"x-content-type-options", b"nosniff"),
                    (b"cache-control", b"no-store"),
                    (b"content-security-policy", csp_value),
                    (b"x-request-id", request_id.encode("ascii")),
                )
                for header_name, header_value in defaults:
                    if header_name not in existing:
                        headers.append((header_name, header_value))
                message = {**message, "headers": headers}
            elif rewriting_413 and message["type"] == "http.response.body":
                return
            await send(message)

        await self._app(scope, receive, send_with_headers)


def _problem_response(
    request: Request,
    *,
    status: int,
    title: str,
    detail: str,
    code: str | None = None,
    errors: list[dict[str, Any]] | None = None,
) -> JSONResponse:
    req_id = getattr(request.state, "request_id", None)
    body = ProblemDetail(
        type=f"https://agia.dev/problems/{code or status}",
        title=title,
        status=status,
        detail=detail,
        instance=str(request.url.path),
        code=code,
        request_id=req_id if isinstance(req_id, str) else None,
        errors=errors,
    )
    return JSONResponse(
        status_code=status,
        content=body.model_dump(exclude_none=True),
        media_type=PROBLEM_MEDIA_TYPE,
    )


def _default_guardian(config: AgiaConfig | None = None) -> GuardianLike:
    return AgiaGuardian(config=config if config is not None else AgiaConfig.from_env())


def _parse_host_port(raw_host: str, *, allow_wildcard_port: bool = False) -> tuple[str, str | None] | None:
    value = raw_host.strip().lower()
    if not value or any(ch.isspace() or ch in "/\\@" for ch in value):
        return None
    if value.startswith("["):
        end = value.find("]")
        if end <= 1:
            return None
        host = value[1:end]
        rest = value[end + 1 :]
        if not rest:
            return host, None
        if not rest.startswith(":"):
            return None
        port = rest[1:]
    elif value.count(":") == 1:
        host, port = value.split(":", 1)
    else:
        return value.rstrip("."), None
    if not host:
        return None
    if port == "*" and allow_wildcard_port:
        return host.rstrip("."), "*"
    if not port.isdigit() or not (1 <= int(port) <= 65535):
        return None
    return host.rstrip("."), port


def _host_matches(raw_host: str, patterns: tuple[str, ...]) -> bool:
    parsed_req = _parse_host_port(raw_host, allow_wildcard_port=False)
    if parsed_req is None:
        return False
    req_host, req_port = parsed_req
    for pattern in patterns:
        norm = pattern.strip().lower()
        if not norm:
            continue
        if norm == "*":
            return True
        parsed_pat = _parse_host_port(norm, allow_wildcard_port=True)
        if parsed_pat is None:
            continue
        pat_host, pat_port = parsed_pat
        if pat_port is not None and pat_port not in ("*", req_port):
            continue
        if pat_host.startswith("*."):
            if req_host.endswith(pat_host[1:]) and len(req_host) > len(pat_host) - 1:
                return True
        elif req_host == pat_host:
            return True
    return False


class _HostValidationMiddleware:
    """Reject DNS-rebinding Host headers on REST routes when host allowlisting is active."""

    def __init__(self, app: ASGIApp, allowed_hosts: tuple[str, ...]) -> None:
        self._app = app
        self._allowed_hosts = allowed_hosts

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and self._allowed_hosts:
            host_values = [
                value.decode("latin-1", errors="ignore")
                for key, value in scope.get("headers", [])
                if key.lower() == b"host"
            ]
            if len(host_values) != 1 or not _host_matches(host_values[0], self._allowed_hosts):
                req_id = str((scope.get("state") or {}).get("request_id") or uuid.uuid4().hex)
                payload = (
                    ProblemDetail(
                        type="https://agia.dev/problems/invalid_host",
                        title="Invalid Host Header",
                        status=421,
                        detail="Request Host header is not in the server's allowed_hosts list.",
                        instance=str(scope.get("path", "/")),
                        code="invalid_host",
                        request_id=req_id,
                    )
                    .model_dump_json(exclude_none=True)
                    .encode("utf-8")
                )
                await send(
                    {
                        "type": "http.response.start",
                        "status": 421,
                        "headers": [
                            (b"content-type", PROBLEM_MEDIA_TYPE.encode("ascii")),
                            (b"content-length", str(len(payload)).encode("ascii")),
                        ],
                    }
                )
                await send({"type": "http.response.body", "body": payload, "more_body": False})
                return
        await self._app(scope, receive, send)


class _McpExactPathMiddleware:
    """Normalize exact `/mcp` requests to `/mcp/` so Streamable HTTP POST avoids 307 redirects."""

    def __init__(self, app: ASGIApp) -> None:
        self._app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and scope.get("path") == "/mcp":
            scope = {**scope, "path": "/mcp/", "raw_path": b"/mcp/"}
        await self._app(scope, receive, send)


class _AgiaFastAPI(FastAPI):
    """FastAPI subclass placing SecurityHeadersMiddleware at the outermost ASGI layer."""

    def __init__(
        self,
        *args: Any,
        normalize_mcp_path: bool = False,
        allowed_hosts: tuple[str, ...] = (),
        **kwargs: Any,
    ) -> None:
        self._normalize_mcp_path = normalize_mcp_path
        self._allowed_hosts = allowed_hosts
        super().__init__(*args, **kwargs)

    def build_middleware_stack(self) -> ASGIApp:
        app = super().build_middleware_stack()
        if self._normalize_mcp_path:
            app = _McpExactPathMiddleware(app)
        if self._allowed_hosts:
            app = _HostValidationMiddleware(app, self._allowed_hosts)
        return SecurityHeadersMiddleware(app)


def _register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(InputValidationError)
    async def handle_input_validation(request: Request, exc: InputValidationError) -> JSONResponse:
        if exc.status_code == 413:
            title = "Payload Too Large"
        elif exc.status_code == 403:
            title = "Forbidden Policy Override"
        else:
            title = "Invalid Input"
        return _problem_response(
            request,
            status=exc.status_code,
            title=title,
            detail=str(exc),
            code=exc.code,
        )

    @app.exception_handler(PolicyConfigError)
    async def handle_policy_error(request: Request, exc: PolicyConfigError) -> JSONResponse:
        return _problem_response(
            request,
            status=400,
            title="Invalid Policy Configuration",
            detail=str(exc),
            code="policy_config_error",
        )

    @app.exception_handler(BackendUnavailableError)
    async def handle_backend_unavailable(request: Request, exc: BackendUnavailableError) -> JSONResponse:
        req_id = getattr(request.state, "request_id", None)
        logger.error(
            "agia.api.backend_unavailable",
            request_id=req_id if isinstance(req_id, str) else None,
            path=str(request.url.path),
            error_type=type(exc).__name__,
            upstream_status=exc.status_code,
            retryable=exc.retryable,
        )
        return _problem_response(
            request,
            status=503,
            title="Decision Backend Unavailable",
            detail="Upstream decision backend is temporarily unavailable.",
            code="backend_unavailable",
        )

    @app.exception_handler(RequestValidationError)
    async def handle_request_validation(request: Request, exc: RequestValidationError) -> JSONResponse:
        sanitized_errors = [
            {"loc": list(err.get("loc", ())), "msg": str(err.get("msg", "")), "type": str(err.get("type", ""))}
            for err in exc.errors()
        ]
        return _problem_response(
            request,
            status=422,
            title="Unprocessable Entity",
            detail="Request validation failed.",
            code="request_validation_error",
            errors=sanitized_errors,
        )

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_exception(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        title = "Payload Too Large" if exc.status_code == 413 else "HTTP Error"
        detail = str(exc.detail) if exc.detail else title
        return _problem_response(
            request,
            status=exc.status_code,
            title=title,
            detail=detail,
            code=f"http_{exc.status_code}",
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        req_id = getattr(request.state, "request_id", None)
        logger.error(
            "agia.api.internal_error",
            request_id=req_id if isinstance(req_id, str) else None,
            path=str(request.url.path),
            error_type=type(exc).__name__,
        )
        return _problem_response(
            request,
            status=500,
            title="Internal Server Error",
            detail="An unexpected internal error occurred.",
            code="internal_server_error",
        )


def create_app(
    *,
    guardian: GuardianLike | None = None,
    config: AgiaConfig | None = None,
    settings: ApiSettings | None = None,
) -> FastAPI:
    """Create and configure the AGIA FastAPI ASGI application."""
    ensure_stderr_logging(json_output=True)
    api_settings = settings or ApiSettings()
    owns_guardian = guardian is None
    active_guardian = guardian if guardian is not None else _default_guardian(config)

    mcp_module: Any = None
    mcp_server: Any = None
    if api_settings.mount_mcp:
        mcp_module = importlib.import_module("agia.mcp.server")
        mcp_server = mcp_module.create_mcp_server(
            guardian=active_guardian,
            allow_request_overrides=api_settings.allow_request_overrides,
        )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncGenerator[None]:
        async with AsyncExitStack() as stack:
            if mcp_server is not None:
                await stack.enter_async_context(mcp_server.session_manager.run())
            try:
                yield
            finally:
                if owns_guardian:
                    await active_guardian.aclose()

    effective_allowed_hosts = (
        tuple(api_settings.allowed_hosts)
        if api_settings.allowed_hosts
        else (_DEFAULT_LOOPBACK_ALLOWED_HOSTS if api_settings.host in _DEFAULT_HOST_LOCKED_BINDS else ())
    )

    app = _AgiaFastAPI(
        title="AGIA Guardrail API",
        version=__version__,
        description=_API_DESCRIPTION,
        max_body_size=api_settings.max_body_size,
        telemetry={"logs": False},
        docs_url="/docs" if api_settings.docs_enabled else None,
        redoc_url="/redoc" if api_settings.docs_enabled else None,
        openapi_url="/openapi.json" if api_settings.docs_enabled else None,
        lifespan=lifespan,
        normalize_mcp_path=mcp_server is not None,
        allowed_hosts=effective_allowed_hosts,
    )
    app.state.guardian = active_guardian
    app.state.settings = api_settings
    _register_exception_handlers(app)
    app.include_router(build_router())

    if mcp_server is not None and mcp_module is not None:
        mcp_app = mcp_module.create_mcp_http_app(
            mcp_server,
            host=api_settings.host,
            path="/",
            allowed_hosts=api_settings.mcp_allowed_hosts,
            allowed_origins=api_settings.mcp_allowed_origins,
            max_request_body_size=api_settings.max_body_size,
        )
        app.mount("/mcp", mcp_app)

    return app
