"""FastAPI route definitions for AGIA HTTP endpoints."""

from typing import Annotated, Any, Protocol

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, ConfigDict, Field

from agia import __version__
from agia.config import EnforcementMode
from agia.exceptions import BackendUnavailableError, PolicyConfigError
from agia.models import (
    AgentTrace,
    GuardRequest,
    GuardResult,
    ThresholdOverride,
    ToolCall,
)
from agia.policy.registry import PolicyRegistry


class GuardianService(Protocol):
    """Minimal protocol satisfied by AgiaGuardian for HTTP route handlers."""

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
        threshold_overrides: dict[str, ThresholdOverride] | None = None,
        request_id: str | None = None,
    ) -> GuardResult: ...

    async def evaluate_tool_call(
        self,
        tool_call: ToolCall,
        *,
        trace: AgentTrace | None = None,
        profile: str = "agent_tool_guard",
        checks: list[str] | None = None,
        enforcement_mode: EnforcementMode | None = None,
        threshold_overrides: dict[str, ThresholdOverride] | None = None,
        request_id: str | None = None,
    ) -> GuardResult: ...

    async def aclose(self) -> None: ...


class ToolCallEvaluateRequest(BaseModel):
    """HTTP request payload for `POST /v1/evaluate/tool-call`."""

    model_config = ConfigDict(extra="forbid")

    tool_call: ToolCall
    trace: AgentTrace | None = None
    profile: str = Field(default="agent_tool_guard", min_length=1, max_length=64)
    checks: list[str] | None = Field(default=None, min_length=1, max_length=1000)
    enforcement_mode: EnforcementMode | None = None
    threshold_overrides: dict[str, ThresholdOverride] = Field(default_factory=dict)
    request_id: str | None = Field(default=None, min_length=1, max_length=128)


class CheckSummary(BaseModel):
    """Public metadata for a registered security check."""

    model_config = ConfigDict(extra="forbid")

    id: str
    type: str
    category: str
    description: str
    enabled: bool
    flag_threshold: float
    block_threshold: float
    tags: list[str] = Field(default_factory=list)
    owasp: list[str] = Field(default_factory=list)


class ProfileSummary(BaseModel):
    """Public metadata for a registered security profile."""

    model_config = ConfigDict(extra="forbid")

    name: str
    description: str
    enforcement_mode: EnforcementMode | None = None
    checks: list[str] = Field(default_factory=list)


class ChecksListResponse(BaseModel):
    """Response model for `GET /v1/checks`."""

    model_config = ConfigDict(extra="forbid")

    checks: list[CheckSummary]
    profiles: list[ProfileSummary]


class HealthResponse(BaseModel):
    """Response model for `GET /healthz`."""

    model_config = ConfigDict(extra="forbid")

    status: str = "ok"
    version: str = __version__


class ReadyResponse(BaseModel):
    """Response model for `GET /readyz`."""

    model_config = ConfigDict(extra="forbid")

    status: str = "ready"
    version: str = __version__
    checks_loaded: int
    profiles_loaded: int
    warnings: list[str] = Field(default_factory=list)


def _get_guardian(request: Request) -> GuardianService:
    guardian: Any = request.app.state.guardian
    return guardian


def build_router() -> APIRouter:
    """Create the AGIA HTTP API router."""
    router = APIRouter()

    @router.post(
        "/v1/evaluate",
        response_model=GuardResult,
        tags=["guardrail"],
        summary="Evaluate text, agent traces, or multimodal attachments",
    )
    async def evaluate_endpoint(
        payload: GuardRequest,
        request: Request,
        guardian: Annotated[GuardianService, Depends(_get_guardian)],
    ) -> GuardResult:
        if payload.request_id is None:
            req_id = getattr(request.state, "request_id", None)
            if isinstance(req_id, str) and req_id:
                payload = payload.model_copy(update={"request_id": req_id})
        return await guardian.evaluate(payload)

    @router.post(
        "/v1/evaluate/tool-call",
        response_model=GuardResult,
        tags=["guardrail"],
        summary="Evaluate a proposed agent tool call and optional trace",
    )
    async def evaluate_tool_call_endpoint(
        payload: ToolCallEvaluateRequest,
        request: Request,
        guardian: Annotated[GuardianService, Depends(_get_guardian)],
    ) -> GuardResult:
        req_id = payload.request_id
        if req_id is None:
            state_id = getattr(request.state, "request_id", None)
            if isinstance(state_id, str) and state_id:
                req_id = state_id
        return await guardian.evaluate_tool_call(
            payload.tool_call,
            trace=payload.trace,
            profile=payload.profile,
            checks=payload.checks,
            enforcement_mode=payload.enforcement_mode,
            threshold_overrides=payload.threshold_overrides or None,
            request_id=req_id,
        )

    @router.get(
        "/v1/checks",
        response_model=ChecksListResponse,
        tags=["policy"],
        summary="List registered security checks and profiles",
    )
    async def list_checks_endpoint(
        guardian: Annotated[GuardianService, Depends(_get_guardian)],
        enabled_only: bool = False,
    ) -> ChecksListResponse:
        checks = [
            CheckSummary(
                id=c.id,
                type=c.type,
                category=c.category,
                description=c.description,
                enabled=c.enabled,
                flag_threshold=c.thresholds.flag,
                block_threshold=c.thresholds.block,
                tags=list(c.tags),
                owasp=list(c.owasp),
            )
            for c in guardian.registry.list_checks(enabled_only=enabled_only)
        ]
        profiles = [
            ProfileSummary(
                name=p.name,
                description=p.description,
                enforcement_mode=p.enforcement_mode,
                checks=list(p.checks),
            )
            for p in guardian.registry.list_profiles()
        ]
        return ChecksListResponse(checks=checks, profiles=profiles)

    @router.get(
        "/healthz",
        response_model=HealthResponse,
        tags=["ops"],
        summary="Liveness probe",
    )
    async def healthz_endpoint() -> HealthResponse:
        return HealthResponse(status="ok", version=__version__)

    @router.get(
        "/readyz",
        response_model=ReadyResponse,
        tags=["ops"],
        summary="Readiness probe validating loaded policy packs",
    )
    async def readyz_endpoint(
        guardian: Annotated[GuardianService, Depends(_get_guardian)],
    ) -> ReadyResponse:
        try:
            warnings = guardian.registry.validate()
        except PolicyConfigError as exc:
            raise BackendUnavailableError(f"Policy registry not ready: {exc}", status_code=503) from exc
        return ReadyResponse(
            status="ready",
            version=__version__,
            checks_loaded=len(guardian.registry.list_checks()),
            profiles_loaded=len(guardian.registry.list_profiles()),
            warnings=warnings,
        )

    return router
