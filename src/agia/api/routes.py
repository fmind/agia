"""FastAPI route definitions for AGIA HTTP endpoints."""

from typing import Annotated, Any

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, ConfigDict, Field

from agia import __version__
from agia.config import EnforcementMode
from agia.engine import GuardianLike
from agia.exceptions import BackendUnavailableError, PolicyConfigError
from agia.models import (
    AgentTrace,
    GuardRequest,
    GuardResult,
    ThresholdOverride,
    ToolCall,
)
from agia.policy.registry import enforce_server_policy_lock, resolve_default_tool_profile


class ToolCallEvaluateRequest(BaseModel):
    """HTTP request payload for `POST /v1/evaluate/tool-call`."""

    model_config = ConfigDict(extra="forbid")

    tool_call: ToolCall
    trace: AgentTrace | None = None
    profile: str | None = Field(default=None, min_length=1, max_length=64)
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

    policy_digest: str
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
    policy_digest: str
    checks_loaded: int
    profiles_loaded: int
    warnings: list[str] = Field(default_factory=list)


def _get_guardian(request: Request) -> GuardianLike:
    guardian: Any = request.app.state.guardian
    return guardian


def _allow_overrides(request: Request) -> bool:
    settings: Any = getattr(request.app.state, "settings", None)
    return bool(settings is not None and getattr(settings, "allow_request_overrides", False))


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
        guardian: Annotated[GuardianLike, Depends(_get_guardian)],
    ) -> GuardResult:
        enforce_server_policy_lock(
            guardian.registry,
            default_profile=guardian.config.default_profile,
            server_enforcement_mode=guardian.config.enforcement_mode,
            allow_request_overrides=_allow_overrides(request),
            profile=payload.profile,
            enforcement_mode=payload.enforcement_mode,
            checks=payload.checks,
            threshold_overrides=payload.threshold_overrides,
        )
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
        guardian: Annotated[GuardianLike, Depends(_get_guardian)],
    ) -> GuardResult:
        effective_profile = payload.profile or resolve_default_tool_profile(guardian.config.default_profile)
        enforce_server_policy_lock(
            guardian.registry,
            default_profile=guardian.config.default_profile,
            server_enforcement_mode=guardian.config.enforcement_mode,
            allow_request_overrides=_allow_overrides(request),
            profile=effective_profile,
            enforcement_mode=payload.enforcement_mode,
            checks=payload.checks,
            threshold_overrides=payload.threshold_overrides,
            is_tool_call=True,
        )
        req_id = payload.request_id
        if req_id is None:
            state_id = getattr(request.state, "request_id", None)
            if isinstance(state_id, str) and state_id:
                req_id = state_id
        return await guardian.evaluate_tool_call(
            payload.tool_call,
            trace=payload.trace,
            profile=effective_profile,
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
        guardian: Annotated[GuardianLike, Depends(_get_guardian)],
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
        return ChecksListResponse(
            policy_digest=guardian.registry.policy_digest(),
            checks=checks,
            profiles=profiles,
        )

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
        summary="Readiness probe validating loaded policy packs and backend credentials",
    )
    async def readyz_endpoint(
        guardian: Annotated[GuardianLike, Depends(_get_guardian)],
    ) -> ReadyResponse:
        try:
            warnings = guardian.registry.validate()
        except PolicyConfigError as exc:
            raise BackendUnavailableError(
                f"Policy registry not ready: {exc}", status_code=503, retryable=False
            ) from exc
        backend = getattr(guardian, "backend", None)
        has_creds = getattr(backend, "has_credentials", None)
        if callable(has_creds) and not has_creds():
            raise BackendUnavailableError(
                "Decision backend credentials are not configured.",
                status_code=503,
                retryable=False,
            )
        return ReadyResponse(
            status="ready",
            version=__version__,
            policy_digest=guardian.registry.policy_digest(),
            checks_loaded=len(guardian.registry.list_checks()),
            profiles_loaded=len(guardian.registry.list_profiles()),
            warnings=warnings,
        )

    return router
