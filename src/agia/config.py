"""Configuration models for AGIA providers, limits, and runtime policies."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator, model_validator

EnforcementMode = Literal["enforce", "shadow"]
BackendErrorPolicy = Literal["fail_closed", "fail_open"]
ProviderType = Literal["aistudio", "vertex"]

DEFAULT_MODEL = "gemini-decision-1"
DECISIONS_MAX_INPUT_TOKENS = 262_144
DECISIONS_MAX_QUESTIONS = 1_000
DECISIONS_MAX_PDF_BYTES = 50 * 1024 * 1024
DECISIONS_MAX_TOTAL_INLINE_BYTES = 100 * 1024 * 1024


class ProviderConfig(BaseModel):
    """Configuration for the upstream Gemini Decision 1 backend provider."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    provider: ProviderType = "aistudio"
    model: str = Field(default=DEFAULT_MODEL, min_length=1, max_length=128)
    api_key: SecretStr | None = None
    project: str | None = Field(default=None, min_length=1, max_length=128)
    location: str = Field(default="us-central1", min_length=1, max_length=64)
    api_version: str | None = Field(default=None, min_length=1, max_length=32)
    timeout_seconds: float = Field(default=15.0, gt=0.0, le=300.0)
    max_retries: int = Field(default=2, ge=0, le=10)
    retry_base_delay_seconds: float = Field(default=0.5, ge=0.0, le=30.0)
    retry_max_delay_seconds: float = Field(default=8.0, ge=0.1, le=60.0)

    @property
    def resolved_api_version(self) -> str:
        """Return the configured API version or the provider-specific default."""
        if self.api_version is not None:
            return self.api_version
        return "v1beta1" if self.provider == "vertex" else "v1beta"

    @model_validator(mode="after")
    def _validate_retry_bounds(self) -> ProviderConfig:
        if self.retry_base_delay_seconds > self.retry_max_delay_seconds:
            msg = "retry_base_delay_seconds must be <= retry_max_delay_seconds"
            raise ValueError(msg)
        return self


class LimitsConfig(BaseModel):
    """Pre-flight input, attachment, question, and token ceiling limits."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    max_input_bytes: int = Field(default=2_000_000, ge=1, le=DECISIONS_MAX_TOTAL_INLINE_BYTES)
    max_estimated_tokens: int = Field(default=240_000, ge=1, lt=DECISIONS_MAX_INPUT_TOKENS)
    max_questions: int = Field(default=DECISIONS_MAX_QUESTIONS, ge=1, le=DECISIONS_MAX_QUESTIONS)
    max_pdf_bytes: int = Field(default=DECISIONS_MAX_PDF_BYTES, ge=1, le=DECISIONS_MAX_PDF_BYTES)
    max_total_inline_bytes: int = Field(
        default=DECISIONS_MAX_TOTAL_INLINE_BYTES,
        ge=1,
        le=DECISIONS_MAX_TOTAL_INLINE_BYTES,
    )
    max_attachments: int = Field(default=16, ge=1, le=64)
    chars_per_token_estimate: float = Field(default=3.5, gt=0.5, le=10.0)
    allow_remote_attachment_uris: bool = False
    allowed_attachment_hosts: tuple[str, ...] = ()

    @field_validator("allowed_attachment_hosts", mode="after")
    @classmethod
    def _normalize_allowed_hosts(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        normalized: list[str] = []
        for raw in value:
            host = raw.strip().rstrip(".").lower()
            if not host:
                continue
            if "*" in host:
                msg = f"allowed_attachment_hosts must not contain wildcard entries: {raw!r}"
                raise ValueError(msg)
            if host not in normalized:
                normalized.append(host)
        return tuple(normalized)

    @model_validator(mode="after")
    def _validate_attachment_bounds(self) -> LimitsConfig:
        if self.max_pdf_bytes > self.max_total_inline_bytes:
            msg = "max_pdf_bytes must be <= max_total_inline_bytes"
            raise ValueError(msg)
        if self.allow_remote_attachment_uris and not self.allowed_attachment_hosts:
            msg = "allow_remote_attachment_uris=True requires a non-empty allowed_attachment_hosts allowlist"
            raise ValueError(msg)
        return self


def _parse_bool_env(raw: str | None, *, default: bool) -> bool:
    if raw is None or not raw.strip():
        return default
    lowered = raw.strip().lower()
    if lowered in {"1", "true", "yes", "on"}:
        return True
    if lowered in {"0", "false", "no", "off"}:
        return False
    msg = f"Invalid boolean environment value: {raw!r}"
    raise ValueError(msg)


def _parse_csv_tuple(raw: str | None) -> tuple[str, ...]:
    if raw is None or not raw.strip():
        return ()
    return tuple(item.strip().lower() for item in raw.split(",") if item.strip())


def _parse_policy_paths(raw: str | None) -> tuple[Path, ...]:
    if raw is None or not raw.strip():
        return ()
    tokens: list[str] = []
    for chunk in raw.split(","):
        tokens.extend(chunk.split(os.pathsep))
    return tuple(Path(item.strip()) for item in tokens if item.strip())


class AgiaConfig(BaseModel):
    """Top-level AGIA runtime configuration."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    provider: ProviderConfig = Field(default_factory=ProviderConfig)
    limits: LimitsConfig = Field(default_factory=LimitsConfig)
    default_profile: str = Field(default="default", min_length=1, max_length=64)
    enforcement_mode: EnforcementMode = "enforce"
    on_backend_error: BackendErrorPolicy = "fail_closed"
    policy_paths: tuple[Path, ...] = ()
    enable_prechecks: bool = True
    short_circuit_on_precheck_block: bool = True
    redact_secrets_before_upstream: bool = False
    enable_telemetry: bool = False

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> AgiaConfig:
        """Build an AgiaConfig from process or explicit environment variables."""
        source = os.environ if env is None else env
        provider_raw = (source.get("AGIA_PROVIDER") or "aistudio").strip().lower()
        if provider_raw not in ("aistudio", "vertex"):
            msg = f"Unsupported AGIA_PROVIDER value: {provider_raw!r}"
            raise ValueError(msg)

        model = (source.get("AGIA_MODEL") or DEFAULT_MODEL).strip() or DEFAULT_MODEL
        raw_api_key = source.get("GEMINI_API_KEY") or source.get("GOOGLE_API_KEY")
        api_key = SecretStr(raw_api_key) if raw_api_key else None
        project = (source.get("GOOGLE_CLOUD_PROJECT") or source.get("GCP_PROJECT") or "").strip() or None
        location = (source.get("GOOGLE_CLOUD_LOCATION") or "us-central1").strip() or "us-central1"

        enforcement_raw = (source.get("AGIA_ENFORCEMENT_MODE") or "enforce").strip().lower()
        if enforcement_raw not in ("enforce", "shadow"):
            msg = f"Unsupported AGIA_ENFORCEMENT_MODE value: {enforcement_raw!r}"
            raise ValueError(msg)

        error_policy_raw = (source.get("AGIA_ON_BACKEND_ERROR") or "fail_closed").strip().lower()
        if error_policy_raw not in ("fail_closed", "fail_open"):
            msg = f"Unsupported AGIA_ON_BACKEND_ERROR value: {error_policy_raw!r}"
            raise ValueError(msg)

        default_profile = (source.get("AGIA_DEFAULT_PROFILE") or "default").strip() or "default"
        policy_paths = _parse_policy_paths(source.get("AGIA_POLICY_PATHS"))
        enable_prechecks = _parse_bool_env(source.get("AGIA_ENABLE_PRECHECKS"), default=True)
        short_circuit = _parse_bool_env(source.get("AGIA_SHORT_CIRCUIT_PRECHECK_BLOCK"), default=True)
        redact_secrets = _parse_bool_env(source.get("AGIA_REDACT_SECRETS_BEFORE_UPSTREAM"), default=False)
        enable_telemetry = _parse_bool_env(source.get("AGIA_ENABLE_TELEMETRY"), default=False)
        allow_remote_uris = _parse_bool_env(source.get("AGIA_ALLOW_REMOTE_ATTACHMENT_URIS"), default=False)
        allowed_att_hosts = _parse_csv_tuple(source.get("AGIA_ALLOWED_ATTACHMENT_HOSTS"))

        timeout_raw = (source.get("AGIA_TIMEOUT_SECONDS") or "").strip()
        timeout_seconds = float(timeout_raw) if timeout_raw else 15.0
        retries_raw = (source.get("AGIA_MAX_RETRIES") or "").strip()
        max_retries = int(retries_raw) if retries_raw else 2

        return cls(
            provider=ProviderConfig(
                provider=provider_raw,
                model=model,
                api_key=api_key,
                project=project,
                location=location,
                timeout_seconds=timeout_seconds,
                max_retries=max_retries,
            ),
            limits=LimitsConfig(
                allow_remote_attachment_uris=allow_remote_uris,
                allowed_attachment_hosts=allowed_att_hosts,
            ),
            default_profile=default_profile,
            enforcement_mode=enforcement_raw,
            on_backend_error=error_policy_raw,
            policy_paths=policy_paths,
            enable_prechecks=enable_prechecks,
            short_circuit_on_precheck_block=short_circuit,
            redact_secrets_before_upstream=redact_secrets,
            enable_telemetry=enable_telemetry,
        )
