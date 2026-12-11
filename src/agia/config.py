"""Configuration models for AGIA providers, limits, and runtime policies."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator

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
    timeout_seconds: float = Field(default=30.0, gt=0.0, le=300.0)
    max_retries: int = Field(default=3, ge=0, le=10)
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

    @model_validator(mode="after")
    def _validate_attachment_bounds(self) -> LimitsConfig:
        if self.max_pdf_bytes > self.max_total_inline_bytes:
            msg = "max_pdf_bytes must be <= max_total_inline_bytes"
            raise ValueError(msg)
        return self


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
    enable_telemetry: bool = False
