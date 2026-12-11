"""Typed exception hierarchy for AGIA."""

from __future__ import annotations


class AgiaError(Exception):
    """Base exception for all AGIA errors."""


class PolicyConfigError(AgiaError):
    """Raised when a YAML policy pack, profile, or check definition is invalid."""


class InputValidationError(AgiaError):
    """Raised when a request fails local pre-flight validation before any backend call."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "input_validation_error",
        status_code: int = 422,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.status_code = status_code


class BackendUnavailableError(AgiaError):
    """Raised when the decision backend is unavailable after bounded retries."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        retryable: bool = True,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retryable = retryable


class UpstreamSafetyBlockError(AgiaError):
    """Raised when the upstream Decisions API rejects input for a safety reason.

    Callers and the guardrail engine MUST treat this as fail-closed (`verdict="block"`,
    `reason="upstream_safety_block"`), never as an allow or HTTP 500.
    """

    def __init__(
        self,
        upstream_code: str,
        *,
        detail: str | None = None,
    ) -> None:
        message = f"Upstream safety block ({upstream_code})"
        if detail:
            message = f"{message}: {detail}"
        super().__init__(message)
        self.upstream_code = upstream_code
        self.detail = detail
