"""Optional FastAPI HTTP service layer for AGIA (`agia[api]`)."""

from agia.api.app import ApiSettings, ProblemDetail, create_app

__all__ = [
    "ApiSettings",
    "ProblemDetail",
    "create_app",
]
