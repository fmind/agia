"""AGIA: AI Guardrail for Intelligent Agents built on Google Gemini Decision 1."""

from __future__ import annotations

import importlib
from typing import Any

from agia.backend.base import (
    COST_PER_MILLION_INPUT_TOKENS_USD,
    UPSTREAM_SAFETY_CODES,
    DecisionBackend,
    calculate_input_cost_usd,
)
from agia.backend.google_genai import GoogleGenAIDecisionBackend
from agia.config import (
    DEFAULT_MODEL,
    AgiaConfig,
    BackendErrorPolicy,
    EnforcementMode,
    LimitsConfig,
    ProviderConfig,
    ProviderType,
)
from agia.exceptions import (
    AgiaError,
    BackendUnavailableError,
    InputValidationError,
    PolicyConfigError,
    UpstreamSafetyBlockError,
)
from agia.models import (
    AgentTrace,
    Attachment,
    CheckResult,
    ConversationMessage,
    DecisionAnswer,
    DecisionQuestion,
    DecisionResponse,
    GuardRequest,
    GuardResult,
    ThresholdOverride,
    ToolCall,
    UsageSummary,
    Verdict,
    worst_verdict,
)
from agia.policy.registry import PolicyRegistry
from agia.policy.schema import CheckDefinition, PolicyPack, ProfileDefinition, ThresholdConfig
from agia.prechecks import PreCheck, PreCheckFinding, PreCheckRegistry
from agia.serializer import SerializedInput, serialize_request

__version__ = "0.1.0"

__all__ = [
    "COST_PER_MILLION_INPUT_TOKENS_USD",
    "DEFAULT_MODEL",
    "UPSTREAM_SAFETY_CODES",
    "AgentTrace",
    "AgiaConfig",
    "AgiaError",
    "Attachment",
    "BackendErrorPolicy",
    "BackendUnavailableError",
    "CheckDefinition",
    "CheckResult",
    "ConversationMessage",
    "DecisionAnswer",
    "DecisionBackend",
    "DecisionQuestion",
    "DecisionResponse",
    "EnforcementMode",
    "GoogleGenAIDecisionBackend",
    "GuardRequest",
    "GuardResult",
    "InputValidationError",
    "LimitsConfig",
    "PolicyConfigError",
    "PolicyPack",
    "PolicyRegistry",
    "PreCheck",
    "PreCheckFinding",
    "PreCheckRegistry",
    "ProfileDefinition",
    "ProviderConfig",
    "ProviderType",
    "SerializedInput",
    "ThresholdConfig",
    "ThresholdOverride",
    "ToolCall",
    "UpstreamSafetyBlockError",
    "UsageSummary",
    "Verdict",
    "__version__",
    "calculate_input_cost_usd",
    "serialize_request",
    "worst_verdict",
]


def __getattr__(name: str) -> Any:
    if name == "AgiaGuardian":
        engine_module = importlib.import_module("agia.engine")
        return engine_module.AgiaGuardian
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)
