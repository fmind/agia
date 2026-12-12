"""AGIA: AI Guardrail for Intelligent Agents built on Google Gemini Decision 1."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _pkg_version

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
from agia.engine import AgiaGuardian, SyncAgiaGuardian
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


def _resolve_version(package_name: str = "agia") -> str:
    try:
        return _pkg_version(package_name)
    except PackageNotFoundError:
        return "0.0.0+dev"


__version__ = _resolve_version("agia")

__all__ = [
    "COST_PER_MILLION_INPUT_TOKENS_USD",
    "DEFAULT_MODEL",
    "UPSTREAM_SAFETY_CODES",
    "AgentTrace",
    "AgiaConfig",
    "AgiaError",
    "AgiaGuardian",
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
    "SyncAgiaGuardian",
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
