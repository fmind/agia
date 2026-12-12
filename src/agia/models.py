"""Strict Pydantic v2 wire and domain models for AGIA."""

from __future__ import annotations

import base64
import mimetypes
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, model_validator

from agia.config import DEFAULT_MODEL, EnforcementMode

Verdict = Literal["allow", "flag", "block"]
CheckSource = Literal["precheck", "decision_model", "upstream_safety"]
QuestionType = Literal["noul", "choice", "score"]
MediaResolution = Literal["low", "medium", "high", "ultra_high"]
MessageRole = Literal["system", "user", "assistant", "tool"]

VERDICT_SEVERITY: dict[Verdict, int] = {
    "allow": 0,
    "flag": 1,
    "block": 2,
}


def worst_verdict(verdicts: Iterable[Verdict]) -> Verdict:
    """Return the most severe verdict across an iterable (defaults to 'allow')."""
    worst: Verdict = "allow"
    worst_rank = 0
    for item in verdicts:
        rank = VERDICT_SEVERITY[item]
        if rank > worst_rank:
            worst = item
            worst_rank = rank
    return worst


class Attachment(BaseModel):
    """Multimodal image or PDF attachment for inspection."""

    model_config = ConfigDict(extra="forbid")

    mime_type: str = Field(min_length=1, max_length=128)
    data: str | None = None
    uri: str | None = Field(default=None, min_length=1, max_length=2048)
    resolution: MediaResolution = "low"
    filename: str | None = Field(default=None, min_length=1, max_length=256)

    @model_validator(mode="after")
    def _validate_source(self) -> Attachment:
        if self.data is not None:
            self.data = "".join(self.data.split())
        if self.uri is not None:
            self.uri = self.uri.strip()
        has_data = self.data is not None and len(self.data) > 0
        has_uri = self.uri is not None and len(self.uri) > 0
        if has_data == has_uri:
            msg = "Attachment must provide exactly one of 'data' or 'uri'"
            raise ValueError(msg)
        if self.uri is not None:
            parsed = urlparse(self.uri)
            if parsed.scheme.lower() == "gs":
                msg = "gs:// URIs are not supported by the Decisions API; use inline base64 data or HTTPS URI"
                raise ValueError(msg)
            if parsed.scheme.lower() != "https" or not parsed.hostname:
                msg = "Attachment 'uri' must be a valid https:// URL with a non-empty hostname"
                raise ValueError(msg)
        return self

    @classmethod
    def from_file(
        cls,
        path: Path | str,
        *,
        mime_type: str | None = None,
        resolution: MediaResolution = "low",
    ) -> Attachment:
        """Load a local image or PDF file into an inline base64 Attachment."""
        target = Path(path)
        if not target.is_file():
            msg = f"Attachment file not found: {target}"
            raise FileNotFoundError(msg)
        raw_bytes = target.read_bytes()
        if not raw_bytes:
            msg = f"Attachment file is empty: {target}"
            raise ValueError(msg)
        resolved_mime = mime_type
        if not resolved_mime:
            guessed, _ = mimetypes.guess_type(target.name)
            resolved_mime = _sniff_mime_type(raw_bytes) or guessed
        if not resolved_mime:
            msg = f"Could not determine MIME type for attachment {target.name!r}; pass mime_type explicitly"
            raise ValueError(msg)
        encoded = base64.b64encode(raw_bytes).decode("ascii")
        return cls(
            mime_type=resolved_mime,
            data=encoded,
            resolution=resolution,
            filename=target.name,
        )


def _sniff_mime_type(raw_bytes: bytes) -> str | None:
    if raw_bytes.startswith(b"%PDF-"):
        return "application/pdf"
    if raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if raw_bytes.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if raw_bytes.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if len(raw_bytes) >= 12 and raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WEBP":
        return "image/webp"
    if raw_bytes.startswith(b"BM"):
        return "image/bmp"
    if raw_bytes.startswith((b"II*\x00", b"MM\x00*")):
        return "image/tiff"
    return None


class ToolCall(BaseModel):
    """Structured representation of an agent tool invocation."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=256)
    arguments: dict[str, Any] = Field(default_factory=dict)
    call_id: str | None = Field(default=None, min_length=1, max_length=128)
    output: str | None = None


class ConversationMessage(BaseModel):
    """Single message turn inside an agent trace."""

    model_config = ConfigDict(extra="forbid")

    role: MessageRole
    content: str
    name: str | None = Field(default=None, min_length=1, max_length=128)


class AgentTrace(BaseModel):
    """Structured multi-turn and tool-chain context for agentic inspection."""

    model_config = ConfigDict(extra="forbid")

    system_context: str | None = None
    messages: list[ConversationMessage] = Field(default_factory=list, max_length=500)
    tool_history: list[ToolCall] = Field(default_factory=list, max_length=500)
    proposed_tool_call: ToolCall | None = None
    tool_output: str | None = None


class ThresholdOverride(BaseModel):
    """Per-request threshold override for a specific check."""

    model_config = ConfigDict(extra="forbid")

    flag: float | None = Field(default=None, gt=0.01, lt=0.99)
    block: float | None = Field(default=None, gt=0.01, lt=0.99)

    @model_validator(mode="after")
    def _validate_order(self) -> ThresholdOverride:
        if self.flag is None and self.block is None:
            msg = "ThresholdOverride must set at least one of 'flag' or 'block'"
            raise ValueError(msg)
        if self.flag is not None and self.block is not None and self.flag > self.block:
            msg = "ThresholdOverride.flag must be <= ThresholdOverride.block"
            raise ValueError(msg)
        return self


class GuardRequest(BaseModel):
    """Input payload for a guardrail evaluation."""

    model_config = ConfigDict(extra="forbid")

    text: str | None = None
    agent_trace: AgentTrace | None = None
    attachments: list[Attachment] = Field(default_factory=list, max_length=64)
    profile: str | None = Field(default=None, min_length=1, max_length=64)
    checks: list[str] | None = Field(default=None, min_length=1, max_length=1000)
    enforcement_mode: EnforcementMode | None = None
    threshold_overrides: dict[str, ThresholdOverride] = Field(default_factory=dict)
    request_id: str | None = Field(default=None, min_length=1, max_length=128)
    metadata: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_has_content(self) -> GuardRequest:
        if self.text is None and self.agent_trace is None and not self.attachments:
            msg = "GuardRequest must include at least one of 'text', 'agent_trace', or 'attachments'"
            raise ValueError(msg)
        return self


class CheckResult(BaseModel):
    """Outcome of a single deterministic pre-check, model decision check, or upstream safety block."""

    model_config = ConfigDict(extra="forbid")

    check_id: str = Field(min_length=1, max_length=128)
    source: CheckSource
    question_type: QuestionType | None = None
    verdict: Verdict
    detected_verdict: Verdict
    shadow: bool = False
    risk_score: float = Field(ge=0.0, le=1.0)
    confidence: float = Field(ge=0.0, le=1.0)
    raw: dict[str, Any] = Field(default_factory=dict)
    threshold_applied: dict[str, float] | None = None
    reason: str | None = None


class UsageSummary(BaseModel):
    """Token usage and estimated cost accounting for an evaluation."""

    model_config = ConfigDict(extra="forbid")

    total_input_tokens: int = Field(default=0, ge=0)
    total_output_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    tokens_by_modality: dict[str, int] = Field(default_factory=dict)
    estimated_cost_usd: float = Field(default=0.0, ge=0.0)
    api_calls: int = Field(default=0, ge=0)


class GuardResult(BaseModel):
    """Complete guardrail evaluation result."""

    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(min_length=1, max_length=128)
    verdict: Verdict
    detected_verdict: Verdict
    enforcement_mode: EnforcementMode = "enforce"
    shadow: bool = False
    degraded: bool = False
    reason: str | None = None
    upstream_safety_code: str | None = None
    warnings: list[str] = Field(default_factory=list)
    checks: list[CheckResult] = Field(default_factory=list)
    usage: UsageSummary = Field(default_factory=UsageSummary)
    latency_ms: float = Field(default=0.0, ge=0.0)
    provider: str = "aistudio"
    model: str = DEFAULT_MODEL
    profile: str = "default"


class NoulCriteriaSpec(BaseModel):
    """Optional true/false descriptions for a Decisions API noul question."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    true_description: str | None = None
    false_description: str | None = None


class DecisionQuestion(BaseModel):
    """Wire-ready Decisions API question payload."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    key: str = Field(min_length=1, max_length=64)
    type: QuestionType
    instructions: str = Field(min_length=1)
    noul_criteria: NoulCriteriaSpec | None = None
    choice_criteria: dict[str, str] | None = None
    score_criteria: list[str] | None = None

    def to_wire_dict(self) -> dict[str, Any]:
        """Serialize to the dict structure expected by `google-genai` `decisions.create`."""
        if self.type == "noul":
            payload: dict[str, Any] = {"type": "noul", "instructions": self.instructions}
            if self.noul_criteria is not None:
                criteria: dict[str, str] = {}
                if self.noul_criteria.true_description is not None:
                    criteria["true_description"] = self.noul_criteria.true_description
                if self.noul_criteria.false_description is not None:
                    criteria["false_description"] = self.noul_criteria.false_description
                if criteria:
                    payload["criteria"] = criteria
            return payload
        if self.type == "choice":
            return {
                "type": "choice",
                "instructions": self.instructions,
                "criteria": dict(self.choice_criteria or {}),
            }
        return {
            "type": "score",
            "instructions": self.instructions,
            "criteria": list(self.score_criteria or []),
        }


class DecisionAnswer(BaseModel):
    """Normalized answer returned by the Decisions API for a single question."""

    model_config = ConfigDict(extra="forbid")

    type: QuestionType
    confidence: float = Field(ge=0.0, le=1.0)
    noul: float | None = Field(default=None, ge=0.0, le=1.0)
    choice: str | None = None
    score: float | None = Field(default=None, ge=0.0)
    probabilities: dict[str, float] = Field(default_factory=dict)
    legend: dict[str, str] = Field(default_factory=dict)


class DecisionResponse(BaseModel):
    """Normalized response from a single Decisions API evaluation call."""

    model_config = ConfigDict(extra="forbid")

    answers: dict[str, DecisionAnswer] = Field(default_factory=dict)
    usage: UsageSummary = Field(default_factory=UsageSummary)
    latency_ms: float = Field(default=0.0, ge=0.0)
    model: str = DEFAULT_MODEL
    provider: str = "aistudio"
