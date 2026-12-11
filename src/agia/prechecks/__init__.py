"""Deterministic pre-check protocol, findings model, and plugin registry."""

from __future__ import annotations

import json
from importlib.metadata import entry_points
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from agia.exceptions import PolicyConfigError
from agia.models import GuardRequest, Verdict
from agia.serializer import SerializedInput

PRECHECK_ENTRY_POINT_GROUP = "agia.prechecks"


class PreCheckFinding(BaseModel):
    """Finding emitted by a deterministic pre-check before or alongside model evaluation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    check_id: str = Field(min_length=1, max_length=128)
    verdict: Verdict
    risk_score: float = Field(ge=0.0, le=1.0)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    reason: str = Field(min_length=1, max_length=512)
    evidence: dict[str, Any] = Field(default_factory=dict)


def collect_untrusted_text(request: GuardRequest) -> str:
    """Collect all untrusted text segments from a GuardRequest for deterministic pre-checks."""
    parts: list[str] = []
    if request.text:
        parts.append(request.text)
    if request.agent_trace is not None:
        trace = request.agent_trace
        parts.extend(msg.content for msg in trace.messages)
        for call in trace.tool_history:
            parts.append(json.dumps(call.arguments, sort_keys=True, default=str))
            if call.output:
                parts.append(call.output)
        if trace.proposed_tool_call is not None:
            parts.append(json.dumps(trace.proposed_tool_call.arguments, sort_keys=True, default=str))
        if trace.tool_output:
            parts.append(trace.tool_output)
    return "\n".join(parts)


@runtime_checkable
class PreCheck(Protocol):
    """Protocol implemented by built-in and third-party deterministic pre-checks."""

    name: str

    def run(self, request: GuardRequest, serialized: SerializedInput) -> list[PreCheckFinding]:
        """Inspect the request and return zero or more deterministic findings."""
        ...


class PreCheckRegistry:
    """Ordered registry of deterministic pre-checks with entry-point discovery."""

    def __init__(self, checks: list[PreCheck] | None = None) -> None:
        self._checks: dict[str, PreCheck] = {}
        if checks:
            for check in checks:
                self.register(check)

    def register(self, check: PreCheck, *, replace: bool = False) -> None:
        """Register a PreCheck instance by its unique name."""
        if not isinstance(check, PreCheck):
            msg = f"Object {check!r} does not satisfy the PreCheck protocol"
            raise PolicyConfigError(msg)
        if not check.name:
            msg = "PreCheck.name must be non-empty"
            raise PolicyConfigError(msg)
        if check.name in self._checks and not replace:
            msg = f"PreCheck {check.name!r} is already registered"
            raise PolicyConfigError(msg)
        self._checks[check.name] = check

    def unregister(self, name: str) -> None:
        """Remove a registered PreCheck by name if present."""
        self._checks.pop(name, None)

    def get(self, name: str) -> PreCheck | None:
        """Return a registered PreCheck by name, or None."""
        return self._checks.get(name)

    def list_checks(self) -> list[PreCheck]:
        """Return all registered PreCheck instances in registration order."""
        return list(self._checks.values())

    def load_entry_points(self, group: str = PRECHECK_ENTRY_POINT_GROUP, *, replace: bool = True) -> int:
        """Discover and register pre-check plugins from importlib.metadata entry points."""
        loaded = 0
        for ep in entry_points(group=group):
            obj = ep.load()
            instance = obj() if isinstance(obj, type) or (callable(obj) and not isinstance(obj, PreCheck)) else obj
            if not isinstance(instance, PreCheck):
                msg = f"Entry point {ep.name!r} in group {group!r} did not produce a valid PreCheck"
                raise PolicyConfigError(msg)
            self.register(instance, replace=replace)
            loaded += 1
        return loaded

    def run_all(self, request: GuardRequest, serialized: SerializedInput) -> list[PreCheckFinding]:
        """Run all registered pre-checks in order and collect their findings."""
        findings: list[PreCheckFinding] = []
        for check in self._checks.values():
            findings.extend(check.run(request, serialized))
        return findings
