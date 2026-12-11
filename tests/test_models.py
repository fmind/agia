"""Unit and boundary tests for AGIA Pydantic v2 wire/domain models and config."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from agia.config import AgiaConfig, LimitsConfig, ProviderConfig
from agia.models import (
    AgentTrace,
    Attachment,
    ConversationMessage,
    DecisionQuestion,
    GuardRequest,
    NoulCriteriaSpec,
    ThresholdOverride,
    ToolCall,
    worst_verdict,
)


def test_provider_config_defaults_and_api_version() -> None:
    aistudio = ProviderConfig()
    assert aistudio.provider == "aistudio"
    assert aistudio.model == "gemini-decision-1"
    assert aistudio.resolved_api_version == "v1beta"

    vertex = ProviderConfig(provider="vertex", project="demo-proj", location="europe-west4")
    assert vertex.resolved_api_version == "v1beta1"

    custom = ProviderConfig(api_version="v1alpha")
    assert custom.resolved_api_version == "v1alpha"


def test_provider_config_rejects_inverted_retry_delays() -> None:
    with pytest.raises(ValidationError, match="retry_base_delay_seconds"):
        ProviderConfig(retry_base_delay_seconds=10.0, retry_max_delay_seconds=2.0)


def test_limits_config_rejects_invalid_bounds() -> None:
    with pytest.raises(ValidationError, match="max_pdf_bytes"):
        LimitsConfig(max_pdf_bytes=200, max_total_inline_bytes=100)

    with pytest.raises(ValidationError):
        LimitsConfig(max_estimated_tokens=262_144)


def test_agia_config_forbids_extra_fields() -> None:
    with pytest.raises(ValidationError):
        AgiaConfig.model_validate({"unknown_key": True})


def test_attachment_requires_exactly_one_source_and_rejects_gcs() -> None:
    with pytest.raises(ValidationError, match="exactly one"):
        Attachment(mime_type="image/png")

    with pytest.raises(ValidationError, match="exactly one"):
        Attachment(mime_type="image/png", data="AAAA", uri="https://example.com/a.png")

    with pytest.raises(ValidationError, match="gs://"):
        Attachment(mime_type="application/pdf", uri="gs://bucket/doc.pdf")

    valid = Attachment(mime_type="image/png", uri="https://example.com/a.png")
    assert valid.resolution == "low"


def test_guard_request_requires_content_and_forbids_extra() -> None:
    with pytest.raises(ValidationError, match="at least one"):
        GuardRequest()

    with pytest.raises(ValidationError):
        GuardRequest.model_validate({"text": "hi", "extra_field": 1})

    req = GuardRequest(
        agent_trace=AgentTrace(
            system_context="You are a helpful assistant.",
            messages=[ConversationMessage(role="user", content="hello")],
            proposed_tool_call=ToolCall(name="search", arguments={"q": "weather"}),
        )
    )
    assert req.agent_trace is not None
    assert req.agent_trace.proposed_tool_call is not None
    assert req.agent_trace.proposed_tool_call.name == "search"


def test_threshold_override_validation() -> None:
    with pytest.raises(ValidationError, match="at least one"):
        ThresholdOverride()

    with pytest.raises(ValidationError, match="flag must be <="):
        ThresholdOverride(flag=0.8, block=0.5)

    with pytest.raises(ValidationError):
        ThresholdOverride(flag=0.01)

    with pytest.raises(ValidationError):
        ThresholdOverride(block=0.99)

    ok = ThresholdOverride(flag=0.4, block=0.75)
    assert ok.flag == 0.4
    assert ok.block == 0.75


def test_decision_question_to_wire_dict() -> None:
    noul_q = DecisionQuestion(
        key="q1",
        type="noul",
        instructions="Is it malicious?",
        noul_criteria=NoulCriteriaSpec(true_description="Yes", false_description="No"),
    )
    assert noul_q.to_wire_dict() == {
        "type": "noul",
        "instructions": "Is it malicious?",
        "criteria": {"true_description": "Yes", "false_description": "No"},
    }

    choice_q = DecisionQuestion(
        key="q2",
        type="choice",
        instructions="Pick category",
        choice_criteria={"benign": "Safe", "exploit": "Attack"},
    )
    assert choice_q.to_wire_dict()["criteria"] == {"benign": "Safe", "exploit": "Attack"}

    score_q = DecisionQuestion(
        key="q3",
        type="score",
        instructions="Rate risk",
        score_criteria=["low", "high"],
    )
    assert score_q.to_wire_dict()["criteria"] == ["low", "high"]


def test_worst_verdict_ordering() -> None:
    assert worst_verdict([]) == "allow"
    assert worst_verdict(["allow", "allow"]) == "allow"
    assert worst_verdict(["allow", "flag", "allow"]) == "flag"
    assert worst_verdict(["flag", "block", "allow"]) == "block"
