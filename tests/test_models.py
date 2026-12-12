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
        Attachment(mime_type="application/pdf", uri="  gs://bucket/doc.pdf  ")

    with pytest.raises(ValidationError, match="https://"):
        Attachment(mime_type="image/png", uri="http://example.com/a.png")

    with pytest.raises(ValidationError, match="https://"):
        Attachment(mime_type="image/png", uri="file:///etc/passwd")

    with pytest.raises(ValidationError, match="https://"):
        Attachment(mime_type="image/png", uri="https:///no-host.png")

    valid = Attachment(mime_type="image/png", uri="  https://example.com/a.png  ")
    assert valid.resolution == "low"
    assert valid.uri == "https://example.com/a.png"

    valid_b64 = Attachment(mime_type="image/png", data="  AA AA \n ")
    assert valid_b64.data == "AAAA"


def test_agia_config_from_env() -> None:
    cfg = AgiaConfig.from_env(
        {
            "AGIA_PROVIDER": "vertex",
            "AGIA_MODEL": "gemini-decision-1",
            "GOOGLE_CLOUD_PROJECT": "demo-proj",
            "GOOGLE_CLOUD_LOCATION": "europe-west4",
            "AGIA_DEFAULT_PROFILE": "strict",
            "AGIA_ENFORCEMENT_MODE": "shadow",
            "AGIA_ON_BACKEND_ERROR": "fail_open",
            "AGIA_POLICY_PATHS": "policies/a.yaml,policies/b.yaml",
            "AGIA_ENABLE_PRECHECKS": "false",
            "AGIA_ENABLE_TELEMETRY": "true",
        }
    )
    assert cfg.provider.provider == "vertex"
    assert cfg.provider.project == "demo-proj"
    assert cfg.provider.location == "europe-west4"
    assert cfg.default_profile == "strict"
    assert cfg.enforcement_mode == "shadow"
    assert cfg.on_backend_error == "fail_open"
    assert len(cfg.policy_paths) == 2
    assert cfg.enable_prechecks is False
    assert cfg.enable_telemetry is True

    with pytest.raises(ValueError, match="AGIA_PROVIDER"):
        AgiaConfig.from_env({"AGIA_PROVIDER": "invalid"})

    with pytest.raises(ValueError, match="AGIA_ENFORCEMENT_MODE"):
        AgiaConfig.from_env({"AGIA_ENFORCEMENT_MODE": "invalid"})

    with pytest.raises(ValueError, match="AGIA_ON_BACKEND_ERROR"):
        AgiaConfig.from_env({"AGIA_ON_BACKEND_ERROR": "invalid"})

    with pytest.raises(ValueError, match="Invalid boolean"):
        AgiaConfig.from_env({"AGIA_ENABLE_TELEMETRY": "maybe"})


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


def test_attachment_from_file_and_sniffing(tmp_path) -> None:
    pdf_file = tmp_path / "doc.pdf"
    pdf_file.write_bytes(b"%PDF-1.4 sample")
    att_pdf = Attachment.from_file(pdf_file, resolution="medium")
    assert att_pdf.mime_type == "application/pdf"
    assert att_pdf.resolution == "medium"
    assert att_pdf.filename == "doc.pdf"
    assert att_pdf.data is not None

    # Extensionless files rely on magic-byte sniffing across supported formats
    magic_samples = [
        ("sniff_pdf", b"%PDF-1.7 body", "application/pdf"),
        ("sniff_png", b"\x89PNG\r\n\x1a\nrest", "image/png"),
        ("sniff_jpg", b"\xff\xd8\xff\xe0rest", "image/jpeg"),
        ("sniff_gif", b"GIF89arest", "image/gif"),
        ("sniff_webp", b"RIFF\x00\x00\x00\x00WEBPrest", "image/webp"),
        ("sniff_bmp", b"BM\x1e\x00\x00\x00rest", "image/bmp"),
        ("sniff_tiff_le", b"II*\x00rest", "image/tiff"),
        ("sniff_tiff_be", b"MM\x00*rest", "image/tiff"),
    ]
    for name, payload, expected_mime in magic_samples:
        p = tmp_path / name
        p.write_bytes(payload)
        loaded = Attachment.from_file(p)
        assert loaded.mime_type == expected_mime

    empty_file = tmp_path / "empty.png"
    empty_file.write_bytes(b"")
    with pytest.raises(ValueError, match="Attachment file is empty"):
        Attachment.from_file(empty_file)

    unknown = tmp_path / "opaque_blob"
    unknown.write_bytes(b"random unknown bytes")
    with pytest.raises(ValueError, match="Could not determine MIME type"):
        Attachment.from_file(unknown)

    # Magic bytes take precedence over spoofed file extensions
    disguised_png = tmp_path / "disguised.pdf"
    disguised_png.write_bytes(b"\x89PNG\r\n\x1a\npayload")
    assert Attachment.from_file(disguised_png).mime_type == "image/png"

    disguised_pdf = tmp_path / "disguised.png"
    disguised_pdf.write_bytes(b"%PDF-1.7 payload")
    assert Attachment.from_file(disguised_pdf).mime_type == "application/pdf"

    # Non-magic file still falls back cleanly to extension MIME lookup
    svg_file = tmp_path / "diagram.svg"
    svg_file.write_bytes(b"<svg xmlns='http://www.w3.org/2000/svg'></svg>")
    assert Attachment.from_file(svg_file).mime_type == "image/svg+xml"

    explicit = Attachment.from_file(unknown, mime_type="image/png")
    assert explicit.mime_type == "image/png"

    with pytest.raises(FileNotFoundError, match="Attachment file not found"):
        Attachment.from_file(tmp_path / "missing.pdf")

    cfg = AgiaConfig.from_env(
        {
            "AGIA_SHORT_CIRCUIT_PRECHECK_BLOCK": "false",
            "AGIA_REDACT_SECRETS_BEFORE_UPSTREAM": "true",
            "AGIA_ALLOW_REMOTE_ATTACHMENT_URIS": "true",
            "AGIA_ALLOWED_ATTACHMENT_HOSTS": "cdn.example.com, assets.example.org",
        }
    )
    assert cfg.short_circuit_on_precheck_block is False
    assert cfg.redact_secrets_before_upstream is True
    assert cfg.limits.allow_remote_attachment_uris is True
    assert cfg.limits.allowed_attachment_hosts == ("cdn.example.com", "assets.example.org")


def test_version_role_normalizer_and_private_host_checks() -> None:
    from agia import _resolve_version
    from agia.models import is_private_or_metadata_hostname, normalize_message_role

    assert _resolve_version("agia") != "0.0.0+dev"
    assert _resolve_version("agia-definitely-not-installed-pkg") == "0.0.0+dev"
    assert normalize_message_role("Human") == "user"
    assert normalize_message_role("model") == "assistant"
    assert normalize_message_role("developer") == "system"
    assert normalize_message_role("function") == "tool"
    assert normalize_message_role("custom_role") == "user"

    assert is_private_or_metadata_hostname("169.254.169.254") is True
    assert is_private_or_metadata_hostname("100.100.100.200") is True
    assert is_private_or_metadata_hostname("64:ff9b::169.254.169.254") is True
    assert is_private_or_metadata_hostname("metadata.google.internal") is True
    assert is_private_or_metadata_hostname("metadata") is True
    assert is_private_or_metadata_hostname("0xa9fea9fe") is True
    assert is_private_or_metadata_hostname("0251.0376.0251.0376") is True
    assert is_private_or_metadata_hostname("169.254.43518") is True
    assert is_private_or_metadata_hostname("169.16689662") is True
    assert is_private_or_metadata_hostname("::ffff:169.254.169.254") is True
    assert is_private_or_metadata_hostname("127.0.0.1") is True
    assert is_private_or_metadata_hostname("docs.python.org") is False
    assert is_private_or_metadata_hostname("999.999.999.999") is False
    assert is_private_or_metadata_hostname("1.2.3.4.5") is False
    assert is_private_or_metadata_hostname("") is True

    # Attachment URI rejects embedded/empty credentials, backslashes, and private/metadata/CGNAT hosts
    with pytest.raises(ValueError, match="credentials"):
        Attachment(mime_type="image/png", uri="https://user:pass@cdn.example.com/a.png")
    with pytest.raises(ValueError, match="credentials"):
        Attachment(mime_type="image/png", uri="https://@cdn.example.com/a.png")
    with pytest.raises(ValueError, match="backslashes"):
        Attachment(mime_type="image/png", uri="https://169.254.169.254\\.cdn.example.com/a.png")
    with pytest.raises(ValueError, match="private"):
        Attachment(mime_type="image/png", uri="https://169.254.169.254/latest")
    with pytest.raises(ValueError, match="private"):
        Attachment(mime_type="image/png", uri="https://100.100.100.200/latest/meta-data/")
    with pytest.raises(ValueError, match="invalid hostname"):
        Attachment(mime_type="image/png", uri="https://bad_host!/a.png")
    # Public IP literal and normal FQDN pass attachment URI validation
    assert Attachment(mime_type="image/png", uri="https://8.8.8.8/a.png").uri == "https://8.8.8.8/a.png"

    # Attachment.from_data_url parses valid data URLs (including RFC 2397 params) and rejects invalid/oversized ones
    att = Attachment.from_data_url("data:image/png;base64,iVBORw0KGgo=")
    assert att is not None
    assert att.mime_type == "image/png"
    att_param = Attachment.from_data_url("data:image/png;name=shot.png;base64,iVBORw0KGgo=")
    assert att_param is not None
    assert att_param.mime_type == "image/png"
    att_upper = Attachment.from_data_url("  DATA:IMAGE/PNG;charset=utf-8;BASE64,iVBORw0KGgo=  ")
    assert att_upper is not None
    assert att_upper.mime_type == "image/png"
    assert Attachment.from_data_url("data:" + ("a" * 130) + ";base64,AAAA") is None
    assert Attachment.from_data_url("https://cdn.example.com/a.png") is None
    assert Attachment.from_data_url("data:;base64,abc") is None
    assert Attachment.from_data_url("data:notamime;base64,abc") is None

    # LimitsConfig requires non-empty normalized allowed_attachment_hosts when remote URIs are enabled
    from agia.config import LimitsConfig

    with pytest.raises(ValueError, match="allowed_attachment_hosts"):
        LimitsConfig(allow_remote_attachment_uris=True)
    with pytest.raises(ValueError, match="wildcard"):
        LimitsConfig(allow_remote_attachment_uris=True, allowed_attachment_hosts=("*.example.com",))
    norm_limits = LimitsConfig(allow_remote_attachment_uris=True, allowed_attachment_hosts=(" CDN.Example.COM. ",))
    assert norm_limits.allowed_attachment_hosts == ("cdn.example.com",)
