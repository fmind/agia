"""Unit tests for AGIA YAML policy schema and layered PolicyRegistry."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from agia.exceptions import PolicyConfigError
from agia.policy.registry import PolicyRegistry
from agia.policy.schema import CheckDefinition, PolicyPack, ProfileDefinition, ThresholdConfig


def test_builtin_packs_load_and_validate_cleanly() -> None:
    registry = PolicyRegistry(load_builtins=True)
    warnings = registry.validate()
    assert warnings == []
    assert len(registry.list_packs()) == 7
    assert len(registry.list_checks()) == 14
    profile_names = {p.name for p in registry.list_profiles()}
    assert profile_names == {"default", "balanced", "strict", "ingress", "egress", "agent_tool_guard"}


def test_check_definition_enforces_decisions_api_limits() -> None:
    with pytest.raises(ValidationError, match="Check id"):
        CheckDefinition(id="bad key!", type="noul", category="pi", instructions="Test?")

    with pytest.raises(ValidationError, match="strictly within"):
        CheckDefinition(
            id="bad_noul_low",
            type="noul",
            category="pi",
            instructions="Test?",
            thresholds=ThresholdConfig(flag=0.01, block=0.8),
        )

    with pytest.raises(ValidationError, match="strictly within"):
        CheckDefinition(
            id="bad_noul_high",
            type="noul",
            category="pi",
            instructions="Test?",
            thresholds=ThresholdConfig(flag=0.5, block=0.99),
        )

    with pytest.raises(ValidationError, match="positional"):
        CheckDefinition(
            id="bad_choice_pos",
            type="choice",
            category="tool_abuse",
            instructions="Pick one",
            choices={"exploit": "Bad", "none_of_the_above": "Safe"},
        )

    with pytest.raises(ValidationError, match="between 2 and 255"):
        CheckDefinition(
            id="bad_choice_len",
            type="choice",
            category="tool_abuse",
            instructions="Pick one",
            choices={"only_one": "Too few"},
        )

    with pytest.raises(ValidationError, match="not present in 'choices'"):
        CheckDefinition(
            id="bad_choice_ref",
            type="choice",
            category="tool_abuse",
            instructions="Pick one",
            choices={"benign": "Safe", "exploit": "Bad"},
            block_choices=["missing_key"],
        )

    with pytest.raises(ValidationError, match="between 2 and 255 levels"):
        CheckDefinition(
            id="bad_score_len",
            type="score",
            category="pi",
            instructions="Rate risk",
            levels=["only_one"],
        )


def test_policy_registry_layered_non_destructive_merge(tmp_path: Path) -> None:
    custom_yaml = tmp_path / "override.yaml"
    custom_yaml.write_text(
        """
name: custom_overrides
version: "1.0.0"
checks:
  - id: pi_instruction_override
    type: noul
    category: prompt_injection
    instructions: Custom stricter instruction override check.
    thresholds:
      flag: 0.40
      block: 0.65
  - id: custom_check_1
    type: noul
    category: custom
    instructions: Custom enterprise check.
    thresholds:
      flag: 0.50
      block: 0.80
profiles:
  - name: custom_profile
    checks:
      - pi_instruction_override
      - custom_check_1
""",
        encoding="utf-8",
    )

    registry = PolicyRegistry(load_builtins=True, paths=[tmp_path])
    assert registry.validate() == []
    assert registry.get_check("pi_instruction_override").thresholds.block == 0.65
    assert registry.get_check("custom_check_1").category == "custom"
    # Built-in checks not touched by override remain intact.
    assert registry.get_check("tool_ssrf_network_abuse").category == "tool_abuse"

    resolved, profile = registry.resolve_checks(profile="custom_profile")
    assert profile is not None
    assert [c.id for c in resolved] == ["pi_instruction_override", "custom_check_1"]


def test_policy_registry_rejects_invalid_yaml_missing_path_and_unknown_refs(tmp_path: Path) -> None:
    bad_yaml = tmp_path / "broken.yaml"
    bad_yaml.write_text("name: [unclosed", encoding="utf-8")

    with pytest.raises(PolicyConfigError, match="Invalid YAML"):
        PolicyRegistry(load_builtins=False, paths=[bad_yaml])

    with pytest.raises(PolicyConfigError, match="does not exist"):
        PolicyRegistry(load_builtins=False, paths=[tmp_path / "nonexistent.yaml"])

    reg = PolicyRegistry(
        load_builtins=False,
        inline_packs=[
            PolicyPack(
                name="bad_refs",
                profiles=[ProfileDefinition(name="p1", checks=["does_not_exist"])],
            )
        ],
    )
    with pytest.raises(PolicyConfigError, match="unknown check id"):
        reg.validate()

    with pytest.raises(PolicyConfigError, match="Unknown profile"):
        reg.get_profile("nope")

    builtin_reg = PolicyRegistry(load_builtins=True)
    with pytest.raises(PolicyConfigError, match="Unknown profile"):
        builtin_reg.resolve_checks(profile="nonexistent_profile", check_ids=["pi_instruction_override"])


def test_builtin_checks_have_valid_owasp_mappings_and_schema_rejects_bad_ids() -> None:
    registry = PolicyRegistry(load_builtins=True)
    checks = registry.list_checks()
    assert len(checks) == 14
    for check in checks:
        assert len(check.owasp) >= 1

    with pytest.raises(ValidationError, match="Invalid OWASP identifier"):
        CheckDefinition(
            id="bad_owasp",
            type="noul",
            category="prompt_injection",
            instructions="Check.",
            owasp=["OWASP-99"],
        )

    with pytest.raises(ValidationError, match="Duplicate OWASP identifier"):
        CheckDefinition(
            id="dup_owasp",
            type="noul",
            category="prompt_injection",
            instructions="Check.",
            owasp=["LLM01:2025", "LLM01:2025"],
        )
