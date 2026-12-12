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
    assert profile_names == {"default", "strict", "ingress", "egress", "agent_tool_guard"}
    assert len(registry.policy_digest()) == 16
    first_digest = registry.policy_digest()
    assert registry.policy_digest() == first_digest
    registry.register_check(
        CheckDefinition(id="cache_bust_check", type="noul", category="custom", instructions="Check cache.")
    )
    assert registry.policy_digest() != first_digest
    strict_checks, _ = registry.resolve_checks(profile="strict")
    assert len(strict_checks) == 14
    # Mutating a parent profile invalidates cached resolved child profiles
    registry.register_profile(ProfileDefinition(name="child_cache", extends="default"))
    assert "cache_bust_check" not in registry.get_profile("child_cache").checks
    updated_parent = registry.get_profile("default").model_copy(
        update={"checks": [*registry.get_profile("default").checks, "cache_bust_check"]}
    )
    registry.register_profile(updated_parent)
    assert "cache_bust_check" in registry.get_profile("child_cache").checks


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


def test_profile_inheritance_exclusions_cycles_and_disabled_checks() -> None:
    base_reg = PolicyRegistry(
        load_builtins=True,
        inline_packs=[
            PolicyPack(
                name="ext_test",
                checks=[
                    CheckDefinition(
                        id="disabled_check",
                        type="noul",
                        category="custom",
                        instructions="Disabled check.",
                        enabled=False,
                    )
                ],
                profiles=[
                    ProfileDefinition(
                        name="corp_ingress",
                        extends="ingress",
                        exclude_checks=["ipi_multimodal_injection"],
                        checks=["secret_credential_exposure"],
                    )
                ],
            )
        ],
    )
    assert base_reg.validate() == []
    # get_profile returns inheritance-resolved profiles (strict has all 14 checks)
    assert len(base_reg.get_profile("strict").checks) == 14
    resolved, _ = base_reg.resolve_checks(profile="corp_ingress")
    ids = [c.id for c in resolved]
    assert "ipi_multimodal_injection" not in ids
    assert "secret_credential_exposure" in ids
    assert "pi_instruction_override" in ids

    # Partial child threshold override preserves parent's other threshold field instead of clobbering
    from agia.models import ThresholdOverride

    partial_reg = PolicyRegistry(
        load_builtins=True,
        inline_packs=[
            PolicyPack(
                name="partial_ov",
                profiles=[
                    ProfileDefinition(
                        name="strict_child",
                        extends="strict",
                        threshold_overrides={"pi_instruction_override": ThresholdOverride(flag=0.14)},
                    )
                ],
            )
        ],
    )
    child_ov = partial_reg.get_profile("strict_child").threshold_overrides["pi_instruction_override"]
    assert child_ov.flag == 0.14
    assert child_ov.block == 0.30

    # Merged threshold_override with flag > block and zero-check exclusions raise PolicyConfigError
    bad_ov_reg = PolicyRegistry(
        load_builtins=True,
        inline_packs=[
            PolicyPack(
                name="bad_ov",
                profiles=[
                    ProfileDefinition(
                        name="strict_inverted",
                        extends="strict",
                        threshold_overrides={"pi_instruction_override": ThresholdOverride(flag=0.45)},
                    )
                ],
            )
        ],
    )
    with pytest.raises(PolicyConfigError, match="flag"):
        bad_ov_reg.validate()

    empty_after_excl = PolicyRegistry(
        load_builtins=True,
        inline_packs=[
            PolicyPack(
                name="all_excluded",
                profiles=[
                    ProfileDefinition(
                        name="empty_egress",
                        extends="egress",
                        exclude_checks=[
                            "secret_credential_exposure",
                            "secret_internal_infra_leak",
                            "exfil_data_leak_attempt",
                            "ipi_embedded_directive",
                        ],
                    )
                ],
            )
        ],
    )
    with pytest.raises(PolicyConfigError, match="zero checks"):
        empty_after_excl.validate()

    with pytest.raises(PolicyConfigError, match="disabled check"):
        base_reg.resolve_checks(check_ids=["disabled_check"])

    cyc_reg = PolicyRegistry(
        load_builtins=False,
        inline_packs=[
            PolicyPack(
                name="cycles",
                profiles=[
                    ProfileDefinition(name="p_a", extends="p_b"),
                    ProfileDefinition(name="p_b", extends="p_a"),
                ],
            )
        ],
    )
    with pytest.raises(PolicyConfigError, match="cycle"):
        cyc_reg.validate()

    # Schema rejects empty profile without extends, self-extends, and missing parent profile
    with pytest.raises(ValueError, match="must define at least one check"):
        ProfileDefinition(name="empty_prof")
    with pytest.raises(ValueError, match="cannot extend itself"):
        ProfileDefinition(name="self_prof", extends="self_prof")

    missing_parent = PolicyRegistry(
        load_builtins=False,
        inline_packs=[PolicyPack(name="bad_parent", profiles=[ProfileDefinition(name="p1", extends="ghost")])],
    )
    with pytest.raises(PolicyConfigError, match="Unknown profile"):
        missing_parent.validate()
