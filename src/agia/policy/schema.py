"""Pydantic v2 schema and Decisions API limit validations for AGIA policy packs."""

from __future__ import annotations

import re

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from agia.config import DECISIONS_MAX_QUESTIONS, EnforcementMode
from agia.models import DecisionQuestion, NoulCriteriaSpec, QuestionType, ThresholdOverride

QUESTION_KEY_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
OWASP_ID_PATTERN = re.compile(r"^(?:LLM(?:0[1-9]|10)(?::2025)?|ASI(?:0[1-9]|10))$")
NOUL_MIN_THRESHOLD = 0.01
NOUL_MAX_THRESHOLD = 0.99
MIN_CHOICE_OPTIONS = 2
MAX_CHOICE_OPTIONS = 255
MAX_CHOICE_KEY_CHARS = 128
MAX_CHOICE_KEY_UTF8_BYTES = 512
MIN_SCORE_LEVELS = 2
MAX_SCORE_LEVELS = 255
DISALLOWED_POSITIONAL_CHOICE_KEYS: frozenset[str] = frozenset(
    {
        "none_of_the_above",
        "all_of_the_above",
        "above",
        "below",
    }
)


def _has_control_chars(value: str) -> bool:
    return any(ord(ch) < 32 or ord(ch) == 127 for ch in value)


class ThresholdConfig(BaseModel):
    """Flag and block decision thresholds for a check."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    flag: float = Field(default=0.5, gt=0.0, lt=1.0)
    block: float = Field(default=0.8, gt=0.0, lt=1.0)

    @model_validator(mode="after")
    def _validate_order(self) -> ThresholdConfig:
        if self.flag > self.block:
            msg = f"ThresholdConfig.flag ({self.flag}) must be <= block ({self.block})"
            raise ValueError(msg)
        return self


class CheckDefinition(BaseModel):
    """Definition of a single semantic security check evaluated by Gemini Decision 1."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    type: QuestionType
    category: str = Field(min_length=1, max_length=64)
    description: str = ""
    instructions: str = Field(min_length=1)
    true_description: str | None = None
    false_description: str | None = None
    choices: dict[str, str] | None = None
    block_choices: list[str] = Field(default_factory=list)
    flag_choices: list[str] = Field(default_factory=list)
    levels: list[str] | None = None
    thresholds: ThresholdConfig = Field(default_factory=ThresholdConfig)
    enforcement_mode: EnforcementMode | None = None
    enabled: bool = True
    tags: list[str] = Field(default_factory=list)
    owasp: list[str] = Field(default_factory=list)

    @field_validator("owasp")
    @classmethod
    def _validate_owasp(cls, value: list[str]) -> list[str]:
        seen: set[str] = set()
        for item in value:
            if not OWASP_ID_PATTERN.fullmatch(item):
                msg = f"Invalid OWASP identifier {item!r}; expected LLM01..LLM10 (optionally ':2025') or ASI01..ASI10"
                raise ValueError(msg)
            if item in seen:
                msg = f"Duplicate OWASP identifier {item!r}"
                raise ValueError(msg)
            seen.add(item)
        return value

    @field_validator("id")
    @classmethod
    def _validate_id(cls, value: str) -> str:
        if not QUESTION_KEY_PATTERN.fullmatch(value):
            msg = f"Check id {value!r} must match ^[A-Za-z0-9_-]{{1,64}}$ (Decisions API key limit)"
            raise ValueError(msg)
        return value

    def _validate_noul(self) -> None:
        if self.choices is not None or self.levels is not None:
            msg = f"Check {self.id!r} (noul) must not define 'choices' or 'levels'"
            raise ValueError(msg)
        if not (NOUL_MIN_THRESHOLD < self.thresholds.flag < NOUL_MAX_THRESHOLD):
            msg = f"Check {self.id!r} (noul) flag threshold must be strictly within (0.01, 0.99)"
            raise ValueError(msg)
        if not (NOUL_MIN_THRESHOLD < self.thresholds.block < NOUL_MAX_THRESHOLD):
            msg = f"Check {self.id!r} (noul) block threshold must be strictly within (0.01, 0.99)"
            raise ValueError(msg)

    def _validate_choice(self) -> None:
        if self.levels is not None:
            msg = f"Check {self.id!r} (choice) must not define 'levels'"
            raise ValueError(msg)
        if self.choices is None or not (MIN_CHOICE_OPTIONS <= len(self.choices) <= MAX_CHOICE_OPTIONS):
            msg = (
                f"Check {self.id!r} (choice) must define between {MIN_CHOICE_OPTIONS} and {MAX_CHOICE_OPTIONS} choices"
            )
            raise ValueError(msg)
        for key, desc in self.choices.items():
            if not key or key != key.strip() or _has_control_chars(key):
                msg = f"Choice key {key!r} in check {self.id!r} must not have leading/trailing spaces or control chars"
                raise ValueError(msg)
            if len(key) > MAX_CHOICE_KEY_CHARS or len(key.encode("utf-8")) > MAX_CHOICE_KEY_UTF8_BYTES:
                msg = f"Choice key {key!r} in check {self.id!r} exceeds 128 chars or 512 UTF-8 bytes"
                raise ValueError(msg)
            if key.lower() in DISALLOWED_POSITIONAL_CHOICE_KEYS:
                msg = (
                    f"Choice key {key!r} in check {self.id!r} is positional; "
                    "Decisions API sorts keys alphabetically, so use non-positional keys like 'benign' or 'other'"
                )
                raise ValueError(msg)
            if not desc.strip():
                msg = f"Choice description for key {key!r} in check {self.id!r} must be non-empty"
                raise ValueError(msg)
        valid_keys = set(self.choices)
        for key in (*self.block_choices, *self.flag_choices):
            if key not in valid_keys:
                msg = f"Choice verdict key {key!r} in check {self.id!r} is not present in 'choices'"
                raise ValueError(msg)

    def _validate_score(self) -> None:
        if self.choices is not None:
            msg = f"Check {self.id!r} (score) must not define 'choices'"
            raise ValueError(msg)
        if self.levels is None or not (MIN_SCORE_LEVELS <= len(self.levels) <= MAX_SCORE_LEVELS):
            msg = f"Check {self.id!r} (score) must define between {MIN_SCORE_LEVELS} and {MAX_SCORE_LEVELS} levels"
            raise ValueError(msg)
        if any(not level.strip() for level in self.levels):
            msg = f"Check {self.id!r} (score) levels must all be non-empty strings"
            raise ValueError(msg)

    @model_validator(mode="after")
    def _validate_type_specific_fields(self) -> CheckDefinition:
        if self.type == "noul":
            self._validate_noul()
        elif self.type == "choice":
            self._validate_choice()
        else:
            self._validate_score()
        return self

    def to_decision_question(self) -> DecisionQuestion:
        """Convert this check definition into a wire-ready DecisionQuestion."""
        if self.type == "noul":
            criteria = (
                NoulCriteriaSpec(
                    true_description=self.true_description,
                    false_description=self.false_description,
                )
                if (self.true_description is not None or self.false_description is not None)
                else None
            )
            return DecisionQuestion(
                key=self.id,
                type="noul",
                instructions=self.instructions,
                noul_criteria=criteria,
            )
        if self.type == "choice":
            return DecisionQuestion(
                key=self.id,
                type="choice",
                instructions=self.instructions,
                choice_criteria=dict(self.choices or {}),
            )
        return DecisionQuestion(
            key=self.id,
            type="score",
            instructions=self.instructions,
            score_criteria=list(self.levels or []),
        )


class ProfileDefinition(BaseModel):
    """Named collection of checks, optional inheritance, enforcement mode, and threshold overrides."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    description: str = ""
    extends: str | None = None
    checks: list[str] = Field(default_factory=list, max_length=DECISIONS_MAX_QUESTIONS)
    exclude_checks: list[str] = Field(default_factory=list, max_length=DECISIONS_MAX_QUESTIONS)
    enforcement_mode: EnforcementMode | None = None
    threshold_overrides: dict[str, ThresholdOverride] = Field(default_factory=dict)

    @field_validator("name", "extends")
    @classmethod
    def _validate_name(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not QUESTION_KEY_PATTERN.fullmatch(value):
            msg = f"Profile name {value!r} must match ^[A-Za-z0-9_-]{{1,64}}$"
            raise ValueError(msg)
        return value

    @field_validator("checks", "exclude_checks")
    @classmethod
    def _validate_unique_checks(cls, value: list[str]) -> list[str]:
        if len(set(value)) != len(value):
            msg = "Profile check list must not contain duplicate check IDs"
            raise ValueError(msg)
        return value

    @model_validator(mode="after")
    def _validate_checks_or_extends(self) -> ProfileDefinition:
        if self.extends is None and not self.checks:
            msg = f"Profile {self.name!r} must define at least one check or set 'extends'"
            raise ValueError(msg)
        if self.extends == self.name:
            msg = f"Profile {self.name!r} cannot extend itself"
            raise ValueError(msg)
        return self


class PolicyPack(BaseModel):
    """A YAML policy pack declaring security checks and/or named profiles."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1, max_length=64)
    version: str = Field(default="1.0.0", min_length=1, max_length=32)
    description: str = ""
    checks: list[CheckDefinition] = Field(default_factory=list, max_length=DECISIONS_MAX_QUESTIONS)
    profiles: list[ProfileDefinition] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_unique_members(self) -> PolicyPack:
        seen_checks: set[str] = set()
        for check in self.checks:
            if check.id in seen_checks:
                msg = f"Duplicate check id {check.id!r} in pack {self.name!r}"
                raise ValueError(msg)
            seen_checks.add(check.id)
        seen_profiles: set[str] = set()
        for profile in self.profiles:
            if profile.name in seen_profiles:
                msg = f"Duplicate profile name {profile.name!r} in pack {self.name!r}"
                raise ValueError(msg)
            seen_profiles.add(profile.name)
        return self
