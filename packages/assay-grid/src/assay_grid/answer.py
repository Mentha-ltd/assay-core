"""The answer to a thermal contingency study, in Assay's own small model.

A constraint is one pair: (outage, monitored line), plus the loading in % of the rating.
Two answers are compared constraint by constraint, so the identity of a line must not
depend on the tool that wrote it:

    BranchKey(59, 61, "1")  ==  BranchKey(61, 59, "1")      # same line, either direction

A distribution line may carry only some phases. Then the phases are part of its identity:

    BranchKey(a=671, b=684, circuit="1", phases="CA")  ->  phases "AC"
    phases=None means "not phase-resolved" (transmission, positive sequence).

Field names follow PowSyBl's limit-violation table where they overlap, so a reference
result from PowSyBl and an answer from another tool line up directly.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_serializer,
    field_validator,
    model_validator,
)

PHASE_LETTERS = "ABCN"


class BranchKey(BaseModel):
    """A line or transformer: two bus numbers, circuit id, and phases if phase-resolved.

    Bus order and phase order do not matter.
    """

    model_config = ConfigDict(frozen=True)

    a: int = Field(ge=0)
    b: int = Field(ge=0)
    circuit: str = "1"
    phases: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _order(cls, data: Any) -> Any:
        if isinstance(data, dict) and "a" in data and "b" in data:
            a, b = int(data["a"]), int(data["b"])
            data = {**data, "a": min(a, b), "b": max(a, b)}
        return data

    @field_validator("circuit", mode="before")
    @classmethod
    def _circuit(cls, value: Any) -> str:
        text = str(value).strip().upper()
        if not text:
            raise ValueError("circuit id is empty")
        return text

    @field_validator("phases", mode="before")
    @classmethod
    def _phases(cls, value: Any) -> str | None:
        if value is None:
            return None
        letters = str(value).strip().upper().replace(".", "").replace(",", "")
        if not letters:
            raise ValueError(
                "phases is empty: use None for a branch that is not phase-resolved"
            )
        bad = sorted(set(letters) - set(PHASE_LETTERS))
        if bad:
            raise ValueError(f"unknown phase letters {bad}: use A, B, C, N")
        if len(set(letters)) != len(letters):
            raise ValueError(f"phase listed twice in {value!r}")
        return "".join(p for p in PHASE_LETTERS if p in letters)

    @model_validator(mode="after")
    def _not_a_loop(self) -> BranchKey:
        if self.a == self.b:
            raise ValueError(f"a branch joins two different buses, got {self.a} twice")
        return self

    def __str__(self) -> str:
        text = f"{self.a}-{self.b}({self.circuit})"
        return text if self.phases is None else f"{text}[{self.phases}]"


class Outage(BaseModel):
    """The elements switched off. One element for N-1; more for N-2 and other outages."""

    model_config = ConfigDict(frozen=True)

    branches: frozenset[BranchKey] = Field(min_length=1)

    @field_serializer("branches")
    def _sorted(self, branches: frozenset[BranchKey]) -> list[BranchKey]:
        return sorted(branches, key=str)  # same JSON, so same hash, on every run

    def __str__(self) -> str:
        return " + ".join(sorted(str(b) for b in self.branches))


class Constraint(BaseModel):
    """One overloaded line under one outage."""

    model_config = ConfigDict(frozen=True)

    outage: Outage
    monitored: BranchKey
    loading_pct: float = Field(ge=0, allow_inf_nan=False)
    limit_type: Literal["current", "active_power", "apparent_power"] | None = None
    outage_label: str | None = None  # the tool's own name for the outage; not compared

    @property
    def key(self) -> tuple[Outage, BranchKey]:
        return (self.outage, self.monitored)


class SystemInfo(BaseModel):
    """Who produced the answer. Stored with every trial, so results can be grouped later."""

    name: str = Field(min_length=1)
    model: str | None = None  # a language model, if any
    harness: str | None = None
    platform: str | None = None  # the study tool or platform, with its version
    version: str | None = None


class StudyAnswer(BaseModel):
    study_id: str = Field(min_length=1)
    system: SystemInfo
    constraints: list[Constraint]
    # outages the tool could not solve: their result is unknown, which is not the same
    # as "no constraints". The check gives them "reference failed" or "no answer", never pass.
    unknown_outages: frozenset[Outage] = frozenset()
    extensions: dict[str, Any] = Field(
        default_factory=dict
    )  # Assay-only data, e.g. a portfolio

    @field_serializer("unknown_outages")
    def _sorted_outages(self, outages: frozenset[Outage]) -> list[Outage]:
        return sorted(outages, key=str)

    @model_validator(mode="after")
    def _each_constraint_once(self) -> StudyAnswer:
        seen: set[tuple[Outage, BranchKey]] = set()
        for c in self.constraints:
            if c.key in seen:
                raise ValueError(
                    f"constraint listed twice: {c.monitored} under outage {c.outage}"
                )
            seen.add(c.key)
            if c.outage in self.unknown_outages:
                raise ValueError(
                    f"outage {c.outage} is listed as unsolved and also has a constraint"
                )
        return self

    def by_key(self) -> dict[tuple[Outage, BranchKey], Constraint]:
        return {c.key: c for c in self.constraints}
