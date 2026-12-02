"""Trial records: one row per trial of an agent on an environment, plus one row per item checked.

Domain-agnostic. A battery, a grid or a water tank all write the same row; only the
condition values, the item names and the version tags differ.

A Trial holds what Assay needs later:
- which agent and setup ran (model, agent harness, environment, checker versions);
- under which condition (numbers and categories), drawn how (sampler, proposal, weight);
- with which seeds, so a trial can be paired with another trial on the same disturbance;
- why it ran (search, confirm or estimate: only confirm and estimate trials feed rates);
- what happened (passed or not, smallest margin to a limit, severity);
- what it cost (tokens, seconds, money with its currency).
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StrictFloat,
    StrictInt,
    StrictStr,
    model_validator,
)

ConditionValue = (
    StrictFloat | StrictInt | StrictStr
)  # a number or a category, never a bool


def _now() -> datetime:
    return datetime.now(UTC)


class Trial(BaseModel):
    """One run of one agent setup on one condition."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    trial_id: str
    campaign_id: str
    purpose: Literal["search", "confirm", "estimate"]

    model_version: str
    harness_version: str
    environment_version: str
    checker_version: str

    condition: dict[str, ConditionValue]
    env_seed: int
    agent_seed: int | None = None  # many model APIs have no seed: then None
    sampler: Literal["fixed", "random", "guided", "importance"]
    proposal_id: str | None = None  # which proposal distribution drew the condition
    weight: float = Field(
        default=1.0, gt=0
    )  # p(x) / q(x); 1.0 when drawn as in real use

    passed: bool
    margin: float | None = None  # smallest margin to any limit; negative = limit broken
    severity: float | None = None
    first_unrecovered_step: int | None = None
    cause: str | None = None  # e.g. "timeout", "runaway_output"; several joined by ";"

    tokens: int | None = Field(default=None, ge=0)
    seconds: float | None = Field(default=None, ge=0)
    cost: float | None = Field(default=None, ge=0)
    currency: str | None = Field(
        default=None, pattern=r"^[A-Z]{3}$"
    )  # e.g. GBP, EUR, USD

    recorded_at: AwareDatetime = Field(default_factory=_now)

    @model_validator(mode="after")
    def _check(self) -> Trial:
        if self.cost is not None and self.currency is None:
            raise ValueError("cost needs a currency code, e.g. GBP")
        if self.sampler == "importance" and self.proposal_id is None:
            raise ValueError("an importance-sampled trial needs its proposal_id")
        return self


class TrialItem(BaseModel):
    """One checked item of a trial: a limit, a planted problem, a rubric line."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    item_id: str
    passed: bool
    margin: float | None = None
