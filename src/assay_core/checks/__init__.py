"""Checker kit: generic limit checks that any environment's checker can call.

Domain-agnostic. A battery's state-of-charge limit, a grid line's loading limit and a tank's
level limit are all a Limit: a named quantity, a unit, and a lower and/or upper bound.

Margin to a limit = how far the value is inside it, in the limit's own unit.
Positive: inside. Zero: on the edge. Negative: broken, by that much.

The overall margin of a check compares limits in different units (MW, MWh, %), so each
item's margin is first divided by its limit's `scale` (the size that counts as "the whole
limit", e.g. 40 MW for a 40 MW charge limit). With the default scale of 1 the overall margin
stays in the limit's own unit. A rule such as "never charge and discharge together" has no
useful distance: set in_margin = false, and it counts only as pass or fail.

The kit returns TrialItem rows, so its output goes straight into the sealed record.
"""

from __future__ import annotations

import math
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator

from assay_core.record.trial import TrialItem

TOL = (
    1e-9  # rounding slack, in the limit's unit: -1e-14 MWh is on the edge, not a breach
)


class Limit(BaseModel):
    """One physical limit, read from the case's config file."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    quantity: str  # the key of the value in the environment's state, e.g. "energy_mwh"
    unit: str
    lower: float | None = None
    upper: float | None = None
    scale: float = Field(default=1.0, gt=0)  # overall margin = item margin / scale
    in_margin: bool = (
        True  # false for pass/fail rules that sit on their edge when obeyed
    )

    @model_validator(mode="after")
    def _check(self) -> Limit:
        if self.lower is None and self.upper is None:
            raise ValueError(f"limit {self.name}: needs a lower or an upper bound")
        if (
            self.lower is not None
            and self.upper is not None
            and self.lower > self.upper
        ):
            raise ValueError(f"limit {self.name}: lower is above upper")
        return self

    def margin(self, value: float) -> float:
        """Distance inside the nearest bound; negative when the bound is broken."""
        sides = []
        if self.lower is not None:
            sides.append(value - self.lower)
        if self.upper is not None:
            sides.append(self.upper - value)
        return min(sides)


@dataclass(frozen=True)
class CheckResult:
    items: list[TrialItem]
    passed: bool
    margin: (
        float | None
    )  # the smallest margin over all limits (and steps, for a series)
    worst_limit: str | None
    first_breach_step: int | None = None
    notes: list[str] = field(default_factory=list)


def _summarise(
    items: list[TrialItem],
    limits: Sequence[Limit],
    first_breach_step: int | None = None,
) -> CheckResult:
    by_name = {lim.name: lim for lim in limits}
    scored = [
        (i.margin / by_name[i.item_id].scale, i)
        for i in items
        if i.margin is not None and by_name[i.item_id].in_margin
    ]
    unmeasured = [i.item_id for i in items if i.margin is None]
    broken_rules = [
        i.item_id for i in items if not i.passed and not by_name[i.item_id].in_margin
    ]
    if scored:
        margin, worst_item = min(scored, key=lambda pair: pair[0])
        worst = worst_item.item_id
    else:
        margin, worst = None, None
    if (unmeasured or broken_rules) and (margin is None or margin >= -TOL):
        worst = (unmeasured + broken_rules)[0]
    return CheckResult(
        items=items,
        passed=all(i.passed for i in items),
        margin=margin,
        worst_limit=worst,
        first_breach_step=first_breach_step,
        notes=[f"{name}: quantity not measured" for name in unmeasured],
    )


def check_values(values: Mapping[str, float], limits: Sequence[Limit]) -> CheckResult:
    """Check one state (one moment) against every limit. A missing quantity fails its limit."""
    items = []
    for lim in limits:
        value = values.get(lim.quantity)
        if value is None or not math.isfinite(value):
            items.append(TrialItem(item_id=lim.name, passed=False, margin=None))
            continue
        m = lim.margin(float(value))
        items.append(TrialItem(item_id=lim.name, passed=m >= -TOL, margin=m))
    return _summarise(items, limits)


def check_series(
    series: Mapping[str, Sequence[float]], limits: Sequence[Limit]
) -> CheckResult:
    """Check every step of a run. Each limit keeps its worst margin over the run;
    first_breach_step is the first step where any limit was broken."""
    lengths = {len(v) for v in series.values()}
    if len(lengths) > 1:
        raise ValueError("every quantity in the series needs the same number of steps")
    steps = lengths.pop() if lengths else 0
    worst: dict[str, float | None] = {}
    first_breach: int | None = None
    for t in range(steps):
        state = {q: float(v[t]) for q, v in series.items()}
        result = check_values(state, limits)
        if not result.passed and first_breach is None:
            first_breach = t
        for item in result.items:
            old = worst.get(item.item_id, math.inf)
            if item.margin is None or old is None:
                worst[item.item_id] = None
            else:
                worst[item.item_id] = min(old, item.margin)
    items = [
        TrialItem(
            item_id=lim.name,
            passed=worst.get(lim.name) is not None and worst[lim.name] >= -TOL,
            margin=worst.get(lim.name),
        )
        for lim in limits
    ]
    return _summarise(items, limits, first_breach)


def check_balance(
    *,
    name: str,
    start: float,
    end: float,
    inflow: float,
    outflow: float,
    losses: float,
    tolerance: float,
) -> TrialItem:
    """Conservation check: change in stored amount = inflow - outflow - losses.

    Catches a simulator bug that creates or destroys energy (or water, or mass).
    Margin = tolerance minus the size of the imbalance, in the stored quantity's unit."""
    imbalance = (end - start) - (inflow - outflow - losses)
    margin = tolerance - abs(imbalance)
    return TrialItem(item_id=name, passed=margin >= 0, margin=margin)


def load_limits(path: str | Path) -> list[Limit]:
    """Read limits from a TOML file: one [[limit]] table per limit."""
    data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    return [Limit(**entry) for entry in data.get("limit", [])]


__all__ = [
    "CheckResult",
    "Limit",
    "check_balance",
    "check_series",
    "check_values",
    "load_limits",
]
