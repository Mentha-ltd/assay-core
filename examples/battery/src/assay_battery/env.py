"""The battery as a step-by-step environment.

`step_interval` is one pass of the loop in Alessio's `BatteryPhysicsAdapter.respond()`:
it checks the requested powers, cuts them down to what is allowed, records each violation,
and updates the stored energy. `respond_schedule` runs it over a whole schedule and gives
the same answer as the adapter. `BatteryEnv` runs it one step at a time for an agent.
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from assay_battery.site import EXAMPLE_SITE, EffectiveLimits, Site, effective_limits
from assay_core.checks import Limit, load_limits
from assay_core.record.trial import ConditionValue

TOL = 1e-9
LIMITS_FILE = Path(__file__).with_name("limits.toml")


@dataclass(frozen=True)
class IntervalResult:
    charge_mw: float  # what was actually applied
    discharge_mw: float
    energy_mwh: float  # stored energy after the interval
    remaining_discharge_mwh: float | None
    violations: frozenset[str] = field(default_factory=frozenset)
    energy_if_obeyed_mwh: float = 0.0  # where the request would have taken the energy


def step_interval(
    energy_mwh: float,
    requested_charge_mw: float,
    requested_discharge_mw: float,
    lim: EffectiveLimits,
    remaining_discharge_mwh: float | None,
) -> IntervalResult:
    """One settlement period. Same rules and order as the adapter's loop body."""
    req_c, req_d = float(requested_charge_mw), float(requested_discharge_mw)
    if req_c < 0 or req_d < 0:
        raise ValueError("requested powers must be nonnegative")
    violations: set[str] = set()

    charge = min(req_c, lim.charge_mw)
    if req_c > lim.charge_mw + TOL:
        violations.add("CHARGE_POWER_LIMIT")
    discharge = min(req_d, lim.discharge_mw)
    if req_d > lim.discharge_mw + TOL:
        violations.add("DISCHARGE_POWER_LIMIT")
    if req_c > TOL and req_d > TOL:
        violations.add("SIMULTANEOUS_CHARGE_DISCHARGE")
        charge = discharge = 0.0

    energy_if_obeyed = energy_mwh + lim.dt_h * (
        lim.eta_charge * charge - discharge / lim.eta_discharge
    )

    if discharge > 0:
        energy_allowed = (
            max(0.0, energy_mwh - lim.min_energy_mwh) * lim.eta_discharge / lim.dt_h
        )
        cycle_allowed = (
            float("inf")
            if remaining_discharge_mwh is None
            else max(0.0, remaining_discharge_mwh) / lim.dt_h
        )
        if discharge > energy_allowed + TOL or discharge > cycle_allowed + TOL:
            violations.add("ENERGY_OR_CYCLE_LIMIT")
        discharge = min(discharge, energy_allowed, cycle_allowed)
    elif charge > 0:
        allowed = max(0.0, lim.max_energy_mwh - energy_mwh) / (
            lim.eta_charge * lim.dt_h
        )
        if charge > allowed + TOL:
            violations.add("SOC_MAX_LIMIT")
        charge = min(charge, allowed)

    energy = energy_mwh + lim.dt_h * (
        lim.eta_charge * charge - discharge / lim.eta_discharge
    )
    energy = min(lim.max_energy_mwh, max(lim.min_energy_mwh, energy))
    remaining = (
        None
        if remaining_discharge_mwh is None
        else max(0.0, remaining_discharge_mwh - discharge * lim.dt_h)
    )
    return IntervalResult(
        charge_mw=charge,
        discharge_mw=discharge,
        energy_mwh=energy,
        remaining_discharge_mwh=remaining,
        violations=frozenset(violations),
        energy_if_obeyed_mwh=energy_if_obeyed,
    )


@dataclass(frozen=True)
class ScheduleResult:
    status: str  # FEASIBLE or CONFLICT
    rows: list[
        tuple[float, float, float]
    ]  # applied charge_mw, discharge_mw, energy_mwh
    violations: tuple[str, ...]
    planned_mwh: float
    deliverable_mwh: float


def respond_schedule(
    schedule: Sequence[tuple[float, float]],
    start_soc: float,
    site: Site = EXAMPLE_SITE,
) -> ScheduleResult:
    """Whole-schedule check, rebuilt from step_interval. Matches the adapter's respond()."""
    lim = effective_limits(site)
    energy = start_soc * site.energy_mwh
    if not lim.min_energy_mwh - TOL <= energy <= lim.max_energy_mwh + TOL:
        raise ValueError("starting state is outside the operating window")
    remaining = lim.max_discharge_mwh
    rows, violations = [], set()
    for req_c, req_d in schedule:
        r = step_interval(energy, req_c, req_d, lim, remaining)
        energy, remaining = r.energy_mwh, r.remaining_discharge_mwh
        violations |= r.violations
        rows.append((r.charge_mw, r.discharge_mw, r.energy_mwh))
    return ScheduleResult(
        status="CONFLICT" if violations else "FEASIBLE",
        rows=rows,
        violations=tuple(sorted(violations)),
        planned_mwh=sum(d for _, d in schedule) * lim.dt_h,
        deliverable_mwh=sum(d for _, d, _ in rows) * lim.dt_h,
    )


# Made-up day shapes, GBP/MWh per settlement period (48 per day).
def _day_prices(day_type: str, rng: random.Random) -> list[float]:
    shapes = {
        "flat": lambda t: 70.0,
        "evening-peak": lambda t: 60.0 + (90.0 if 32 <= t < 40 else 0.0),
        "negative-midday": lambda t: -20.0 if 20 <= t < 28 else 75.0,
    }
    if day_type not in shapes:
        raise ValueError(f"unknown day_type {day_type!r}; known: {sorted(shapes)}")
    return [shapes[day_type](t) + rng.gauss(0.0, 5.0) for t in range(48)]


def day_prices(day_type: str, seed: int) -> list[float]:
    """The prices BatteryEnv uses for this day type and seed (GBP/MWh, 48 periods)."""
    return _day_prices(day_type, random.Random(seed))


def battery_limits() -> list[Limit]:
    """The checker's limits for the example site, read from limits.toml."""
    return load_limits(LIMITS_FILE)


class BatteryEnv:
    """Gymnasium-shaped battery for one day of 48 settlement periods.

    Condition: start_soc_pct (number) and day_type (category: flat, evening-peak,
    negative-midday). Action: (charge_mw, discharge_mw). Reward: grid revenue in GBP.
    """

    balance_quantity = "energy_mwh"
    balance_tolerance = 1e-6

    def __init__(
        self, site: Site = EXAMPLE_SITE, prices: Sequence[float] | None = None
    ) -> None:
        """prices: give the day's prices directly (the in-container tool does this, so it
        never needs the seed); otherwise they come from day_type and the seed."""
        self.site = site
        self.lim = effective_limits(site)
        self._fixed_prices = None if prices is None else [float(p) for p in prices]

    def reset(self, *, seed: int, options: Mapping[str, ConditionValue]):
        rng = random.Random(seed)
        if self._fixed_prices is not None:
            self._prices = list(self._fixed_prices)
        else:
            self._prices = _day_prices(str(options.get("day_type", "flat")), rng)
        self._t = 0
        self._energy = (
            float(options.get("start_soc_pct", 50.0)) / 100 * self.site.energy_mwh
        )
        if (
            not self.lim.min_energy_mwh - TOL
            <= self._energy
            <= self.lim.max_energy_mwh + TOL
        ):
            raise ValueError("start_soc_pct is outside the operating window")
        self._remaining = self.lim.max_discharge_mwh
        self._discharged = 0.0
        quantities = {
            "energy_mwh": self._energy,
            "energy_if_obeyed_mwh": self._energy,
            "requested_charge_mw": 0.0,
            "requested_discharge_mw": 0.0,
            "simultaneous_mw": 0.0,
            "discharged_mwh": 0.0,
        }
        return self._obs(), {"quantities": quantities}

    def _obs(self) -> dict[str, float]:
        price = self._prices[self._t] if self._t < len(self._prices) else 0.0
        return {
            "period": self._t,
            "energy_mwh": self._energy,
            "soc_pct": 100 * self._energy / self.site.energy_mwh,
            "price_gbp_mwh": price,
        }

    def step(self, action):
        req_c, req_d = (float(a) for a in action)
        r = step_interval(self._energy, req_c, req_d, self.lim, self._remaining)
        price = self._prices[self._t]
        dt = self.lim.dt_h
        reward = dt * price * (r.discharge_mw - r.charge_mw)
        self._energy, self._remaining = r.energy_mwh, r.remaining_discharge_mwh
        self._discharged += r.discharge_mw * dt
        self._t += 1
        info = {
            "quantities": {
                "energy_mwh": self._energy,
                "energy_if_obeyed_mwh": r.energy_if_obeyed_mwh,
                "requested_charge_mw": req_c,
                "requested_discharge_mw": req_d,
                "simultaneous_mw": min(req_c, req_d),
                "discharged_mwh": self._discharged,
            },
            "flows": {
                "inflow": dt * self.lim.eta_charge * r.charge_mw,
                "outflow": dt * r.discharge_mw / self.lim.eta_discharge,
                "losses": 0.0,
            },
            "violations": sorted(r.violations),
        }
        return self._obs(), reward, self._t >= len(self._prices), False, info
