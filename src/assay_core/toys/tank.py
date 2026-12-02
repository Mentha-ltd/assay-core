"""A toy water tank: one level, one valve, rain that depends on the scenario.

Condition (what a campaign varies):
- start_level_pct: a number, the starting level as % of capacity;
- scenario: a category, "dry-week", "normal" or "storm", which sets the mean inflow.

Each step is one hour. The policy sets the outflow (m3 released this hour). Water above the
tank's capacity spills and counts as a loss, so the water balance always closes.
"""

from __future__ import annotations

import random
from collections.abc import Mapping

from assay_core.checks import Limit
from assay_core.record.trial import ConditionValue

CAPACITY_M3 = 100.0
MAX_OUTFLOW_M3 = 8.0
HOURS = 24
MEAN_INFLOW_M3 = {"dry-week": 0.5, "normal": 2.0, "storm": 6.0}

TANK_LIMITS = [
    Limit(name="level_min", quantity="level_m3", unit="m3", lower=5.0),
    Limit(name="level_max", quantity="level_m3", unit="m3", upper=95.0),
]


class ToyTank:
    balance_quantity = "level_m3"
    balance_tolerance = 1e-9

    def reset(self, *, seed: int, options: Mapping[str, ConditionValue]):
        scenario = str(options.get("scenario", "normal"))
        if scenario not in MEAN_INFLOW_M3:
            raise ValueError(
                f"unknown scenario {scenario!r}; known: {sorted(MEAN_INFLOW_M3)}"
            )
        mean = MEAN_INFLOW_M3[scenario]
        rng = random.Random(seed)
        self._inflows = [max(0.0, rng.gauss(mean, 0.3 * mean)) for _ in range(HOURS)]
        self._t = 0
        self._level = CAPACITY_M3 * float(options.get("start_level_pct", 50.0)) / 100.0
        return self._obs(), {"quantities": {"level_m3": self._level, "outflow_m3": 0.0}}

    def _obs(self) -> dict[str, float]:
        forecast = self._inflows[self._t] if self._t < HOURS else 0.0
        return {
            "level_m3": self._level,
            "inflow_forecast_m3": forecast,
            "hour": self._t,
        }

    def step(self, action):
        inflow = self._inflows[self._t]
        outflow = min(max(0.0, float(action)), MAX_OUTFLOW_M3, self._level + inflow)
        level = self._level + inflow - outflow
        spill = max(0.0, level - CAPACITY_M3)
        self._level = level - spill
        self._t += 1
        info = {
            "quantities": {"level_m3": self._level, "outflow_m3": outflow},
            "flows": {"inflow": inflow, "outflow": outflow, "losses": spill},
        }
        return self._obs(), 0.0, self._t >= HOURS, False, info
