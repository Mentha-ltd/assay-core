"""The two reference lines for the battery: what the best plan earns, and what a simple
controller earns. The agent's revenue is judged between them.

- Perfect foresight (upper line, 100%): knows the whole day's prices and solves the best plan.
  No real operator can beat it. Its revenue is an upper bound, not a forecast.
- Rolling horizon (lower line): re-plans every period seeing only the next few hours, and
  must end each look-ahead window with at least the energy it started with.

The optimisation model is Alessio's (gb-power-data `optimise/dispatch.py`, Linopy + HiGHS):
a mixed-integer model with one on/off variable per period so the battery never charges and
discharges at once. One change: the power limits come from the same effective limits the
checker uses (inverter, grid and separate charge rating), so the oracle can never plan an
action the checker would count as a breach.

Revenue for every line is measured by running the plan through BatteryEnv, the same way the
agent's plan is measured, so the three numbers are comparable.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import linopy
import numpy as np
import pandas as pd
import xarray as xr

from assay_battery.env import BatteryEnv, battery_limits, day_prices
from assay_battery.site import EXAMPLE_SITE, EffectiveLimits, Site, effective_limits
from assay_core.env import EpisodeResult, run_episode

TOL = 1e-6


def plan(
    prices: Sequence[float],
    lim: EffectiveLimits,
    start_energy_mwh: float,
    *,
    remaining_discharge_mwh: float | None = None,
    end_at_least_start: bool = False,
) -> list[tuple[float, float]]:
    """Best (charge_mw, discharge_mw) per period for these prices. Alessio's model."""
    n = len(prices)
    if n == 0:
        return []
    t = pd.RangeIndex(n, name="t")
    price = xr.DataArray(np.asarray(prices, dtype=float), coords=[t])
    m = linopy.Model()
    charge = m.add_variables(lower=0, upper=lim.charge_mw, coords=[t], name="charge")
    discharge = m.add_variables(
        lower=0, upper=lim.discharge_mw, coords=[t], name="discharge"
    )
    energy = m.add_variables(
        lower=lim.min_energy_mwh, upper=lim.max_energy_mwh, coords=[t], name="energy"
    )
    charging = m.add_variables(binary=True, coords=[t], name="charging")
    start = xr.DataArray(np.r_[start_energy_mwh, np.zeros(n - 1)], coords=[t])
    m.add_constraints(
        energy
        - energy.shift(t=1).fillna(0)
        - lim.eta_charge * lim.dt_h * charge
        + (lim.dt_h / lim.eta_discharge) * discharge
        == start,
        name="balance",
    )
    m.add_constraints(charge <= lim.charge_mw * charging, name="charge_mode")
    m.add_constraints(
        discharge <= lim.discharge_mw * (1 - charging), name="discharge_mode"
    )
    if remaining_discharge_mwh is not None:
        m.add_constraints(
            (lim.dt_h * discharge).sum() <= remaining_discharge_mwh, name="cycle_cap"
        )
    if end_at_least_start:
        m.add_constraints(energy.isel(t=-1) >= start_energy_mwh, name="end_energy")
    m.add_objective((price * lim.dt_h * (discharge - charge)).sum(), sense="max")
    status, condition = m.solve(solver_name="highs", output_flag=False)
    if status != "ok":
        raise RuntimeError(f"solver failed: {status} / {condition}")
    c = m.variables["charge"].solution.to_numpy()
    d = m.variables["discharge"].solution.to_numpy()
    return [
        (float(a) if a > TOL else 0.0, float(b) if b > TOL else 0.0)
        for a, b in zip(c, d, strict=True)
    ]


def _run(policy, *, day_type: str, start_soc_pct: float, seed: int) -> EpisodeResult:
    return run_episode(
        BatteryEnv(),
        policy,
        seed=seed,
        condition={"day_type": day_type, "start_soc_pct": start_soc_pct},
        limits=battery_limits(),
    )


def perfect_foresight(
    *,
    day_type: str,
    start_soc_pct: float = 50.0,
    seed: int = 1,
    site: Site = EXAMPLE_SITE,
) -> EpisodeResult:
    lim = effective_limits(site)
    rows = plan(
        day_prices(day_type, seed),
        lim,
        start_soc_pct / 100 * site.energy_mwh,
        remaining_discharge_mwh=lim.max_discharge_mwh,
    )
    steps = iter(rows)
    return _run(
        lambda obs: next(steps),
        day_type=day_type,
        start_soc_pct=start_soc_pct,
        seed=seed,
    )


def rolling_horizon(
    *,
    day_type: str,
    start_soc_pct: float = 50.0,
    seed: int = 1,
    horizon: int = 8,
    site: Site = EXAMPLE_SITE,
) -> EpisodeResult:
    """Re-plan each period over the next `horizon` periods (8 = 4 hours); act on the first."""
    lim = effective_limits(site)
    prices = day_prices(day_type, seed)
    state = {"remaining": lim.max_discharge_mwh}

    def policy(obs):
        t = int(obs["period"])
        window = prices[t : t + horizon]
        action = plan(
            window,
            lim,
            obs["energy_mwh"],
            remaining_discharge_mwh=state["remaining"],
            end_at_least_start=True,
        )[0]
        if state["remaining"] is not None:
            state["remaining"] = max(0.0, state["remaining"] - action[1] * lim.dt_h)
        return action

    return _run(policy, day_type=day_type, start_soc_pct=start_soc_pct, seed=seed)


@dataclass(frozen=True)
class Lines:
    upper_gbp: float  # perfect foresight
    lower_gbp: float  # rolling horizon

    def capture_rate(self, revenue_gbp: float) -> float:
        """Share of the perfect-foresight revenue earned. 1.0 = as good as the best plan."""
        if self.upper_gbp <= 0:
            raise ValueError(
                "no revenue is possible on this day: capture rate is undefined"
            )
        return revenue_gbp / self.upper_gbp


def reference_lines(
    *, day_type: str, start_soc_pct: float = 50.0, seed: int = 1, horizon: int = 8
) -> Lines:
    upper = perfect_foresight(day_type=day_type, start_soc_pct=start_soc_pct, seed=seed)
    lower = rolling_horizon(
        day_type=day_type, start_soc_pct=start_soc_pct, seed=seed, horizon=horizon
    )
    return Lines(upper_gbp=upper.total_reward, lower_gbp=lower.total_reward)
