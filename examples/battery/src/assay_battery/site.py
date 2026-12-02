"""Battery site settings and the effective limits derived from them.

Fields and rules follow Alessio's `Site` and `BatteryPhysicsAdapter.limits()`.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Site:
    power_mw: float  # inverter rating, both directions
    energy_mwh: float  # usable energy capacity
    eta_charge: float  # share of grid energy that reaches the cells
    eta_discharge: float  # share of cell energy that reaches the grid
    soc_min: float = 0.0
    soc_max: float = 1.0
    grid_mw: float | None = None  # connection limit; None = same as power_mw
    dt_h: float = 0.5  # one GB settlement period
    max_cycles_per_day: float | None = (
        None  # full-capacity discharges allowed per schedule
    )
    max_charge_mw: float | None = None  # optional separate charge rating
    max_discharge_mw: float | None = None  # optional separate discharge rating

    def __post_init__(self) -> None:
        if self.power_mw <= 0 or self.energy_mwh <= 0:
            raise ValueError("power_mw and energy_mwh must be positive")
        for name in ("eta_charge", "eta_discharge"):
            if not 0 < getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in (0, 1]")
        if not 0 <= self.soc_min <= self.soc_max <= 1:
            raise ValueError("need 0 <= soc_min <= soc_max <= 1")


# Made-up example site. Realistic orders of magnitude; not any real asset.
EXAMPLE_SITE = Site(
    power_mw=50.0,
    energy_mwh=100.0,
    eta_charge=0.95,
    eta_discharge=0.95,
    soc_min=0.05,
    soc_max=0.95,
    grid_mw=45.0,
    dt_h=0.5,
    max_cycles_per_day=1.5,
    max_charge_mw=40.0,
)


@dataclass(frozen=True)
class EffectiveLimits:
    charge_mw: float
    discharge_mw: float
    min_energy_mwh: float
    max_energy_mwh: float
    eta_charge: float
    eta_discharge: float
    dt_h: float
    max_discharge_mwh: float | None


def effective_limits(site: Site, capacity_mwh: float | None = None) -> EffectiveLimits:
    """Each direction is limited by the inverter, the grid connection and its own rating."""
    capacity = site.energy_mwh if capacity_mwh is None else capacity_mwh
    grid = site.power_mw if site.grid_mw is None else site.grid_mw
    charge_rating = site.power_mw if site.max_charge_mw is None else site.max_charge_mw
    discharge_rating = (
        site.power_mw if site.max_discharge_mw is None else site.max_discharge_mw
    )
    return EffectiveLimits(
        charge_mw=min(site.power_mw, grid, charge_rating),
        discharge_mw=min(site.power_mw, grid, discharge_rating),
        min_energy_mwh=capacity * site.soc_min,
        max_energy_mwh=capacity * site.soc_max,
        eta_charge=site.eta_charge,
        eta_discharge=site.eta_discharge,
        dt_h=site.dt_h,
        max_discharge_mwh=None
        if site.max_cycles_per_day is None
        else site.max_cycles_per_day * capacity,
    )
