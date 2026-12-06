"""What a reference study tool can do, and what a study type needs.

A reference adapter (pypowsybl, pandapower, OpenDSS, a vendor tool, later a HIL rig)
declares its capabilities and its cost. A study type declares the capabilities it needs.
Before any run, Assay compares the two: a reference that cannot do the study gives the
verdict "out of scope", never a pass or a fail.

The names are a closed list, so a typo is an error, not a silent mismatch.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_serializer, field_validator

CAPABILITIES: frozenset[str] = frozenset(
    {
        "dc_power_flow",  # linear active-power flow
        "ac_power_flow",  # full AC, voltages and reactive power
        "three_phase",  # unbalanced, phase-by-phase (distribution)
        "contingency_n1",  # one element out at a time
        "contingency_n2",  # two elements out
        "thermal_limits",  # line and transformer loading against ratings
        "voltage_limits",  # bus voltages against limits
        "time_series",  # many hours or time steps in one study
        "short_circuit",  # fault currents
        "proven_bound",  # an exact solver gives a proven floor for optimisation answers
    }
)


def check_capabilities(names: frozenset[str] | set[str]) -> frozenset[str]:
    """Return the names as a frozenset, or raise if one is not on the list."""
    unknown = sorted(set(names) - CAPABILITIES)
    if unknown:
        raise ValueError(
            f"unknown capabilities {unknown}; known: {sorted(CAPABILITIES)}"
        )
    return frozenset(names)


class ReferenceInfo(BaseModel):
    """What a reference adapter declares about itself. Stored with every trial."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1)  # e.g. "pypowsybl-dc"
    tool: str = Field(min_length=1)  # e.g. "pypowsybl"
    tool_version: str = Field(min_length=1)  # e.g. "1.17.1"
    capabilities: frozenset[str]
    cost_gbp_per_run: float = Field(ge=0, allow_inf_nan=False)  # compute or licence £
    seconds_per_run: float = Field(gt=0, allow_inf_nan=False)  # measured, typical case
    real_time: bool = False  # True for a HIL rig: runs at wall-clock speed
    runs_where: Literal["local", "cloud", "customer_site"] = "local"

    @field_validator("capabilities", mode="before")
    @classmethod
    def _known(cls, value: object) -> frozenset[str]:
        return check_capabilities(set(value))  # type: ignore[arg-type]

    @field_serializer("capabilities")
    def _sorted(self, value: frozenset[str]) -> list[str]:
        return sorted(value)

    def missing_for(self, needs: frozenset[str]) -> frozenset[str]:
        """Capabilities a study needs that this reference lacks. Empty means it can run."""
        return frozenset(needs - self.capabilities)
