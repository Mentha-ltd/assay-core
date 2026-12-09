"""Rules every reference adapter shares, so two tools differ only where the tools differ.

attribute()          which constraints the new load causes (the rule in study.toml)
check_conversion()   the network a tool built must match the case file it was built from
dispatch()           who supplies each MW, written out, so no tool's hidden default decides

The balance rules, exactly (a DC study has no losses, so supply = demand):
  proportional_to_pmax  generators already producing (MW > 0 in the case) share the
                        difference between demand and the case's dispatch in proportion to
                        their maximum MW. Generators at 0 MW stay off.
  slack_bus             the case's reference bus (MATPOWER bus type 3) takes all of it.
Generator limits are not enforced: if a generator goes past its maximum, the study says so
in the answer's extensions instead of silently moving the MW elsewhere.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from assay_grid.answer import BranchKey, Constraint, Outage
from assay_grid.study import Rules

# MATPOWER column numbers (0-based)
BUS_I, BUS_TYPE, PD = 0, 1, 2
GEN_BUS, PG, GEN_STATUS, PMAX = 0, 1, 7, 8
F_BUS, T_BUS, RATE_A, BR_STATUS = 0, 1, 5, 10
REFERENCE_BUS = 3


class ConversionError(ValueError):
    """The tool's network does not match the case file: data was lost or changed."""


def reference_bus(mpc: dict[str, Any]) -> int:
    refs = mpc["bus"][mpc["bus"][:, BUS_TYPE] == REFERENCE_BUS, BUS_I]
    if len(refs) != 1:
        raise ValueError(f"case has {len(refs)} reference buses, expected 1")
    return int(refs[0])


def branch_keys_from_case(mpc: dict[str, Any]) -> dict[int, BranchKey]:
    """Case row -> BranchKey for in-service branches. Parallel circuits are numbered
    in the order they appear in the file, as pypowsybl names them."""
    seen: dict[tuple[int, int], int] = {}
    keys = {}
    for row, br in enumerate(mpc["branch"]):
        if br[BR_STATUS] <= 0:
            continue
        a, b = int(br[F_BUS]), int(br[T_BUS])
        pair = (min(a, b), max(a, b))
        seen[pair] = seen.get(pair, 0) + 1
        keys[row] = BranchKey(a=a, b=b, circuit=str(seen[pair]))
    return keys


def dispatch(mpc: dict[str, Any], balance: str, extra_load_mw: float) -> np.ndarray:
    """MW of every generator row after balancing the case's demand plus extra_load_mw."""
    gen = mpc["gen"]
    on = gen[:, GEN_STATUS] > 0
    p = np.where(on, gen[:, PG], 0.0)
    gap = mpc["bus"][:, PD].sum() + extra_load_mw - p.sum()
    if balance == "slack_bus":
        share = (gen[:, GEN_BUS] == reference_bus(mpc)) & on
        weights = share.astype(float)
    else:
        share = on & (gen[:, PG] > 0)
        weights = np.where(share, gen[:, PMAX], 0.0)
    if weights.sum() <= 0:
        raise ValueError(f"no generator can take part in balance {balance!r}")
    return p + gap * weights / weights.sum()


def check_conversion(
    mpc: dict[str, Any], *, tool: str, branches: int, load_mw: float
) -> None:
    """Raise ConversionError if the tool's network lost branches or load."""
    want_branches = int((mpc["branch"][:, BR_STATUS] > 0).sum())
    want_load = float(mpc["bus"][:, PD].sum())
    problems = []
    if branches != want_branches:
        problems.append(f"{branches} branches, the case has {want_branches}")
    if abs(load_mw - want_load) > 0.01:
        problems.append(f"{load_mw:.2f} MW of load, the case has {want_load:.2f} MW")
    if problems:
        raise ConversionError(
            f"{tool} network does not match the case: " + "; ".join(problems)
        )


def attribute(
    before: dict[tuple[str, str], float],
    after: dict[tuple[str, str], float],
    rating: dict[str, float],
    keys: dict[str, BranchKey],
    rules: Rules,
    unsolved: set[str],
) -> list[Constraint]:
    """Constraints caused by the change: loading after > limit, and new or worse by more
    than worse_by_pct_points. Flows are |MW| keyed by (outage id, monitored id)."""
    limit, worse = rules.overload_above_pct, rules.worse_by_pct_points
    out = []
    for (outage_id, branch_id), p_after in sorted(after.items()):
        if outage_id == branch_id or outage_id in unsolved:
            continue
        load_after = p_after / rating[branch_id] * 100
        load_before = before.get((outage_id, branch_id), 0.0) / rating[branch_id] * 100
        if load_after > limit and (
            load_before <= limit or load_after - load_before > worse
        ):
            out.append(
                Constraint(
                    outage=Outage(branches=frozenset({keys[outage_id]})),
                    monitored=keys[branch_id],
                    loading_pct=round(load_after, 4),
                    limit_type="active_power",
                    outage_label=outage_id,
                )
            )
    return out
