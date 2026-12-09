"""Reference adapter: the DC N-1 thermal study, run by pypowsybl.

It answers the same question as the system under test, from the same study.toml, and
returns the same StudyAnswer, so the two can be compared constraint by constraint.

What one run does:
  1. Load the case and hash it.
  2. Name every line and transformer by physical identity (bus a, bus b, circuit).
     Parallel circuits between the same two buses get circuits "1", "2", ... in a fixed order.
  3. Read each branch's permanent rating in MVA. A DC study has no reactive power, so the
     rating is used as an MW limit (loading % = |P| / rating x 100, power factor 1.0).
  4. Run every single-branch outage before the change, then after adding the new load.
  5. Keep a constraint if, after the change, loading > overload_above_pct AND it is new
     (not over the limit before) or worse by more than worse_by_pct_points
     (reference_common.attribute, shared with every reference).
  6. Outages the tool could not solve, before or after, are listed as unknown.

pypowsybl's own DC limit check ignores MVA ratings (it reported no overloads on a case that
had them, in our test). This adapter computes loading itself from the branch flows, so it
does not depend on that check.
"""

from __future__ import annotations

import math
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from assay_grid.answer import BranchKey, Outage, StudyAnswer, SystemInfo
from assay_grid.capabilities import ReferenceInfo
from assay_grid.matpower import case_hash, load_matpower, read_matpower_m
from assay_grid.reference_common import attribute, check_conversion, reference_bus
from assay_grid.study import Study
from assay_grid.study_types import get_study_type

NEW_LOAD_ID = "ASSAY_NEW_LOAD"
_LAST_NUMBER = re.compile(r"(\d+)$")


class OutOfScopeError(ValueError):
    """The reference cannot run this study type. The verdict is 'out of scope'."""

    def __init__(self, study_type: str, missing: frozenset[str]) -> None:
        self.missing = missing
        super().__init__(
            f"reference cannot run {study_type!r}: missing {sorted(missing)}"
        )


def bus_number(bus_id: str) -> int:
    """MATPOWER buses are named 'BUS-59' by pypowsybl: the number is the last digits."""
    match = _LAST_NUMBER.search(bus_id)
    if match is None:
        raise ValueError(f"cannot read a bus number from {bus_id!r}")
    return int(match.group(1))


def branch_keys(network: Any) -> dict[str, BranchKey]:
    """pypowsybl branch id -> BranchKey, for every line and two-winding transformer."""
    cols = ["bus_breaker_bus1_id", "bus_breaker_bus2_id"]
    frames = [
        network.get_lines(attributes=cols),
        network.get_2_windings_transformers(attributes=cols),
    ]
    groups: dict[tuple[int, int], list[str]] = defaultdict(list)
    for frame in frames:
        for branch_id, row in frame.iterrows():
            a, b = bus_number(row[cols[0]]), bus_number(row[cols[1]])
            groups[(min(a, b), max(a, b))].append(str(branch_id))
    keys: dict[str, BranchKey] = {}
    for (a, b), ids in groups.items():
        for i, branch_id in enumerate(sorted(ids)):
            keys[branch_id] = BranchKey(a=a, b=b, circuit=str(i + 1))
    return keys


def ratings_mva(network: Any, branch_ids: list[str]) -> dict[str, float]:
    """Permanent apparent-power rating of each branch; the lower side if they differ."""
    limits = network.get_loading_limits().reset_index()
    permanent = limits[
        (limits["type"] == "APPARENT_POWER") & (limits["acceptable_duration"] == -1)
    ]
    rating = permanent.groupby("element_id")["value"].min().to_dict()
    missing = sorted(b for b in branch_ids if not rating.get(b, 0) > 0)
    if missing:
        shown = ", ".join(missing[:5]) + (" ..." if len(missing) > 5 else "")
        raise ValueError(
            f"{len(missing)} branches have no MVA rating ({shown}); "
            "this adapter needs a rated case such as PGLib-OPF"
        )
    return {b: float(rating[b]) for b in branch_ids}


class PypowsyblDC:
    """The pypowsybl reference for study type dc_n1_thermal."""

    def __init__(self, cost_gbp_per_run: float = 0.0) -> None:
        import pypowsybl as pp

        self._pp = pp
        self._cost = cost_gbp_per_run
        self._seconds = 1.0  # replaced by the measured time after the first run

    @property
    def info(self) -> ReferenceInfo:
        return ReferenceInfo(
            name="pypowsybl-dc",
            tool="pypowsybl",
            tool_version=self._pp.__version__,
            capabilities={"dc_power_flow", "contingency_n1", "thermal_limits"},
            cost_gbp_per_run=self._cost,
            seconds_per_run=self._seconds,
        )

    def _parameters(self, study: Study, slack_bus_id: str) -> Any:
        """Every setting that changes the answer is written out, none left to defaults.
        See reference_common.py for what each balance rule means.

        The slack is the case's reference bus, named explicitly. Left to defaults,
        pypowsybl reads a slack mark the importer may or may not set, and otherwise picks
        the "most meshed" bus."""
        provider = {
            "generatorsWithZeroMwTargetAreNotStarted": "true",
            "useActiveLimits": "false",  # limits are reported, not enforced
        }
        if slack_bus_id:
            provider |= {"slackBusSelectionMode": "NAME", "slackBusesIds": slack_bus_id}
        return self._pp.loadflow.Parameters(
            dc=True,
            distributed_slack=study.rules.balance == "proportional_to_pmax",
            balance_type=self._pp.loadflow.BalanceType.PROPORTIONAL_TO_GENERATION_P_MAX,
            dc_power_factor=1.0,
            read_slack_bus=not slack_bus_id,
            provider_parameters=provider,
        )

    def _n1(
        self, network: Any, branch_ids: list[str], study: Study, slack_bus_id: str
    ) -> tuple[dict[tuple[str, str], float], set[str]]:
        """(outage id, branch id) -> |P| in MW, and the outages that did not solve."""
        sa = self._pp.security.create_analysis()
        sa.add_single_element_contingencies(branch_ids)
        sa.add_monitored_elements(branch_ids=branch_ids)
        result = sa.run_dc(
            network,
            parameters=self._pp.security.Parameters(
                load_flow_parameters=self._parameters(study, slack_bus_id)
            ),
        )
        failed = {
            cid
            for cid, r in result.post_contingency_results.items()
            if r.status.name != "CONVERGED"
        }
        flows = result.branch_results.reset_index()
        flows = flows[flows["contingency_id"] != ""]  # keep post-outage rows only
        out = {
            (str(c), str(b)): abs(float(p))
            for c, b, p in zip(
                flows["contingency_id"], flows["branch_id"], flows["p1"], strict=True
            )
            if math.isfinite(p)  # NaN: the branch is switched off or in a lost island
        }
        return out, failed

    def run(
        self, study: Study, case_path: Path, system: SystemInfo | None = None
    ) -> StudyAnswer:
        missing = self.info.missing_for(get_study_type(study.study_type).needs)
        if missing:
            raise OutOfScopeError(study.study_type, missing)
        started = time.perf_counter()
        network = load_matpower(case_path)
        mpc = read_matpower_m(case_path) if case_path.suffix == ".m" else None
        keys = branch_keys(network)
        branch_ids = sorted(keys)
        rating = ratings_mva(network, branch_ids)
        buses = network.get_bus_breaker_view_buses()

        def bus_row(number: int) -> Any:
            match = [b for b in buses.index if bus_number(str(b)) == number]
            if not match:
                raise ValueError(f"bus {number} is not in case {case_path.name}")
            return buses.loc[match[0]], match[0]

        slack_bus_id = ""
        if mpc is not None:
            check_conversion(
                mpc,
                tool="pypowsybl",
                branches=len(branch_ids),
                load_mw=float(network.get_loads()["p0"].sum()),
            )
            slack_bus_id = str(bus_row(reference_bus(mpc))[0]["bus_id"])
        new_load, new_load_bus = bus_row(study.change.bus)

        before, failed_before = self._n1(network, branch_ids, study, slack_bus_id)
        network.create_loads(
            id=NEW_LOAD_ID,
            voltage_level_id=new_load["voltage_level_id"],
            bus_id=new_load_bus,
            p0=study.change.new_load_mw,
            q0=0.0,
        )
        after, failed_after = self._n1(network, branch_ids, study, slack_bus_id)
        constraints = attribute(
            before, after, rating, keys, study.rules, failed_before | failed_after
        )
        self._seconds = max(time.perf_counter() - started, 1e-6)
        info = self.info
        return StudyAnswer(
            study_id=study.study_id,
            system=system
            or SystemInfo(name=info.name, platform=f"{info.tool} {info.tool_version}"),
            constraints=constraints,
            unknown_outages=frozenset(
                Outage(branches=frozenset({keys[o]}))
                for o in failed_before | failed_after
            ),
            extensions={
                "case_file": case_path.name,
                "case_hash": case_hash(case_path),
                "reference": info.model_dump(mode="json"),
                "rating_basis": "permanent MVA rating used as MW limit (DC, pf 1.0)",
                "balance": study.rules.balance,
                "outages_run": len(branch_ids),
                "seconds": round(self._seconds, 3),
            },
        )
