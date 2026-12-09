"""Second reference: the DC N-1 thermal study, run with PYPOWER, inside pandapower (BSD-3).

PYPOWER is the Python port of MATPOWER, the tool the case format comes from, so this is
MATPOWER's own DC model of the file (reactances, transformer taps, phase shifts). It shares no
code with PowSyBl, which is written in Java: two independent readings of the same case.

pandapower's newer versions need numpy < 2.5, and assay-core needs numpy >= 2.5.4, so only
pandapower's PYPOWER functions are used (pure numpy): makeBdc, makePTDF, makeLODF.

Outages use line outage distribution factors (LODF): one power flow per state instead of one
per outage. An outage that splits the grid in two (a "bridge") cannot be solved with LODF:
it is listed as unknown, so its constraints are contested, never silently clean.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from assay_grid.answer import Outage, StudyAnswer, SystemInfo
from assay_grid.capabilities import ReferenceInfo
from assay_grid.matpower import case_hash, read_matpower_m
from assay_grid.ref_pypowsybl import OutOfScopeError
from assay_grid.reference_common import (
    BUS_I,
    F_BUS,
    GEN_BUS,
    PD,
    RATE_A,
    T_BUS,
    attribute,
    branch_keys_from_case,
    check_conversion,
    dispatch,
    reference_bus,
)
from assay_grid.study import Study
from assay_grid.study_types import get_study_type


def bridges(mpc: dict[str, Any], rows: dict[int, Any]) -> set[int]:
    """Branches whose outage splits the grid in two, found from the network's shape.
    LODF cannot solve these, and near them its numbers can be huge but still finite,
    so the maths alone cannot be trusted to flag them."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    index = {int(b): i for i, b in enumerate(mpc["bus"][:, BUS_I])}
    ends = [
        (index[int(mpc["branch"][r, F_BUS])], index[int(mpc["branch"][r, T_BUS])])
        for r in rows
    ]
    n = len(index)
    out = set()
    for skip, row in enumerate(rows):
        edges = [e for i, e in enumerate(ends) if i != skip]
        a = [e[0] for e in edges]
        b = [e[1] for e in edges]
        graph = coo_matrix((np.ones(len(edges)), (a, b)), shape=(n, n))
        if connected_components(graph, directed=False)[0] > 1:
            out.add(row)
    return out


class PandapowerDC:
    """The PYPOWER (pandapower) reference for study type dc_n1_thermal."""

    def __init__(self, cost_gbp_per_run: float = 0.0) -> None:
        import pandapower

        self._version = pandapower.__version__
        self._cost = cost_gbp_per_run
        self._seconds = 1.0

    @property
    def info(self) -> ReferenceInfo:
        return ReferenceInfo(
            name="pypower-dc",
            tool="pandapower.pypower",
            tool_version=self._version,
            capabilities={"dc_power_flow", "contingency_n1", "thermal_limits"},
            cost_gbp_per_run=self._cost,
            seconds_per_run=self._seconds,
        )

    @staticmethod
    def _model(mpc: dict[str, Any]) -> tuple[Any, ...]:
        """Number buses 0..n-1 as PYPOWER needs, and build the DC matrices."""
        from pandapower.pypower import idx_brch, idx_bus
        from pandapower.pypower.makeBdc import makeBdc
        from pandapower.pypower.makeLODF import makeLODF
        from pandapower.pypower.makePTDF import makePTDF

        index = {int(b): i for i, b in enumerate(mpc["bus"][:, BUS_I])}
        bus = np.zeros((len(index), idx_bus.bus_cols))
        bus[:, : mpc["bus"].shape[1]] = mpc["bus"]
        bus[:, BUS_I] = np.arange(len(index))
        branch = np.zeros((len(mpc["branch"]), idx_brch.branch_cols))
        branch[:, : mpc["branch"].shape[1]] = mpc["branch"]
        branch[:, F_BUS] = [index[int(b)] for b in mpc["branch"][:, F_BUS]]
        branch[:, T_BUS] = [index[int(b)] for b in mpc["branch"][:, T_BUS]]
        ref = index[reference_bus(mpc)]
        bbus, bf, pbusinj, pfinj, *_ = makeBdc(bus, branch)
        ptdf = makePTDF(mpc["baseMVA"], bus, branch, slack=ref)
        with np.errstate(divide="ignore", invalid="ignore"):
            lodf = makeLODF(branch, ptdf)
        return index, ref, bbus, bf, pbusinj, pfinj, lodf

    def _flows(
        self, mpc: dict[str, Any], model: tuple[Any, ...], study: Study, extra_mw: float
    ) -> tuple[dict[tuple[str, str], float], set[str]]:
        from scipy.sparse.linalg import spsolve

        index, ref, bbus, bf, pbusinj, pfinj, lodf = model
        base = mpc["baseMVA"]
        p_mw = -mpc["bus"][:, PD].astype(float)
        np.add.at(
            p_mw,
            [index[int(b)] for b in mpc["gen"][:, GEN_BUS]],
            dispatch(mpc, study.rules.balance, extra_mw),
        )
        p_mw[index[study.change.bus]] -= extra_mw
        p = p_mw / base - pbusinj
        keep = np.array([i for i in range(len(p)) if i != ref])
        theta = np.zeros(len(p))
        theta[keep] = spsolve(bbus[keep][:, keep].tocsc(), p[keep])
        flow = (bf @ theta + pfinj) * base  # MW at the from end of every branch

        rows = branch_keys_from_case(mpc)
        name = {r: f"BR-{r}" for r in rows}
        unsolved = {name[r] for r in bridges(mpc, rows)}
        unsolved |= {name[r] for r in rows if not np.all(np.isfinite(lodf[:, r]))}
        out = {}
        for k in rows:
            if name[k] in unsolved:
                continue
            post = flow + lodf[:, k] * flow[k]
            for m in rows:
                if m != k:
                    out[(name[k], name[m])] = abs(float(post[m]))
        return out, unsolved

    def run(
        self, study: Study, case_path: Path, system: SystemInfo | None = None
    ) -> StudyAnswer:
        missing = self.info.missing_for(get_study_type(study.study_type).needs)
        if missing:
            raise OutOfScopeError(study.study_type, missing)
        started = time.perf_counter()
        mpc = read_matpower_m(case_path)
        if study.change.bus not in set(mpc["bus"][:, BUS_I].astype(int)):
            raise ValueError(f"bus {study.change.bus} is not in case {case_path.name}")
        rows = branch_keys_from_case(mpc)
        model = self._model(mpc)
        check_conversion(
            mpc,
            tool="pypower",
            branches=int((abs(model[3]).sum(axis=1) > 0).sum()),  # rows of Bf in use
            load_mw=float(mpc["bus"][:, PD].sum()),
        )
        keys = {f"BR-{r}": k for r, k in rows.items()}
        rating = {f"BR-{r}": float(mpc["branch"][r, RATE_A]) for r in rows}
        no_rating = sorted(b for b, v in rating.items() if v <= 0)
        if no_rating:
            raise ValueError(f"{len(no_rating)} branches have no MVA rating")

        before, unsolved_before = self._flows(mpc, model, study, 0.0)
        after, unsolved_after = self._flows(mpc, model, study, study.change.new_load_mw)
        unsolved = unsolved_before | unsolved_after
        constraints = attribute(before, after, rating, keys, study.rules, unsolved)

        self._seconds = max(time.perf_counter() - started, 1e-6)
        info = self.info
        return StudyAnswer(
            study_id=study.study_id,
            system=system
            or SystemInfo(name=info.name, platform=f"{info.tool} {info.tool_version}"),
            constraints=constraints,
            unknown_outages=frozenset(
                Outage(branches=frozenset({keys[o]})) for o in unsolved
            ),
            extensions={
                "case_file": case_path.name,
                "case_hash": case_hash(case_path),
                "reference": info.model_dump(mode="json"),
                "rating_basis": "permanent MVA rating used as MW limit (DC, pf 1.0)",
                "balance": study.rules.balance,
                "outages_run": len(rows),
                "seconds": round(self._seconds, 3),
            },
        )
