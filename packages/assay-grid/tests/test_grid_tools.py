"""Step 12b-6: tool agreement with a second, independent reference (PYPOWER in pandapower)."""

import numpy as np
import pytest
from assay_grid import reference_common as common
from assay_grid.check import disagreements, verify
from assay_grid.cli import main
from assay_grid.matpower import read_matpower_m
from assay_grid.study import Study
from grid_examples import DATA

from assay_core.record.store import Ledger

CASE = DATA / "pglib_opf_case118_ieee.m"
MPC = read_matpower_m(CASE)


def _study(mw=200.0, balance="proportional_to_pmax", **tolerances):
    return Study(
        study_id="pglib118",
        case="pglib118",
        study_type="dc_n1_thermal",
        change={"new_load_mw": mw, "bus": 59},
        rules={"balance": balance},
        tolerances=tolerances,
    )


# --- shared rules ---------------------------------------------------------------------------


@pytest.mark.parametrize("balance", ["proportional_to_pmax", "slack_bus"])
def test_dispatch_supplies_exactly_the_demand(balance):
    p = common.dispatch(MPC, balance, 200.0)
    assert p.sum() == pytest.approx(MPC["bus"][:, common.PD].sum() + 200.0)


def test_slack_bus_rule_moves_only_the_reference_bus_generator():
    p = common.dispatch(MPC, "slack_bus", 200.0)
    moved = np.flatnonzero(~np.isclose(p, MPC["gen"][:, common.PG]))
    assert MPC["gen"][moved, common.GEN_BUS].tolist() == [69.0]


def test_generators_at_zero_stay_off():
    p = common.dispatch(MPC, "proportional_to_pmax", 200.0)
    off = MPC["gen"][:, common.PG] == 0
    assert np.all(p[off] == 0)


def test_conversion_check_names_what_was_lost():
    with pytest.raises(common.ConversionError, match="185 branches.*4000.00 MW"):
        common.check_conversion(MPC, tool="x", branches=185, load_mw=4000.0)
    common.check_conversion(MPC, tool="x", branches=186, load_mw=4242.0)


# --- the second tool -------------------------------------------------------------------------

pytest.importorskip("pandapower")
pytest.importorskip("pypowsybl")
from assay_grid.matpower import load_matpower
from assay_grid.ref_pandapower import PandapowerDC, bridges
from assay_grid.ref_pypowsybl import PypowsyblDC, branch_keys


@pytest.fixture(scope="module")
def tools():
    return PypowsyblDC(), PandapowerDC()


def test_both_tools_name_every_branch_the_same():
    from_case = set(common.branch_keys_from_case(MPC).values())
    from_pypowsybl = set(branch_keys(load_matpower(CASE)).values())
    assert from_case == from_pypowsybl


def test_nine_outages_split_ieee118():
    keys = common.branch_keys_from_case(MPC)
    split = {str(keys[r]) for r in bridges(MPC, keys)}
    assert len(split) == 9
    assert "110-111(1)" in split


@pytest.mark.parametrize("balance", ["proportional_to_pmax", "slack_bus"])
def test_tools_agree_on_every_outage_both_can_solve(tools, balance):
    first, second = (t.run(_study(balance=balance), CASE) for t in tools)
    contested, excused = disagreements(_study(balance=balance), first, second)
    assert contested == frozenset()
    assert len(excused) == 9  # the outages that split the grid: pypowsybl only
    common_keys = first.by_key().keys() & second.by_key().keys()
    gap = max(
        abs(first.by_key()[k].loading_pct - second.by_key()[k].loading_pct)
        for k in common_keys
    )
    assert gap < 0.01  # percentage points


def test_tools_still_agree_when_the_reference_bus_moves(tools, monkeypatch):
    """The slack is pinned in both tools, not left to a default."""
    from assay_grid import ref_pandapower, ref_pypowsybl

    for module in (common, ref_pandapower, ref_pypowsybl):
        monkeypatch.setattr(module, "reference_bus", lambda mpc: 10)
    study = _study(balance="slack_bus")
    first, second = (t.run(study, CASE) for t in tools)
    assert disagreements(study, first, second)[0] == frozenset()
    monkeypatch.undo()
    at_69 = tools[0].run(study, CASE)
    assert at_69.by_key().keys() != first.by_key().keys()


def test_ai_judged_only_where_tools_agree(tools):
    study = _study(balance="slack_bus")
    first = tools[0].run(study, CASE)
    excused = disagreements(study, first, tools[1].run(study, CASE))[1]
    # an "agent" that never answers for the outages only pypowsybl can solve
    agent = first.model_copy(
        update={
            "constraints": [c for c in first.constraints if c.outage not in excused]
        }
    )
    assert verify(study, agent, CASE, tools[0]).verdict == "fail"  # one tool: blamed
    two = verify(study, agent, CASE, tools[0], second_tool=tools[1])
    assert two.verdict == "pass"  # two tools: those outages are excused
    assert two.excused_outages == 9
    assert "pandapower" in two.second_reference["tool"]


def test_command_with_second_tool_seals_both_references(tmp_path, capsys):
    ref_csv, ledger = tmp_path / "ref.csv", tmp_path / "c.duckdb"
    study = tmp_path / "study.toml"
    study.write_text(
        f'study_id = "s1"\ncase = "{CASE.as_posix()}"\nstudy_type = "dc_n1_thermal"\n'
        "[change]\nnew_load_mw = 200.0\nbus = 59\n",
        encoding="utf-8",
    )
    assert main(["reference", str(study), "--out", str(ref_csv)]) == 0
    argv = ["check", str(study), "--answer", str(ref_csv), "--ledger", str(ledger)]
    assert main([*argv, "--second-tool", "pypower"]) == 0
    assert "tool agreement: 0 constraints contested and 9 outages" in (
        capsys.readouterr().out
    )
    led = Ledger(ledger)
    (trial_id,) = [
        r[0] for r in led.con.execute("SELECT trial_id FROM trials").fetchall()
    ]
    trial = led.get_trial(trial_id)
    assert "second_reference" in trial.hashes
    assert "pandapower.pypower" in trial.checker_version
    led.close()
