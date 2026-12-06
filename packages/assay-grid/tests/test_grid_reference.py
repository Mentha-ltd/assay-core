"""Step 12b-2: the pypowsybl DC reference on PGLib-OPF IEEE 118 (CC BY 4.0, PGLib v23.07)."""

import pytest
from assay_grid.matpower import CaseFileError, case_hash, read_matpower_m
from assay_grid.study import Study
from grid_examples import DATA

pytest.importorskip("pypowsybl")
from assay_grid.matpower import load_matpower
from assay_grid.ref_pypowsybl import (
    OutOfScopeError,
    PypowsyblDC,
    branch_keys,
)

CASE = DATA / "pglib_opf_case118_ieee.m"


def _study(mw: float, bus: int = 59, **rules) -> Study:
    return Study(
        study_id=f"pglib118-{mw}mw-bus{bus}",
        case="pglib118",
        study_type="dc_n1_thermal",
        change={"new_load_mw": mw, "bus": bus},
        rules=rules,
    )


@pytest.fixture(scope="module")
def ref():
    return PypowsyblDC()


@pytest.fixture(scope="module")
def answer_200(ref):
    return ref.run(_study(200.0), CASE)


# --- case file ------------------------------------------------------------------------


def test_case_reads_all_tables():
    mpc = read_matpower_m(CASE)
    assert mpc["baseMVA"] == 100.0
    assert mpc["bus"].shape[0] == 118
    assert mpc["branch"].shape[0] == 186


def test_case_hash_ignores_windows_line_endings(tmp_path):
    crlf = tmp_path / "case.m"
    crlf.write_bytes(CASE.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    assert case_hash(crlf) == case_hash(CASE)


def test_bad_case_file_named(tmp_path):
    bad = tmp_path / "bad.m"
    bad.write_text("function mpc = bad\nmpc.baseMVA = 100;\n", encoding="utf-8")
    with pytest.raises(CaseFileError, match="missing tables"):
        read_matpower_m(bad)


# --- identity of branches -------------------------------------------------------------


def test_every_branch_named_by_buses_and_parallel_circuits_numbered():
    keys = branch_keys(load_matpower(CASE))
    assert len(keys) == 186
    assert len(set(keys.values())) == 186  # no two branches share an identity
    circuits = {str(k) for k in keys.values() if k.circuit != "1"}
    assert circuits == {
        "42-49(2)", "49-54(2)", "49-66(2)", "56-59(2)",
        "77-80(2)", "89-90(2)", "89-92(2)",
    }  # fmt: skip


# --- the study --------------------------------------------------------------------------


def test_new_load_finds_constraints_all_over_the_limit(answer_200):
    assert len(answer_200.constraints) > 0
    assert all(c.loading_pct > 100.0 for c in answer_200.constraints)
    assert answer_200.unknown_outages == frozenset()
    assert answer_200.extensions["outages_run"] == 186


def test_tiny_load_blames_nothing_existing_overloads_not_counted(ref):
    assert ref.run(_study(0.001), CASE).constraints == []


def test_same_study_same_answer(ref, answer_200):
    again = ref.run(_study(200.0), CASE)
    assert again.by_key().keys() == answer_200.by_key().keys()
    assert [c.loading_pct for c in again.constraints] == [
        c.loading_pct for c in answer_200.constraints
    ]
    assert again.extensions["case_hash"] == answer_200.extensions["case_hash"]


def test_bigger_load_more_constraints(ref, answer_200):
    assert len(ref.run(_study(400.0), CASE).constraints) > len(answer_200.constraints)


def test_stricter_rule_never_adds_constraints(ref, answer_200):
    strict = ref.run(_study(200.0, worse_by_pct_points=50.0), CASE)
    assert set(strict.by_key()) <= set(answer_200.by_key())


def test_balance_rule_changes_the_answer(ref, answer_200):
    slack = ref.run(_study(200.0, balance="slack_bus"), CASE)
    assert slack.extensions["balance"] == "slack_bus"
    assert slack.by_key().keys() != answer_200.by_key().keys()


def test_record_of_the_run(answer_200, ref):
    ext = answer_200.extensions
    assert len(ext["case_hash"]) == 64
    assert ext["reference"]["tool"] == "pypowsybl"
    assert ext["reference"]["capabilities"]
    assert ref.info.seconds_per_run > 0


def test_unknown_bus_refused(ref):
    with pytest.raises(ValueError, match="bus 999"):
        ref.run(_study(10.0, bus=999), CASE)


def test_ac_study_is_out_of_scope(ref):
    study = _study(10.0).model_copy(update={"study_type": "ac_n1_thermal"})
    with pytest.raises(OutOfScopeError) as err:
        ref.run(study, CASE)
    assert err.value.missing == {"ac_power_flow"}
