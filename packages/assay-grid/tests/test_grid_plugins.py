"""Step 12b-1: phases in the line key, study types as plugins, reference capabilities."""

import pytest
from assay_grid import (
    BranchKey,
    ReferenceInfo,
    StudyType,
    get_study_type,
    register_study_type,
    study_type_names,
)
from assay_grid.study import load_study
from grid_examples import GOOD_STUDY
from pydantic import ValidationError

# --- phases --------------------------------------------------------------------------


def test_no_phases_keeps_transmission_keys_unchanged():
    key = BranchKey(a=61, b=59, circuit="1")
    assert key.phases is None
    assert str(key) == "59-61(1)"


def test_phase_order_does_not_matter():
    assert BranchKey(a=671, b=684, phases="CA") == BranchKey(a=684, b=671, phases="ac")
    assert BranchKey(a=671, b=684, phases="C.A").phases == "AC"
    assert str(BranchKey(a=671, b=684, phases="CA")) == "671-684(1)[AC]"


def test_different_phases_are_different_lines():
    assert BranchKey(a=1, b=2, phases="A") != BranchKey(a=1, b=2, phases="B")
    assert BranchKey(a=1, b=2, phases="ABC") != BranchKey(a=1, b=2)


@pytest.mark.parametrize("bad", ["", "ABD", "AA"])
def test_bad_phases_refused(bad):
    with pytest.raises(ValidationError):
        BranchKey(a=1, b=2, phases=bad)


# --- study types ---------------------------------------------------------------------


def test_built_in_study_types():
    assert {"dc_n1_thermal", "ac_n1_thermal"} <= set(study_type_names())
    assert "dc_power_flow" in get_study_type("dc_n1_thermal").needs


def test_unknown_study_type_lists_known_ones():
    with pytest.raises(ValueError, match="dc_n1_thermal"):
        get_study_type("emt")


def test_register_new_type_then_study_toml_accepts_it(tmp_path):
    hosting = StudyType(
        name="dist_hosting_capacity_test",
        description="MW a feeder can host at each bus",
        needs=frozenset({"ac_power_flow", "three_phase", "voltage_limits"}),
    )
    register_study_type(hosting)
    register_study_type(hosting)  # same again: no-op
    path = tmp_path / "study.toml"
    path.write_text(
        GOOD_STUDY.replace("dc_n1_thermal", "dist_hosting_capacity_test"),
        encoding="utf-8",
    )
    assert load_study(path).study_type == "dist_hosting_capacity_test"


def test_same_name_different_meaning_refused():
    with pytest.raises(ValueError, match="already registered"):
        register_study_type(
            StudyType(
                name="dc_n1_thermal",
                description="something else",
                needs=frozenset({"ac_power_flow"}),
            )
        )


def test_study_type_needs_known_capabilities():
    with pytest.raises(ValidationError, match="unknown capabilities"):
        StudyType(name="x_test", description="x", needs=frozenset({"dc_powerflow"}))


# --- reference capabilities ----------------------------------------------------------


def _pypowsybl_dc(**changes):
    data = {
        "name": "pypowsybl-dc",
        "tool": "pypowsybl",
        "tool_version": "1.17.1",
        "capabilities": {"dc_power_flow", "contingency_n1", "thermal_limits"},
        "cost_gbp_per_run": 0.0001,
        "seconds_per_run": 0.13,
    }
    data.update(changes)
    return ReferenceInfo(**data)


def test_reference_can_run_dc_study():
    ref = _pypowsybl_dc()
    assert ref.missing_for(get_study_type("dc_n1_thermal").needs) == frozenset()


def test_reference_out_of_scope_names_what_is_missing():
    ref = _pypowsybl_dc()
    assert ref.missing_for(get_study_type("ac_n1_thermal").needs) == {"ac_power_flow"}


def test_reference_rejects_unknown_capability_and_bad_cost():
    with pytest.raises(ValidationError, match="unknown capabilities"):
        _pypowsybl_dc(capabilities={"dc_power_flow", "n1"})
    with pytest.raises(ValidationError):
        _pypowsybl_dc(cost_gbp_per_run=-1)
    with pytest.raises(ValidationError):
        _pypowsybl_dc(seconds_per_run=0)
    with pytest.raises(ValidationError):
        _pypowsybl_dc(runs_where="moon")


def test_hil_rig_is_just_another_reference():
    rig = ReferenceInfo(
        name="hil-rig",
        tool="rtds",
        tool_version="x",
        capabilities={
            "ac_power_flow",
            "three_phase",
            "thermal_limits",
            "voltage_limits",
        },
        cost_gbp_per_run=50.0,
        seconds_per_run=600.0,
        real_time=True,
        runs_where="customer_site",
    )
    assert rig.real_time
