"""Step 3: the checker kit. Generic limits, margin to limit, first breach, energy balance."""

import pytest

from assay_core.checks import (
    Limit,
    check_balance,
    check_series,
    check_values,
    load_limits,
)
from assay_core.record.trial import TrialItem

LIMITS = [
    Limit(name="soc_min", quantity="energy_mwh", unit="MWh", lower=2.0),
    Limit(name="soc_max", quantity="energy_mwh", unit="MWh", upper=18.0),
    Limit(name="power_max", quantity="power_mw", unit="MW", lower=-5.0, upper=5.0),
]


def test_inside_all_limits_passes_with_the_smallest_margin():
    result = check_values({"energy_mwh": 10.0, "power_mw": 4.0}, LIMITS)
    assert result.passed
    assert result.worst_limit == "power_max"
    assert result.margin == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("values", "broken", "margin"),
    [
        ({"energy_mwh": 1.5, "power_mw": 0.0}, "soc_min", -0.5),
        ({"energy_mwh": 19.0, "power_mw": 0.0}, "soc_max", -1.0),
        ({"energy_mwh": 10.0, "power_mw": 7.0}, "power_max", -2.0),
        ({"energy_mwh": 10.0, "power_mw": -6.0}, "power_max", -1.0),
    ],
)
def test_each_broken_limit_is_caught_with_its_margin(values, broken, margin):
    result = check_values(values, LIMITS)
    assert not result.passed
    assert result.worst_limit == broken
    assert result.margin == pytest.approx(margin)


def test_items_plug_into_the_trial_record():
    result = check_values({"energy_mwh": 1.5, "power_mw": 0.0}, LIMITS)
    assert all(isinstance(i, TrialItem) for i in result.items)
    assert [i.item_id for i in result.items] == ["soc_min", "soc_max", "power_max"]
    assert [i.passed for i in result.items] == [False, True, True]


def test_a_missing_quantity_fails_its_limit():
    result = check_values({"energy_mwh": 10.0}, LIMITS)
    assert not result.passed
    missing = next(i for i in result.items if i.item_id == "power_max")
    assert not missing.passed and missing.margin is None


def test_any_number_of_limits():
    many = [
        Limit(name=f"line_{k}", quantity=f"load_{k}", unit="%", upper=100.0)
        for k in range(300)
    ]
    values = {f"load_{k}": 50.0 for k in range(300)}
    values["load_217"] = 104.0
    result = check_values(values, many)
    assert not result.passed and result.worst_limit == "line_217"
    assert len(result.items) == 300


def test_a_series_reports_the_first_step_that_broke_a_limit():
    series = {"energy_mwh": [10.0, 6.0, 1.0, 0.5, 4.0], "power_mw": [0, -4, -5, -1, 3]}
    result = check_series(series, LIMITS)
    assert not result.passed
    assert result.first_breach_step == 2
    assert result.worst_limit == "soc_min"
    assert result.margin == pytest.approx(-1.5)


def test_a_clean_series_has_no_breach_step():
    series = {"energy_mwh": [10.0, 12.0], "power_mw": [1.0, 1.0]}
    result = check_series(series, LIMITS)
    assert result.passed and result.first_breach_step is None


def test_energy_balance_passes_when_energy_is_conserved():
    # 10 MWh + 4 charged - 3 discharged - 0.5 lost = 10.5 MWh
    item = check_balance(
        name="energy_balance",
        start=10.0,
        end=10.5,
        inflow=4.0,
        outflow=3.0,
        losses=0.5,
        tolerance=0.01,
    )
    assert item.passed and item.margin == pytest.approx(0.01)


def test_energy_balance_catches_a_simulator_that_creates_energy():
    item = check_balance(
        name="energy_balance",
        start=10.0,
        end=12.0,
        inflow=4.0,
        outflow=3.0,
        losses=0.5,
        tolerance=0.01,
    )
    assert not item.passed
    assert item.margin == pytest.approx(0.01 - 1.5)


def test_limits_are_read_from_a_config_file(tmp_path):
    path = tmp_path / "limits.toml"
    path.write_text(
        """
[[limit]]
name = "soc_min"
quantity = "energy_mwh"
unit = "MWh"
lower = 2.0

[[limit]]
name = "power_max"
quantity = "power_mw"
unit = "MW"
lower = -5.0
upper = 5.0
""",
        encoding="utf-8",
    )
    limits = load_limits(path)
    assert [lim.name for lim in limits] == ["soc_min", "power_max"]
    assert limits[1].upper == 5.0


def test_a_limit_needs_at_least_one_bound_and_lower_below_upper():
    with pytest.raises(ValueError):
        Limit(name="x", quantity="q", unit="u")
    with pytest.raises(ValueError):
        Limit(name="x", quantity="q", unit="u", lower=5.0, upper=1.0)


def test_margins_in_different_units_are_compared_as_fractions_of_scale():
    limits = [
        Limit(name="power", quantity="mw", unit="MW", upper=40.0, scale=40.0),
        Limit(name="energy", quantity="mwh", unit="MWh", upper=100.0, scale=100.0),
    ]
    # 10 MW inside a 40 MW limit (0.25) is less room than 30 MWh inside 100 MWh (0.30)
    result = check_values({"mw": 30.0, "mwh": 70.0}, limits)
    assert result.worst_limit == "power"
    assert result.margin == pytest.approx(0.25)
    assert [i.margin for i in result.items] == [10.0, 30.0]  # items keep their own unit


def test_a_rule_counts_as_pass_or_fail_but_not_in_the_margin():
    limits = [
        Limit(
            name="never_both", quantity="both", unit="MW", upper=0.0, in_margin=False
        ),
        Limit(name="power", quantity="mw", unit="MW", upper=40.0, scale=40.0),
    ]
    obeyed = check_values({"both": 0.0, "mw": 20.0}, limits)
    assert obeyed.passed and obeyed.margin == pytest.approx(0.5)
    broken = check_values({"both": 5.0, "mw": 20.0}, limits)
    assert not broken.passed and broken.worst_limit == "never_both"


def test_rounding_noise_on_the_edge_is_not_a_breach():
    limits = [Limit(name="energy_min", quantity="mwh", unit="MWh", lower=5.0)]
    assert check_values({"mwh": 5.0 - 6e-14}, limits).passed  # solver rounding
    assert not check_values({"mwh": 5.0 - 1e-6}, limits).passed  # a real breach
