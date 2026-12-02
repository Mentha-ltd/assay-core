"""Step 7: the oracle at two levels (perfect foresight and rolling horizon)."""

import pytest
from assay_battery.harbor_task import reference_plan
from assay_battery.oracle import (
    Lines,
    perfect_foresight,
    reference_lines,
    rolling_horizon,
)
from assay_battery.verify import check_plan

DAYS = ["evening-peak", "negative-midday", "flat"]


@pytest.mark.parametrize("day_type", DAYS)
def test_the_best_plan_never_breaks_a_limit(day_type):
    result = perfect_foresight(day_type=day_type, seed=1)
    assert result.check.passed, result.check
    assert result.balance.passed


def test_the_best_plan_never_charges_and_discharges_at_once():
    # negative prices make "charge and discharge together" tempting: the on/off variable stops it
    result = perfect_foresight(day_type="negative-midday", seed=2)
    assert max(result.series["simultaneous_mw"]) == 0.0


@pytest.mark.parametrize(
    ("day_type", "seed"), [("evening-peak", 1), ("negative-midday", 2)]
)
def test_rolling_horizon_never_beats_perfect_foresight(day_type, seed):
    upper = perfect_foresight(day_type=day_type, seed=seed).total_reward
    lower = rolling_horizon(day_type=day_type, seed=seed)
    assert lower.total_reward <= upper + 1e-6
    assert lower.check.passed, lower.check


def test_the_best_plan_beats_the_simple_reference_plan():
    best = perfect_foresight(day_type="evening-peak", seed=1).total_reward
    simple = check_plan(
        reference_plan("evening-peak"),
        {"day_type": "evening-peak", "start_soc_pct": 50.0},
        1,
    ).total_reward
    assert best > simple > 0


def test_capture_rate_puts_revenue_on_a_scale_of_the_best_plan():
    lines = reference_lines(day_type="evening-peak", seed=1)
    assert lines.capture_rate(lines.upper_gbp) == pytest.approx(1.0)
    assert 0 < lines.capture_rate(lines.lower_gbp) <= 1.0


def test_capture_rate_is_undefined_when_nothing_can_be_earned():
    with pytest.raises(ValueError):
        Lines(upper_gbp=0.0, lower_gbp=0.0).capture_rate(10.0)
