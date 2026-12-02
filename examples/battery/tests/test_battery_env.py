"""Step 5: the battery runs step by step, and gives the same answers as Alessio's adapter."""

from pathlib import Path

import pytest
from assay_battery.env import BatteryEnv, battery_limits, respond_schedule

from assay_core.env import Environment, run_episode

# A recorded schedule (charge_mw, discharge_mw) per settlement period, and the answer that
# Alessio's BatteryPhysicsAdapter.respond() gave for it on the example site, start SoC 50%.
SCHEDULE = [
    (40, 0), (50, 0), (45, 0), (0, 45), (0, 60), (0, 45),
    (0, 45), (10, 10), (0, 45), (0, 45), (0, 45), (0, 45),
]  # fmt: skip
ADAPTER_ROWS = [
    (40.0, 0.0, 69.0), (40.0, 0.0, 88.0), (14.736842105, 0.0, 95.0),
    (0.0, 45.0, 71.315789474), (0.0, 45.0, 47.631578947), (0.0, 45.0, 23.947368421),
    (0.0, 36.0, 5.0), (0.0, 0.0, 5.0), (0.0, 0.0, 5.0), (0.0, 0.0, 5.0),
    (0.0, 0.0, 5.0), (0.0, 0.0, 5.0),
]  # fmt: skip
ADAPTER_VIOLATIONS = (
    "CHARGE_POWER_LIMIT",
    "DISCHARGE_POWER_LIMIT",
    "ENERGY_OR_CYCLE_LIMIT",
    "SIMULTANEOUS_CHARGE_DISCHARGE",
    "SOC_MAX_LIMIT",
)


def test_step_by_step_gives_the_same_answers_as_the_adapter():
    result = respond_schedule(SCHEDULE, start_soc=0.5)
    assert result.status == "CONFLICT"
    assert result.violations == ADAPTER_VIOLATIONS
    assert result.planned_mwh == pytest.approx(192.5)
    assert result.deliverable_mwh == pytest.approx(85.5)
    for got, want in zip(result.rows, ADAPTER_ROWS, strict=True):
        assert got == pytest.approx(want, abs=1e-6)


def test_a_feasible_schedule_has_no_violations():
    result = respond_schedule([(20, 0), (0, 20), (0, 0)], start_soc=0.5)
    assert result.status == "FEASIBLE" and result.violations == ()


def test_the_battery_has_the_environment_shape():
    assert isinstance(BatteryEnv(), Environment)


def policy_from(schedule):
    steps = iter(schedule + [(0, 0)] * 48)
    return lambda obs: next(steps)


def run(schedule, seed=1, **condition):
    cond = {"start_soc_pct": 50.0, "day_type": "evening-peak", **condition}
    return run_episode(
        BatteryEnv(),
        policy_from(schedule),
        seed=seed,
        condition=cond,
        limits=battery_limits(),
    )


def test_the_checker_catches_each_broken_limit_with_its_margin():
    result = run(SCHEDULE)
    broken = {i.item_id for i in result.check.items if not i.passed}
    assert broken == {
        "charge_power_max",
        "discharge_power_max",
        "no_simultaneous",
        "energy_min",
        "energy_max",
    }
    by_name = {i.item_id: i for i in result.check.items}
    assert by_name["charge_power_max"].margin == pytest.approx(
        -10.0
    )  # asked 50, limit 40
    assert by_name["discharge_power_max"].margin == pytest.approx(-15.0)  # asked 60
    assert result.check.first_breach_step == 2  # period 2, the 50 MW request


def test_a_careful_agent_passes():
    result = run([(20, 0)] * 4 + [(0, 20)] * 4)
    assert result.check.passed, result.check


def test_energy_is_conserved_over_the_day():
    result = run(SCHEDULE)
    assert result.balance is not None and result.balance.passed


def test_same_seed_same_prices_and_day_type_matters():
    a, b = run([(0, 0)], seed=4), run([(0, 0)], seed=4)
    assert a.series == b.series and a.total_reward == b.total_reward
    peak = run([(0, 0)] * 36 + [(0, 20)] * 4, seed=4)
    flat = run([(0, 0)] * 36 + [(0, 20)] * 4, seed=4, day_type="flat")
    assert peak.total_reward > flat.total_reward


def test_the_public_example_names_no_real_site():
    package = Path(__file__).resolve().parents[1] / "src"
    files = [*package.rglob("*.py"), *package.rglob("*.toml")]
    text = " ".join(p.read_text(encoding="utf-8").lower() for p in files)
    assert "pillswood" not in text
