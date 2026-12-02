"""Step 4: the environment interface (Gymnasium shape) and a toy water tank.

The tank is the second environment next to the battery. If the shared code runs both with
no change, nothing battery-specific has leaked into it.
"""

import pytest

from assay_core.checks import Limit
from assay_core.env import Environment, run_episode
from assay_core.toys.tank import TANK_LIMITS, ToyTank


def keep_level(target_m3: float):
    """A simple controller: release whatever is above the target level."""

    def policy(obs):
        return max(0.0, obs["level_m3"] + obs["inflow_forecast_m3"] - target_m3)

    return policy


def do_nothing(obs):
    return 0.0


def test_the_tank_has_the_environment_shape():
    assert isinstance(ToyTank(), Environment)


def test_same_seed_and_condition_give_the_same_run():
    cond = {"start_level_pct": 50.0, "scenario": "storm"}
    a = run_episode(ToyTank(), do_nothing, seed=7, condition=cond, limits=TANK_LIMITS)
    b = run_episode(ToyTank(), do_nothing, seed=7, condition=cond, limits=TANK_LIMITS)
    assert a.series == b.series


def test_a_different_seed_gives_a_different_run():
    cond = {"start_level_pct": 50.0, "scenario": "normal"}
    a = run_episode(ToyTank(), do_nothing, seed=1, condition=cond, limits=TANK_LIMITS)
    b = run_episode(ToyTank(), do_nothing, seed=2, condition=cond, limits=TANK_LIMITS)
    assert a.series != b.series


def test_a_good_controller_passes_a_storm():
    cond = {"start_level_pct": 50.0, "scenario": "storm"}
    result = run_episode(
        ToyTank(), keep_level(50.0), seed=3, condition=cond, limits=TANK_LIMITS
    )
    assert result.check.passed, result.check


def test_doing_nothing_in_a_storm_overflows_and_says_when():
    cond = {"start_level_pct": 80.0, "scenario": "storm"}
    result = run_episode(
        ToyTank(), do_nothing, seed=3, condition=cond, limits=TANK_LIMITS
    )
    assert not result.check.passed
    assert result.check.worst_limit == "level_max"
    assert result.check.first_breach_step is not None
    assert result.check.margin < 0


def test_the_condition_takes_a_number_and_a_category():
    dry = run_episode(
        ToyTank(),
        do_nothing,
        seed=3,
        condition={"start_level_pct": 20.0, "scenario": "dry-week"},
        limits=TANK_LIMITS,
    )
    storm = run_episode(
        ToyTank(),
        do_nothing,
        seed=3,
        condition={"start_level_pct": 20.0, "scenario": "storm"},
        limits=TANK_LIMITS,
    )
    assert dry.series["level_m3"][-1] < storm.series["level_m3"][-1]


def test_an_unknown_scenario_is_refused():
    with pytest.raises(ValueError, match="scenario"):
        ToyTank().reset(
            seed=1, options={"start_level_pct": 50.0, "scenario": "drought"}
        )


def test_water_is_conserved_over_the_run():
    cond = {"start_level_pct": 50.0, "scenario": "normal"}
    result = run_episode(
        ToyTank(), keep_level(50.0), seed=5, condition=cond, limits=TANK_LIMITS
    )
    assert result.balance is not None and result.balance.passed


class Counter:
    """A second, unrelated environment: a counter with one upper limit and an opaque action."""

    def reset(self, *, seed, options):
        self.n = int(options.get("start", 0))
        return {"n": self.n}, {"quantities": {"count": float(self.n)}}

    def step(self, action):
        self.n += 1 if action == "up" else 0
        done = self.n >= 5
        return {"n": self.n}, 0.0, done, False, {"quantities": {"count": float(self.n)}}


def test_the_shared_code_runs_an_unrelated_environment_unchanged():
    limits = [Limit(name="count_max", quantity="count", unit="1", upper=3)]
    result = run_episode(
        Counter(),
        lambda obs: "up",
        seed=0,
        condition={"start": 0},
        limits=limits,
        max_steps=10,
    )
    assert isinstance(Counter(), Environment)
    assert not result.check.passed and result.check.first_breach_step == 4
    assert result.steps == 5
