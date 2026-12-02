"""Step 6a: the checker writes Harbor's reward.json, numbers only."""

import json

from assay_core.checks import Limit, check_series
from assay_core.reward import reward_values, write_reward

LIMITS = [Limit(name="level_max", quantity="level", unit="m3", upper=95.0)]


def test_a_pass_writes_reward_one_and_the_margin(tmp_path):
    check = check_series({"level": [50.0, 60.0]}, LIMITS)
    path = write_reward(tmp_path / "reward.json", check)
    data = json.loads(path.read_text())
    assert data == {
        "reward": 1,
        "margin": 35.0,
        "items_failed": 0,
        "first_breach_step": -1,
    }


def test_a_fail_writes_reward_zero_and_when_it_broke(tmp_path):
    check = check_series({"level": [50.0, 99.0, 97.0]}, LIMITS)
    data = json.loads(write_reward(tmp_path / "r.json", check).read_text())
    assert data["reward"] == 0 and data["margin"] == -4.0
    assert data["first_breach_step"] == 1 and data["items_failed"] == 1


def test_every_value_is_a_number_as_harbor_requires():
    check = check_series({"other": [1.0]}, LIMITS)  # level not measured
    values = reward_values(check)
    assert all(
        isinstance(v, int | float) and not isinstance(v, bool) for v in values.values()
    )
    assert values["reward"] == 0
