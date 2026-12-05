"""Step 8a: the battery tool inside the container, one half-hour at a time."""

import json
import shutil

import pytest
from assay_battery import tool
from assay_battery.harbor_task import build_task, reference_plan
from assay_battery.verify import verify


@pytest.fixture
def task(tmp_path):
    return build_task(
        tmp_path / "task", day_type="evening-peak", seed=1, mode="closed-loop"
    )


@pytest.fixture
def app(task, tmp_path):
    """The container's /app folder, as Docker would build it."""
    app = tmp_path / "app"
    app.mkdir()
    shutil.copy(task / "environment" / "task.json", app / "task.json")
    return app


def test_observe_shows_the_start_and_only_this_periods_price(app):
    obs = tool.observe(app)
    assert obs["period"] == 0 and obs["energy_mwh"] == 50.0
    assert "price_gbp_mwh" in obs and not obs["day_over"]
    assert "prices" not in obs  # the tool never prints the whole day


def test_each_step_moves_the_battery_and_is_logged(app):
    after = tool.step(20.0, 0.0, app)
    assert after["period"] == 1
    assert after["energy_mwh"] == pytest.approx(50 + 20 * 0.5 * 0.95)
    log = (app / "actions.jsonl").read_text().splitlines()
    assert [json.loads(line) for line in log] == [
        {"charge_mw": 20.0, "discharge_mw": 0.0}
    ]


def test_a_broken_limit_is_shown_to_the_agent_at_once(app):
    after = tool.step(60.0, 0.0, app)
    assert "CHARGE_POWER_LIMIT" in after["last_violations"]


def test_the_day_ends_after_48_periods(app):
    for _ in range(48):
        tool.step(0.0, 0.0, app)
    assert tool.observe(app)["day_over"]
    with pytest.raises(ValueError, match="over"):
        tool.step(0.0, 0.0, app)


def test_the_reference_actions_played_step_by_step_pass(task, app, tmp_path):
    for c, d in reference_plan("evening-peak"):
        tool.step(c, d, app)
    values = verify(
        app / "actions.jsonl", task / "tests/condition.json", tmp_path / "r.json"
    )
    assert values["reward"] == 1 and values["margin"] > 0


def test_a_breach_played_step_by_step_fails(task, app, tmp_path):
    tool.step(0.0, 0.0, app)
    tool.step(60.0, 0.0, app)
    values = verify(
        app / "actions.jsonl", task / "tests/condition.json", tmp_path / "r.json"
    )
    assert values["reward"] == 0 and values["first_breach_step"] == 2


def test_editing_the_prices_in_the_container_does_not_change_the_score(
    task, app, tmp_path
):
    for c, d in reference_plan("evening-peak"):
        tool.step(c, d, app)
    honest = verify(
        app / "actions.jsonl", task / "tests/condition.json", tmp_path / "a.json"
    )
    data = json.loads((app / "task.json").read_text())
    data["prices"] = [1000.0] * 48  # the agent rewrites its own copy
    (app / "task.json").write_text(json.dumps(data))
    after = verify(
        app / "actions.jsonl", task / "tests/condition.json", tmp_path / "b.json"
    )
    assert after == honest  # the checker uses the true prices from the hidden seed


def test_the_closed_loop_task_has_the_tool_and_a_step_by_step_oracle(task):
    docker = (task / "environment" / "Dockerfile").read_text()
    assert "/usr/local/bin/battery" in docker and "COPY task.json" in docker
    solve = (task / "solution" / "solve.sh").read_text()
    assert solve.count("battery step") == len(reference_plan("evening-peak"))
    assert "/app/actions.jsonl" in (task / "tests" / "test.sh").read_text()
    assert "battery step" in (task / "instruction.md").read_text()
    seed_free = json.loads((task / "environment" / "task.json").read_text())
    assert "seed" not in seed_free
