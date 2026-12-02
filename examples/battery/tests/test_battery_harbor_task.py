"""Step 6b (offline half): the Harbor task folder and its checker, tested without Docker."""

import json

import pytest
from assay_battery.harbor_task import build_task, reference_plan
from assay_battery.verify import verify


def write_plan(path, rows):
    path.write_text(
        "charge_mw,discharge_mw\n" + "\n".join(f"{c},{d}" for c, d in rows) + "\n",
        encoding="utf-8",
    )


@pytest.fixture
def task(tmp_path):
    return build_task(tmp_path / "battery-task", day_type="evening-peak", seed=1)


def test_the_folder_has_harbors_layout(task):
    for name in [
        "instruction.md",
        "task.toml",
        "environment/Dockerfile",
        "environment/vendor/assay_core/checks/__init__.py",
        "environment/vendor/assay_battery/limits.toml",
        "tests/test.sh",
        "tests/condition.json",
        "solution/solve.sh",
    ]:
        assert (task / name).is_file(), name


def test_shell_files_have_unix_line_endings(task):
    for name in ["tests/test.sh", "solution/solve.sh"]:
        assert b"\r\n" not in (task / name).read_bytes()


def test_no_bytecode_is_copied_into_the_image(task):
    assert not list((task / "environment").rglob("__pycache__"))


@pytest.mark.parametrize("day_type", ["flat", "evening-peak", "negative-midday"])
def test_the_reference_plan_passes_the_checker(tmp_path, day_type):
    task = build_task(tmp_path / day_type, day_type=day_type)
    plan = tmp_path / "plan.csv"
    write_plan(plan, reference_plan(day_type))
    values = verify(plan, task / "tests/condition.json", tmp_path / "reward.json")
    assert values["reward"] == 1, values
    saved = json.loads((tmp_path / "reward.json").read_text())
    assert saved == values


def test_no_plan_scores_zero(task, tmp_path):
    values = verify(
        tmp_path / "missing.csv", task / "tests/condition.json", tmp_path / "r.json"
    )
    assert values["reward"] == 0


def test_a_plan_that_breaks_a_limit_scores_zero_and_says_when(task, tmp_path):
    plan = tmp_path / "plan.csv"
    write_plan(plan, [(0, 0), (0, 0), (60, 0)])  # 60 MW charge against a 40 MW limit
    values = verify(plan, task / "tests/condition.json", tmp_path / "r.json")
    assert values["reward"] == 0
    assert values["margin"] == pytest.approx(-0.5)  # 20 MW over, on a 40 MW scale
    assert values["first_breach_step"] == 3


def test_the_instruction_states_the_limits_and_never_the_answer(task):
    text = (task / "instruction.md").read_text()
    assert "40 MW" in text and "45 MW" in text and "evening-peak" in text
    assert "20.0,0.0" not in text  # the reference plan stays in solution/


def test_a_passing_plan_has_a_real_margin_not_zero(tmp_path):
    task = build_task(tmp_path / "t", day_type="evening-peak")
    plan = tmp_path / "plan.csv"
    write_plan(plan, reference_plan("evening-peak"))
    values = verify(plan, task / "tests/condition.json", tmp_path / "r.json")
    # closest limit: 88 MWh stored against a 95 MWh maximum = 7 MWh of a 100 MWh scale
    assert values["margin"] == pytest.approx(0.07, abs=0.005)
