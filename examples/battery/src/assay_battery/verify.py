"""The battery checker that runs inside Harbor's checker step.

Reads the agent's day plan (a CSV with charge_mw,discharge_mw per settlement period), runs it
through the battery environment on the task's condition, checks every limit, and writes
Harbor's reward.json. A missing or unreadable plan scores 0.

Usage: python -m assay_battery.verify PLAN CONDITION.json REWARD.json

PLAN is either a CSV (charge_mw,discharge_mw) written once, or the tool's actions.jsonl
written one period at a time. Either way the checker replays the actions with the true
prices, from the condition and seed the agent never sees.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

from assay_battery.env import BatteryEnv, battery_limits
from assay_core.env import run_episode
from assay_core.reward import write_reward

PERIODS = 48


def read_plan(path: str | Path) -> list[tuple[float, float]]:
    if str(path).endswith(".jsonl"):
        lines = Path(path).read_text(encoding="utf-8").splitlines()
        rows = [json.loads(line) for line in lines if line.strip()]
        return _validated(
            [(float(r["charge_mw"]), float(r["discharge_mw"])) for r in rows]
        )
    with open(path, newline="", encoding="utf-8") as f:
        rows = [
            (float(r["charge_mw"]), float(r["discharge_mw"])) for r in csv.DictReader(f)
        ]
    return _validated(rows)


def _validated(rows: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if not rows or len(rows) > PERIODS:
        raise ValueError(f"the plan needs 1 to {PERIODS} rows, found {len(rows)}")
    if any(c < 0 or d < 0 for c, d in rows):
        raise ValueError("powers in the plan must be nonnegative")
    return rows


def check_plan(plan, condition: dict, seed: int):
    steps = iter(list(plan) + [(0.0, 0.0)] * PERIODS)
    return run_episode(
        BatteryEnv(),
        lambda obs: next(steps),
        seed=seed,
        condition=condition,
        limits=battery_limits(),
    )


def verify(
    plan_path: str | Path, condition_path: str | Path, reward_path: str | Path
) -> dict:
    task = json.loads(Path(condition_path).read_text(encoding="utf-8"))
    reward_path = Path(reward_path)
    try:
        plan = read_plan(plan_path)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as e:
        values = {
            "reward": 0,
            "margin": 0.0,
            "items_failed": -1,
            "first_breach_step": 0,
        }
        reward_path.parent.mkdir(parents=True, exist_ok=True)
        reward_path.write_text(json.dumps(values, sort_keys=True), encoding="utf-8")
        print(f"no valid plan: {e}")
        return values
    result = check_plan(plan, task["condition"], int(task["seed"]))
    write_reward(reward_path, result.check)
    values = json.loads(reward_path.read_text(encoding="utf-8"))
    print(json.dumps({"revenue_gbp": round(result.total_reward, 2), **values}))
    return values


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 3:
        print(__doc__)
        return 2
    verify(*args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
