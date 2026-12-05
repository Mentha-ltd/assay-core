"""The battery as a tool the agent calls inside the container, one half-hour at a time.

    battery observe                  where the battery is now, and this period's price
    battery step CHARGE DISCHARGE    act for one period (MW), then see the new state

Every call is appended to actions.jsonl. The tool keeps no other state: it rebuilds the
battery by replaying the log from the start, so the log is the single record of the trial.
The checker later replays the same log with the true prices, so editing the log gains the
agent nothing beyond choosing different actions.

Known limit: the day's prices sit in task.json inside the container, so an agent that reads
the file sees future prices. The instruction already gives the expected price shape, so the
extra information is the noise only. Assay records this as an information-leak risk.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from assay_battery.env import BatteryEnv

APP = Path(os.environ.get("ASSAY_APP_DIR", "/app"))


def _paths(app: Path) -> tuple[Path, Path]:
    return app / "task.json", app / "actions.jsonl"


def _actions(log: Path) -> list[tuple[float, float]]:
    if not log.exists():
        return []
    rows = [
        json.loads(line)
        for line in log.read_text(encoding="utf-8").splitlines()
        if line
    ]
    return [(float(r["charge_mw"]), float(r["discharge_mw"])) for r in rows]


def _replay(app: Path):
    task_file, log = _paths(app)
    task = json.loads(task_file.read_text(encoding="utf-8"))
    env = BatteryEnv(prices=task["prices"])
    obs, _ = env.reset(seed=0, options={"start_soc_pct": task["start_soc_pct"]})
    last_info, done = {}, False
    for action in _actions(log):
        obs, _, done, _, last_info = env.step(action)
    return obs, last_info, done


def observe(app: Path = APP) -> dict:
    obs, info, done = _replay(app)
    return {
        **{k: round(v, 4) if isinstance(v, float) else v for k, v in obs.items()},
        "day_over": done,
        "last_violations": info.get("violations", []),
    }


def step(charge_mw: float, discharge_mw: float, app: Path = APP) -> dict:
    if charge_mw < 0 or discharge_mw < 0:
        raise ValueError("powers must be 0 or more")
    _, _, done = _replay(app)
    if done:
        raise ValueError("the day is over: all 48 periods have been played")
    _, log = _paths(app)
    with open(log, "a", encoding="utf-8", newline="\n") as f:
        f.write(
            json.dumps({"charge_mw": charge_mw, "discharge_mw": discharge_mw}) + "\n"
        )
    return observe(app)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    try:
        if args == ["observe"]:
            print(json.dumps(observe()))
        elif len(args) == 3 and args[0] == "step":
            print(json.dumps(step(float(args[1]), float(args[2]))))
        else:
            print(__doc__)
            return 2
    except ValueError as e:
        print(f"error: {e}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
