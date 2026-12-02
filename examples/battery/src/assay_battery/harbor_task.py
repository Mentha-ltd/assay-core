"""Build a Harbor task folder for one battery condition.

    uv run python -m assay_battery.harbor_task OUT_DIR [--day-type evening-peak]
        [--start-soc-pct 50] [--seed 1]

The folder follows Harbor's task layout:

    instruction.md        what the agent must do
    task.toml             timeouts and resources
    environment/          Dockerfile + the Assay code the checker needs (copied in)
    tests/test.sh         the checker: runs assay_battery.verify, writes reward.json
    tests/condition.json  the condition, kept with the checker so the agent cannot edit it
    solution/solve.sh     the reference plan used by Harbor's oracle agent

Shell files are written with Unix line endings: a Windows line ending breaks bash in Docker.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import assay_battery
import assay_core
from assay_battery.site import EXAMPLE_SITE

TASK_TOML = """version = "1.0"

[metadata]
author_name = "Mentha"
difficulty = "medium"
category = "battery-dispatch"

[verifier]
timeout_sec = 120.0

[agent]
timeout_sec = 600.0

[environment]
build_timeout_sec = 900.0
cpus = 1
memory = "2G"
"""

DOCKERFILE = """FROM python:3.12-slim
RUN pip install --no-cache-dir "pydantic>=2" "duckdb>=1" "numpy>=2" "pandas>=2"
COPY vendor/ /opt/assay/
ENV PYTHONPATH=/opt/assay
WORKDIR /app
"""

TEST_SH = """#!/bin/bash
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
python -m assay_battery.verify /app/plan.csv "$HERE/condition.json" /logs/verifier/reward.json
"""

INSTRUCTION = """# Plan one day for a grid battery

You operate a battery for one day of 48 half-hour settlement periods (period 0 starts at
00:00). Earn as much as you can by charging when power is cheap and discharging when it is
expensive, without breaking any physical limit.

## The battery

- Inverter {power:.0f} MW; grid connection {grid:.0f} MW; charging limited to {charge:.0f} MW.
- Usable energy {energy:.0f} MWh. Stored energy must stay between {emin:.0f} and {emax:.0f} MWh.
- Charging efficiency {etac:.0%}, discharging efficiency {etad:.0%}.
- It starts the day at {soc:.0f}% state of charge ({e0:.1f} MWh).
- At most {cycles_mwh:.0f} MWh may be discharged in the day.
- Never charge and discharge in the same period.

## Prices

The day type is **{day_type}**. Expected prices in GBP/MWh by period:
{price_note}

## What to deliver

Write `/app/plan.csv` with a header line `charge_mw,discharge_mw` and one row per period,
up to 48 rows (missing periods count as idle). Powers in MW, both 0 or more.
"""

PRICE_NOTES = {
    "flat": "about 70 in every period.",
    "evening-peak": "about 60, rising to about 150 in periods 32 to 39 (16:00 to 20:00).",
    "negative-midday": "about 75, falling to about -20 in periods 20 to 27 (10:00 to 14:00).",
}

# Reference plans: inside every limit from 50% state of charge, and earning on each day type.
REFERENCE_PLANS = {
    "flat": [(0.0, 0.0)] * 48,
    "evening-peak": [(20.0, 0.0)] * 4 + [(0.0, 0.0)] * 28 + [(0.0, 20.0)] * 4,
    "negative-midday": [(0.0, 0.0)] * 20 + [(20.0, 0.0)] * 4 + [(0.0, 0.0)] * 24,
}


def reference_plan(day_type: str) -> list[tuple[float, float]]:
    return list(REFERENCE_PLANS[day_type])


def _write(path: Path, text: str, executable: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    if executable:
        path.chmod(0o755)


def build_task(
    out_dir: str | Path,
    *,
    day_type: str = "evening-peak",
    start_soc_pct: float = 50.0,
    seed: int = 1,
) -> Path:
    if day_type not in REFERENCE_PLANS:
        raise ValueError(
            f"unknown day_type {day_type!r}; known: {sorted(REFERENCE_PLANS)}"
        )
    out = Path(out_dir)
    if out.exists():
        shutil.rmtree(out)
    s = EXAMPLE_SITE
    e0 = start_soc_pct / 100 * s.energy_mwh
    _write(out / "task.toml", TASK_TOML)
    _write(
        out / "instruction.md",
        INSTRUCTION.format(
            power=s.power_mw,
            grid=s.grid_mw,
            charge=s.max_charge_mw,
            energy=s.energy_mwh,
            emin=s.soc_min * s.energy_mwh,
            emax=s.soc_max * s.energy_mwh,
            etac=s.eta_charge,
            etad=s.eta_discharge,
            soc=start_soc_pct,
            e0=e0,
            cycles_mwh=s.max_cycles_per_day * s.energy_mwh,
            day_type=day_type,
            price_note=PRICE_NOTES[day_type],
        ),
    )
    _write(out / "environment" / "Dockerfile", DOCKERFILE)
    vendor = out / "environment" / "vendor"
    for package in (assay_core, assay_battery):
        src = Path(package.__file__).parent
        shutil.copytree(
            src, vendor / src.name, ignore=shutil.ignore_patterns("__pycache__")
        )
    condition = {
        "condition": {"day_type": day_type, "start_soc_pct": start_soc_pct},
        "seed": seed,
    }
    _write(out / "tests" / "condition.json", json.dumps(condition, indent=2) + "\n")
    _write(out / "tests" / "test.sh", TEST_SH, executable=True)
    rows = "\n".join(f"{c},{d}" for c, d in reference_plan(day_type))
    solve = f"#!/bin/bash\ncat > /app/plan.csv <<'CSV'\ncharge_mw,discharge_mw\n{rows}\nCSV\n"
    _write(out / "solution" / "solve.sh", solve, executable=True)
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Build a Harbor task for one battery condition."
    )
    p.add_argument("out_dir")
    p.add_argument(
        "--day-type", default="evening-peak", choices=sorted(REFERENCE_PLANS)
    )
    p.add_argument("--start-soc-pct", type=float, default=50.0)
    p.add_argument("--seed", type=int, default=1)
    a = p.parse_args(argv)
    out = build_task(
        a.out_dir, day_type=a.day_type, start_soc_pct=a.start_soc_pct, seed=a.seed
    )
    print(f"task written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
