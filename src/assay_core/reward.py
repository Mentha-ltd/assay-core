"""Write the checker's verdict as Harbor's reward file.

Harbor reads /logs/verifier/reward.json after the checker runs. Every value must be a number
(an int or a float): text makes Harbor reject the whole file. So causes and limit names stay
out of it; Assay works them out later from the trace and the record.
"""

from __future__ import annotations

import json
from pathlib import Path

from assay_core.checks import CheckResult

REWARD_PATH = Path("/logs/verifier/reward.json")


def reward_values(check: CheckResult) -> dict[str, int | float]:
    """reward: 1 pass, 0 fail. margin: smallest margin to any limit, divided by that limit's
    scale (0.0 if none measured).
    items_failed: how many limits broke. first_breach_step: -1 when nothing broke."""
    return {
        "reward": 1 if check.passed else 0,
        "margin": float(check.margin) if check.margin is not None else 0.0,
        "items_failed": sum(1 for i in check.items if not i.passed),
        "first_breach_step": -1
        if check.first_breach_step is None
        else int(check.first_breach_step),
    }


def write_reward(path: str | Path, check: CheckResult) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(reward_values(check), sort_keys=True), encoding="utf-8")
    return path
