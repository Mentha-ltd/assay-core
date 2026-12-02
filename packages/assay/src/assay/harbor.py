"""The thin Harbor bridge. The only module in Assay that knows how Harbor works.

Harbor runs the trials (the inner loop). This module:
1. builds the `harbor run` command for one task, one agent, n repeats;
2. reads a finished job folder into TrialOutcome objects;
3. turns each outcome into a Trial row for the sealed record.

If Harbor stops fitting, only this module changes.

Harbor facts used here (check them when the Harbor version changes; the version is pinned):
- each trial writes <job>/<task>__<id>/result.json;
- the checker's numbers sit in result["verifier_result"]["rewards"];
- a crashed trial has result["exception_info"] set;
- token and cost fields under result["agent_result"] depend on the agent, so they are optional.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from assay_core.record.trial import ConditionValue, Trial


def harbor_command(
    *,
    task_path: str | Path,
    agent: str,
    model: str | None = None,
    attempts: int = 1,
    concurrent: int = 1,
    jobs_dir: str | Path | None = None,
    job_name: str | None = None,
) -> list[str]:
    cmd = ["harbor", "run", "--path", str(task_path), "--agent", agent]
    if model is not None:
        cmd += ["--model", model]
    cmd += ["--n-attempts", str(attempts), "--n-concurrent", str(concurrent)]
    if jobs_dir is not None:
        cmd += ["--jobs-dir", str(jobs_dir)]
    if job_name is not None:
        cmd += ["--job-name", job_name]
    return cmd


def run_harbor(**kwargs) -> subprocess.CompletedProcess:
    """Run Harbor and wait. Needs Docker and the harbor command on this machine."""
    return subprocess.run(harbor_command(**kwargs), check=True)


@dataclass(frozen=True)
class TrialOutcome:
    trial_name: str  # Harbor's folder name, task__id
    task_name: str
    rewards: dict[str, float] = field(default_factory=dict)
    error: str | None = None  # set when the trial crashed: never a pass, never a fail
    seconds: float | None = None
    tokens: int | None = None
    cost_usd: float | None = None


def _seconds(result: Mapping) -> float | None:
    try:
        start = datetime.fromisoformat(result["started_at"])
        end = datetime.fromisoformat(result["finished_at"])
    except (KeyError, TypeError, ValueError):
        return None
    return (end - start).total_seconds()


def _read_one(path: Path) -> TrialOutcome:
    result = json.loads(path.read_text(encoding="utf-8"))
    name = path.parent.name
    exc = result.get("exception_info")
    error = None
    if exc:
        error = (
            f"{exc.get('exception_type', 'Error')}: {exc.get('exception_message', '')}"
        )
    verifier = result.get("verifier_result") or {}
    rewards = {k: float(v) for k, v in (verifier.get("rewards") or {}).items()}
    if error is None and not rewards:
        error = "no reward: the checker did not write reward.json"
    agent = result.get("agent_result") or {}
    tokens = None
    if "n_input_tokens" in agent or "n_output_tokens" in agent:
        tokens = int(agent.get("n_input_tokens") or 0) + int(
            agent.get("n_output_tokens") or 0
        )
    cost = agent.get("cost_usd")
    return TrialOutcome(
        trial_name=name,
        task_name=name.rsplit("__", 1)[0],
        rewards=rewards,
        error=error,
        seconds=_seconds(result),
        tokens=tokens,
        cost_usd=None if cost is None else float(cost),
    )


def read_job(job_dir: str | Path) -> list[TrialOutcome]:
    """Every trial in a finished job. The job's own result.json (a summary) is skipped."""
    job_dir = Path(job_dir)
    files = sorted(p for p in job_dir.glob("*/result.json") if p.parent != job_dir)
    files += sorted(job_dir.glob("trials/*/result.json"))
    return [_read_one(p) for p in files]


def to_trial(
    outcome: TrialOutcome,
    *,
    campaign_id: str,
    purpose: str,
    model_version: str,
    harness_version: str,
    environment_version: str,
    checker_version: str,
    condition: Mapping[str, ConditionValue],
    env_seed: int,
    sampler: str,
    agent_seed: int | None = None,
    proposal_id: str | None = None,
    weight: float = 1.0,
) -> Trial:
    """One Trial row from one finished Harbor trial. A crashed trial is refused."""
    if outcome.error is not None:
        raise ValueError(
            f"trial {outcome.trial_name} ended in an error: {outcome.error}"
        )
    r = outcome.rewards
    step = r.get("first_breach_step")
    return Trial(
        trial_id=f"{campaign_id}/{outcome.trial_name}",
        campaign_id=campaign_id,
        purpose=purpose,
        model_version=model_version,
        harness_version=harness_version,
        environment_version=environment_version,
        checker_version=checker_version,
        condition=dict(condition),
        env_seed=env_seed,
        agent_seed=agent_seed,
        sampler=sampler,
        proposal_id=proposal_id,
        weight=weight,
        passed=r.get("reward", 0.0) >= 1.0,
        margin=r.get("margin"),
        first_unrecovered_step=None if step is None or step < 0 else int(step),
        tokens=outcome.tokens,
        seconds=outcome.seconds,
        cost=outcome.cost_usd,
        currency=None if outcome.cost_usd is None else "USD",
    )
