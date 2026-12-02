"""The environment interface and the loop that runs one episode.

The interface has the Gymnasium shape, so Gymnasium-style environments (Grid2Op ships one)
plug in with a thin wrapper:

    reset(seed=..., options=condition) -> (observation, info)
    step(action) -> (observation, reward, terminated, truncated, info)

What the shared code needs from an environment, and nothing more:
- info["quantities"]: the physical quantities the checker reads, e.g. {"energy_mwh": 12.3}.
- Optionally info["flows"] on each step ({"inflow": ..., "outflow": ..., "losses": ...})
  and two attributes, balance_quantity and balance_tolerance, to run a conservation check.

The observation and the action are opaque here: they pass between the policy and the
environment untouched. So a battery (one number in MW), a grid (a switching plan) and a
tank (a valve setting) all use the same loop.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from assay_core.checks import CheckResult, Limit, check_balance, check_series
from assay_core.record.trial import ConditionValue, TrialItem


@runtime_checkable
class Environment(Protocol):
    def reset(
        self, *, seed: int, options: Mapping[str, ConditionValue]
    ) -> tuple[Any, dict]: ...

    def step(self, action: Any) -> tuple[Any, float, bool, bool, dict]: ...


@dataclass(frozen=True)
class EpisodeResult:
    series: dict[
        str, list[float]
    ]  # each quantity over time; index 0 is the state after reset
    check: CheckResult
    steps: int
    total_reward: float
    balance: TrialItem | None


def _quantities(info: dict) -> dict[str, float]:
    try:
        return {k: float(v) for k, v in info["quantities"].items()}
    except KeyError as e:
        raise ValueError('the environment must report info["quantities"]') from e


def run_episode(
    env: Environment,
    policy: Callable[[Any], Any],
    *,
    seed: int,
    condition: Mapping[str, ConditionValue],
    limits: Sequence[Limit],
    max_steps: int = 1000,
) -> EpisodeResult:
    """Run one episode: reset on the condition, let the policy act until the end, check limits."""
    obs, info = env.reset(seed=seed, options=dict(condition))
    first = _quantities(info)
    series: dict[str, list[float]] = {q: [v] for q, v in first.items()}
    flows = {"inflow": 0.0, "outflow": 0.0, "losses": 0.0}
    total_reward, steps = 0.0, 0
    for _ in range(max_steps):
        obs, reward, terminated, truncated, info = env.step(policy(obs))
        steps += 1
        total_reward += float(reward)
        for q, v in _quantities(info).items():
            series.setdefault(q, []).append(v)
        for k in flows:
            flows[k] += float(info.get("flows", {}).get(k, 0.0))
        if terminated or truncated:
            break

    stored = getattr(env, "balance_quantity", None)
    balance = None
    if stored is not None:
        balance = check_balance(
            name=f"{stored}_balance",
            start=series[stored][0],
            end=series[stored][-1],
            inflow=flows["inflow"],
            outflow=flows["outflow"],
            losses=flows["losses"],
            tolerance=float(getattr(env, "balance_tolerance", 1e-6)),
        )
    return EpisodeResult(
        series=series,
        check=check_series(series, limits),
        steps=steps,
        total_reward=total_reward,
        balance=balance,
    )
