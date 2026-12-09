"""Seal a check as a trial in the ledger, with the hash of every input and output.

    trial, items = to_trial(study, answer, result, case_path, reference=reference)
    ledger.add_trial(trial, items)            # DuckDB ledger or PostgresStore

What is sealed:
  hashes      study (study.toml as parsed), data (the case file), answer, reference answer,
              check (the full CheckResult), and second_reference when tool agreement ran.
              Anyone holding the same files can recompute them.
  versions    the system under test (model, harness), the case, assay-grid and the reference
              tool with their versions.
  condition   the change studied (case, study type, new load MW, bus).
  verdict     passed = True only for "pass". For the three verdicts that say nothing about the
              system under test (tool_mismatch, reference_failed, out_of_scope), cause is the
              verdict: counts_toward_rate() leaves them out of failure rates.
  items       one row per compared constraint: missed, extra, borderline, contested (two
              reference tools disagree: not judged), or matched with its loading margin
              (tolerance - error, in percentage points).

The trial id is made from the hashes, so sealing the same check twice is refused (DuckDB)
or ignored (Postgres), never counted twice.
"""

from __future__ import annotations

import hashlib
import json
from importlib.metadata import version
from pathlib import Path
from typing import Any, Literal

from assay_core.record.trial import Trial, TrialItem
from assay_grid.answer import Constraint, StudyAnswer
from assay_grid.check import CheckResult
from assay_grid.matpower import case_hash
from assay_grid.study import Study

NO_VERDICT = frozenset({"tool_mismatch", "reference_failed", "out_of_scope"})


def sha256_of(data: Any) -> str:
    """SHA-256 of a pydantic model or plain data, as canonical JSON (sorted keys)."""
    if hasattr(data, "model_dump"):
        data = data.model_dump(mode="json")
    text = json.dumps(data, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def answer_hash(answer: StudyAnswer) -> str:
    """Hash of what the answer says, independent of the order constraints were listed in."""
    data = answer.model_dump(mode="json")
    data["constraints"] = sorted(
        data["constraints"], key=lambda c: json.dumps(c, sort_keys=True)
    )
    data.pop(
        "extensions", None
    )  # timings and tool notes: not part of the answer itself
    return sha256_of(data)


def check_hash(result: CheckResult) -> str:
    """Hash of the verdict and its details. The reference's measured run time is left
    out: it changes on every run, and the same check must give the same hash."""
    data = result.model_dump(mode="json")
    data.get("reference", {}).pop("seconds_per_run", None)
    data.get("second_reference", {}).pop("seconds_per_run", None)
    return sha256_of(data)


def counts_toward_rate(trial: Trial) -> bool:
    """False for checks that gave no verdict on the system under test."""
    return trial.cause not in NO_VERDICT


def _label(c: Constraint) -> str:
    return f"{c.monitored}|{c.outage}"


def _items(
    result: CheckResult,
    answer: StudyAnswer,
    reference: StudyAnswer | None,
    tol_pp: float,
) -> list[TrialItem]:
    items = [
        TrialItem(item_id=f"missed:{_label(c)}", passed=False) for c in result.missed
    ]
    items += [
        TrialItem(item_id=f"extra:{_label(c)}", passed=False) for c in result.extra
    ]
    items += [
        TrialItem(item_id=f"borderline_missed:{_label(c)}", passed=True)
        for c in result.borderline_missed
    ]
    items += [
        TrialItem(item_id=f"borderline_extra:{_label(c)}", passed=True)
        for c in result.borderline_extra
    ]
    items += [
        TrialItem(item_id=f"contested:{_label(c)}", passed=True)
        for c in result.contested
    ]
    if reference is not None:
        ans = answer.by_key()
        for key, ref_c in reference.by_key().items():
            if key in ans:
                margin = tol_pp - abs(ans[key].loading_pct - ref_c.loading_pct)
                items.append(
                    TrialItem(
                        item_id=f"loading:{_label(ref_c)}",
                        passed=margin >= 0,
                        margin=round(margin, 4),
                    )
                )
    return sorted(items, key=lambda i: i.item_id)


def to_trial(
    study: Study,
    answer: StudyAnswer,
    result: CheckResult,
    case_path: Path,
    *,
    reference: StudyAnswer | None = None,
    second_reference: StudyAnswer | None = None,
    campaign_id: str,
    purpose: Literal["search", "confirm", "estimate"] = "estimate",
    tokens: int | None = None,
    cost_gbp: float | None = None,
) -> tuple[Trial, list[TrialItem]]:
    if result.study_id != study.study_id or answer.study_id != study.study_id:
        raise ValueError("study, answer and check result are for different studies")
    hashes = {
        "study": sha256_of(study),
        "data": case_hash(case_path),
        "answer": answer_hash(answer),
        "check": check_hash(result),
    }
    if reference is not None:
        hashes["reference"] = answer_hash(reference)
    if second_reference is not None:
        hashes["second_reference"] = answer_hash(second_reference)

    ref = result.reference
    tool = f"{ref.get('tool', 'none')} {ref.get('tool_version', '')}".strip()
    if result.second_reference:
        second = result.second_reference
        tool += f"; {second.get('tool', '')} {second.get('tool_version', '')}".rstrip()
    cause = None
    if result.verdict in NO_VERDICT:
        cause = result.verdict
    elif result.verdict == "fail":
        parts = [
            name
            for name, bad in (
                ("missed", result.missed),
                ("extra", result.extra),
                ("loading", result.loading_out_of_tolerance),
                ("unsolved", result.unsolved_by_answer),
            )
            if bad
        ]
        cause = ";".join(parts) or None

    seconds = None
    if reference is not None and "seconds" in reference.extensions:
        seconds = float(reference.extensions["seconds"])
    system = answer.system
    trial_id = f"{study.study_id}:{sha256_of(hashes)[:16]}"
    trial = Trial(
        trial_id=trial_id,
        campaign_id=campaign_id,
        purpose=purpose,
        model_version=system.model or system.name,
        harness_version=system.harness or system.platform or "none",
        environment_version=f"{case_path.name} sha256:{hashes['data'][:12]}",
        checker_version=f"assay-grid {version('assay-grid')}; {tool}",
        condition={
            "case": study.case,
            "study_type": study.study_type,
            "new_load_mw": study.change.new_load_mw,
            "bus": study.change.bus,
        },
        env_seed=0,
        sampler="fixed",
        passed=result.verdict == "pass",
        severity=float(len(result.missed)),  # missed overloads: the safety count
        cause=cause,
        tokens=tokens,
        seconds=seconds,
        cost=cost_gbp,
        currency="GBP" if cost_gbp is not None else None,
        hashes=hashes,
    )
    items = _items(result, answer, reference, study.tolerances.loading_pct_points)
    return trial, items
