"""The check: compare an answer with the reference and give a verdict.

    compare(study, reference, answer)   -> CheckResult   (pure: two answers in, verdict out)
    verify(study, answer, case, tool)   -> CheckResult   (runs the reference first)
    verify(..., second_tool=other)      -> CheckResult   (two tools: tool agreement first)

Matching is by (outage, monitored line), physical identity only. Then:

  missed   in the reference, not in the answer      safety error: an overload nobody plans for
  extra    in the answer, not in the reference      money error: upgrades paid for nothing
  loading  in both, loading differs by more than tolerances.loading_pct_points

Near the limit two correct tools can disagree by a fraction of a percent. A missed or extra
constraint whose loading is within loading_pct_points of the limit is "borderline": it is
reported, but not counted as missed or extra.

Tool agreement. With a second reference tool, every constraint the two tools disagree on is
"contested": one tool has it and the other does not, or their loadings differ by more than
loading_pct_points, or it sits under an outage only one tool could solve. Contested
constraints are left out of the verdict and reported, so the system under test is judged
only on what both tools confirm. If more are contested than tolerances.max_contested, the
whole case is "tool_mismatch".

Five verdicts:
  pass             within all tolerances
  fail             missed, extra or loading error beyond tolerance, or outages left unsolved
  tool_mismatch    a second reference tool disagrees with the first: never counted against
                   the system under test
  reference_failed the reference could not solve some outages, or crashed: no verdict on the
                   answer
  out_of_scope     the reference cannot run this study type
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field

from assay_grid.answer import BranchKey, Constraint, Outage, StudyAnswer
from assay_grid.capabilities import ReferenceInfo
from assay_grid.study import Study

Verdict = Literal["pass", "fail", "tool_mismatch", "reference_failed", "out_of_scope"]


class CheckResult(BaseModel):
    study_id: str
    verdict: Verdict
    reasons: list[str] = Field(default_factory=list)
    missed: list[Constraint] = Field(default_factory=list)
    extra: list[Constraint] = Field(default_factory=list)
    borderline_missed: list[Constraint] = Field(default_factory=list)
    borderline_extra: list[Constraint] = Field(default_factory=list)
    matched: int = 0
    loading_out_of_tolerance: int = 0
    max_loading_error_pp: float = 0.0
    unsolved_by_answer: int = 0  # outages the system under test left unknown
    unsolved_by_reference: int = 0
    contested: list[Constraint] = Field(
        default_factory=list
    )  # tools disagree: not judged
    excused_outages: int = 0  # outages only one reference tool could solve
    reference: dict[str, Any] = Field(default_factory=dict)  # what ran, for the record
    second_reference: dict[str, Any] = Field(default_factory=dict)

    def summary(self) -> str:
        return (
            f"{self.study_id}: {self.verdict.upper()} | matched {self.matched}, "
            f"missed {len(self.missed)} (+{len(self.borderline_missed)} borderline), "
            f"extra {len(self.extra)} (+{len(self.borderline_extra)} borderline), "
            f"max loading error {self.max_loading_error_pp:.2f} pp"
            + (f", contested {len(self.contested)}" if self.contested else "")
        )


def _borderline(c: Constraint, study: Study) -> bool:
    limit = study.rules.overload_above_pct
    return c.loading_pct <= limit + study.tolerances.loading_pct_points


def compare(
    study: Study,
    reference: StudyAnswer,
    answer: StudyAnswer,
    *,
    contested: frozenset[Key] = frozenset(),
    excused_outages: frozenset[Outage] = frozenset(),
) -> CheckResult:
    """Compare an answer with a reference answer for the same study.

    contested and excused_outages come from tool agreement (disagreements()): those
    constraints and outages are left out of the verdict."""
    for name, a in (("reference", reference), ("answer", answer)):
        if a.study_id != study.study_id:
            raise ValueError(
                f"{name} is for study {a.study_id!r}, not {study.study_id!r}"
            )
    tol = study.tolerances
    info = dict(reference.extensions.get("reference", {}))

    ref_unsolved = reference.unknown_outages - excused_outages
    if ref_unsolved:
        return CheckResult(
            study_id=study.study_id,
            verdict="reference_failed",
            reasons=[f"reference could not solve {len(ref_unsolved)} outages"],
            unsolved_by_reference=len(ref_unsolved),
            reference=info,
        )

    def judged(c: Constraint) -> bool:
        return c.key not in contested and c.outage not in excused_outages

    shown = {c.key: c for c in (*reference.constraints, *answer.constraints)}
    contested_list = sorted(
        (shown[k] for k in contested if k in shown), key=lambda c: str(c.key)
    )
    reference = reference.model_copy(
        update={
            "constraints": [c for c in reference.constraints if judged(c)],
            "unknown_outages": frozenset(),
        }
    )
    answer = answer.model_copy(
        update={
            "constraints": [c for c in answer.constraints if judged(c)],
            "unknown_outages": answer.unknown_outages - excused_outages,
        }
    )

    ref = reference.by_key()
    ans = answer.by_key()
    unsolved: frozenset[Outage] = answer.unknown_outages

    missed, b_missed, extra, b_extra = [], [], [], []
    for key, c in sorted(ref.items(), key=lambda kv: str(kv[1].monitored)):
        if key in ans:
            continue
        if c.outage in unsolved:
            missed.append(c)  # an unsolved outage is never "no overload"
        elif _borderline(c, study):
            b_missed.append(c)
        else:
            missed.append(c)
    for key, c in sorted(ans.items(), key=lambda kv: str(kv[1].monitored)):
        if key in ref:
            continue
        (b_extra if _borderline(c, study) else extra).append(c)

    errors = [
        abs(ans[k].loading_pct - ref[k].loading_pct) for k in ref.keys() & ans.keys()
    ]
    out_of_tol = sum(e > tol.loading_pct_points for e in errors)

    reasons = []
    if len(missed) > tol.max_missed:
        reasons.append(f"missed {len(missed)} > allowed {tol.max_missed}")
    if len(extra) > tol.max_extra:
        reasons.append(f"extra {len(extra)} > allowed {tol.max_extra}")
    if out_of_tol:
        reasons.append(
            f"{out_of_tol} loadings differ by more than {tol.loading_pct_points} pp"
        )
    if unsolved:
        reasons.append(f"answer left {len(unsolved)} outages unsolved")

    return CheckResult(
        study_id=study.study_id,
        verdict="fail" if reasons else "pass",
        reasons=reasons,
        missed=missed,
        extra=extra,
        borderline_missed=b_missed,
        borderline_extra=b_extra,
        matched=len(errors),
        loading_out_of_tolerance=out_of_tol,
        max_loading_error_pp=round(max(errors, default=0.0), 4),
        unsolved_by_answer=len(unsolved),
        contested=contested_list,
        excused_outages=len(excused_outages),
        reference=info,
    )


Key = tuple[Outage, BranchKey]


def disagreements(
    study: Study, first: StudyAnswer, second: StudyAnswer
) -> tuple[frozenset[Key], frozenset[Outage]]:
    """Where two reference tools disagree: (contested constraints, excused outages).

    Excused outages are those only one tool could solve. Constraints near the limit
    (borderline) are not contested: the check already allows for them."""
    excused = first.unknown_outages ^ second.unknown_outages
    a, b = first.by_key(), second.by_key()
    tol = study.tolerances.loading_pct_points
    contested = set()
    for key in a.keys() | b.keys():
        c = a.get(key) or b[key]
        if c.outage in excused:
            continue  # the whole outage is excused
        if key in a and key in b:
            if abs(a[key].loading_pct - b[key].loading_pct) > tol:
                contested.add(key)
        elif not _borderline(c, study):
            contested.add(key)
    return frozenset(contested), frozenset(excused)


class ReferenceTool(Protocol):
    """Anything that can run the reference study: pypowsybl today, others later."""

    @property
    def info(self) -> ReferenceInfo: ...

    def run(self, study: Study, case_path: Path) -> StudyAnswer: ...


def tools_agree(study: Study, first: StudyAnswer, second: StudyAnswer) -> bool:
    """True if two reference tools agree on every constraint and every outage."""
    contested, excused = disagreements(study, first, second)
    return not contested and not excused


def run_references(
    study: Study,
    case_path: Path,
    tool: ReferenceTool,
    second_tool: ReferenceTool | None = None,
) -> tuple[StudyAnswer | None, StudyAnswer | None, CheckResult | None]:
    """Run the reference tool(s). Returns (first, second, early result): the early result
    is set, and the answers are None, if a tool cannot run the study or crashes."""
    from assay_grid.ref_pypowsybl import OutOfScopeError

    answers = []
    for t in (tool, second_tool):
        if t is None:
            answers.append(None)
            continue
        try:
            answers.append(t.run(study, case_path))
        except OutOfScopeError as exc:
            verdict, reason = "out_of_scope", str(exc)
        except Exception as exc:  # noqa: BLE001 - any crash of a reference is its failure
            verdict, reason = "reference_failed", f"{type(exc).__name__}: {exc}"
        else:
            continue
        return (
            None,
            None,
            CheckResult(
                study_id=study.study_id,
                verdict=verdict,
                reasons=[f"{t.info.name}: {reason}"],
                reference=tool.info.model_dump(mode="json"),
            ),
        )
    return answers[0], answers[1], None


def judge(
    study: Study,
    answer: StudyAnswer,
    first: StudyAnswer,
    second: StudyAnswer | None = None,
) -> CheckResult:
    """Compare the answer with the reference; with a second reference, tool agreement
    first."""
    if second is None:
        return compare(study, first, answer)
    contested, excused = disagreements(study, first, second)
    both_failed = first.unknown_outages & second.unknown_outages
    limit = study.tolerances.max_contested
    second_info = dict(second.extensions.get("reference", {}))
    if limit is not None and len(contested) > limit:
        return CheckResult(
            study_id=study.study_id,
            verdict="tool_mismatch",
            reasons=[f"tools disagree on {len(contested)} constraints > {limit}"],
            contested=sorted(
                ((first.by_key() | second.by_key())[k] for k in contested),
                key=lambda c: str(c.key),
            ),
            reference=dict(first.extensions.get("reference", {})),
            second_reference=second_info,
        )
    reference = first.model_copy(
        update={"unknown_outages": first.unknown_outages | both_failed}
    )
    result = compare(
        study, reference, answer, contested=contested, excused_outages=excused
    )
    return result.model_copy(update={"second_reference": second_info})


def verify(
    study: Study,
    answer: StudyAnswer,
    case_path: Path,
    tool: ReferenceTool,
    second_tool: ReferenceTool | None = None,
) -> CheckResult:
    """Run the reference (and, if given, a second tool), then judge."""
    first, second, early = run_references(study, case_path, tool, second_tool)
    if early is not None:
        return early
    assert first is not None
    result = judge(study, answer, first, second)
    if second_tool is not None and not result.second_reference:
        info = second_tool.info.model_dump(mode="json")
        result = result.model_copy(update={"second_reference": info})
    return result


__all__ = [
    "CheckResult",
    "ReferenceTool",
    "Verdict",
    "compare",
    "disagreements",
    "judge",
    "run_references",
    "tools_agree",
    "verify",
]
