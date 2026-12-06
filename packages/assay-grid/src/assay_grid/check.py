"""The check: compare an answer with the reference and give a verdict.

    compare(study, reference, answer)   -> CheckResult   (pure: two answers in, verdict out)
    verify(study, answer, case, tool)   -> CheckResult   (runs the reference first)

Matching is by (outage, monitored line), physical identity only. Then:

  missed   in the reference, not in the answer      safety error: an overload nobody plans for
  extra    in the answer, not in the reference      money error: upgrades paid for nothing
  loading  in both, loading differs by more than tolerances.loading_pct_points

Near the limit two correct tools can disagree by a fraction of a percent. A missed or extra
constraint whose loading is within loading_pct_points of the limit is "borderline": it is
reported, but not counted as missed or extra.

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

from assay_grid.answer import Constraint, Outage, StudyAnswer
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
    reference: dict[str, Any] = Field(default_factory=dict)  # what ran, for the record

    def summary(self) -> str:
        return (
            f"{self.study_id}: {self.verdict.upper()} | matched {self.matched}, "
            f"missed {len(self.missed)} (+{len(self.borderline_missed)} borderline), "
            f"extra {len(self.extra)} (+{len(self.borderline_extra)} borderline), "
            f"max loading error {self.max_loading_error_pp:.2f} pp"
        )


def _borderline(c: Constraint, study: Study) -> bool:
    limit = study.rules.overload_above_pct
    return c.loading_pct <= limit + study.tolerances.loading_pct_points


def compare(study: Study, reference: StudyAnswer, answer: StudyAnswer) -> CheckResult:
    """Compare an answer with a reference answer for the same study."""
    for name, a in (("reference", reference), ("answer", answer)):
        if a.study_id != study.study_id:
            raise ValueError(
                f"{name} is for study {a.study_id!r}, not {study.study_id!r}"
            )
    tol = study.tolerances
    info = dict(reference.extensions.get("reference", {}))

    if reference.unknown_outages:
        return CheckResult(
            study_id=study.study_id,
            verdict="reference_failed",
            reasons=[
                f"reference could not solve {len(reference.unknown_outages)} outages"
            ],
            unsolved_by_reference=len(reference.unknown_outages),
            reference=info,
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
        reference=info,
    )


class ReferenceTool(Protocol):
    """Anything that can run the reference study: pypowsybl today, others later."""

    @property
    def info(self) -> ReferenceInfo: ...

    def run(self, study: Study, case_path: Path) -> StudyAnswer: ...


def tools_agree(study: Study, first: StudyAnswer, second: StudyAnswer) -> bool:
    """Two reference tools agree if each passes as the other's answer."""
    return compare(study, first, second).verdict == "pass"


def verify(
    study: Study,
    answer: StudyAnswer,
    case_path: Path,
    tool: ReferenceTool,
    second_tool: ReferenceTool | None = None,
) -> CheckResult:
    """Run the reference (and, if given, a second tool), then compare."""
    from assay_grid.ref_pypowsybl import OutOfScopeError

    try:
        reference = tool.run(study, case_path)
    except OutOfScopeError as exc:
        return CheckResult(
            study_id=study.study_id,
            verdict="out_of_scope",
            reasons=[str(exc)],
            reference=tool.info.model_dump(mode="json"),
        )
    except Exception as exc:  # noqa: BLE001 - any crash of the reference is its failure
        return CheckResult(
            study_id=study.study_id,
            verdict="reference_failed",
            reasons=[f"{type(exc).__name__}: {exc}"],
            reference=tool.info.model_dump(mode="json"),
        )
    if second_tool is not None:
        second = second_tool.run(study, case_path)
        if not tools_agree(study, reference, second):
            return CheckResult(
                study_id=study.study_id,
                verdict="tool_mismatch",
                reasons=[f"{tool.info.name} and {second_tool.info.name} disagree"],
                reference=dict(reference.extensions.get("reference", {})),
            )
    return compare(study, reference, answer)


__all__ = [
    "CheckResult",
    "ReferenceTool",
    "Verdict",
    "compare",
    "tools_agree",
    "verify",
]
