"""Step 12b-3: the check. Answers are built by hand so each rule is tested alone."""

from pathlib import Path

import pytest
from assay_grid import BranchKey, Constraint, Outage, ReferenceInfo, StudyAnswer
from assay_grid.check import compare, tools_agree, verify
from assay_grid.study import Study
from grid_examples import DATA, SYSTEM

STUDY = Study(
    study_id="s1",
    case="pglib118",
    study_type="dc_n1_thermal",
    change={"new_load_mw": 200.0, "bus": 59},
    tolerances={"max_missed": 0, "max_extra": 0, "loading_pct_points": 1.0},
)


def _c(outage: tuple[int, int], line: tuple[int, int], pct: float) -> Constraint:
    return Constraint(
        outage=Outage(branches=frozenset({BranchKey(a=outage[0], b=outage[1])})),
        monitored=BranchKey(a=line[0], b=line[1]),
        loading_pct=pct,
    )


def _answer(*constraints: Constraint, unknown=()) -> StudyAnswer:
    return StudyAnswer(
        study_id="s1",
        system=SYSTEM,
        constraints=list(constraints),
        unknown_outages=frozenset(
            Outage(branches=frozenset({BranchKey(a=a, b=b)})) for a, b in unknown
        ),
    )


A = _c((1, 2), (3, 4), 120.0)
B = _c((5, 6), (7, 8), 110.0)
REF = _answer(A, B)


def test_same_answer_passes():
    result = compare(STUDY, REF, _answer(A, B))
    assert result.verdict == "pass"
    assert result.matched == 2
    assert result.reasons == []


def test_line_direction_does_not_matter():
    flipped = _c((2, 1), (4, 3), 120.0)
    assert compare(STUDY, REF, _answer(flipped, B)).verdict == "pass"


def test_missed_overload_is_a_safety_fail():
    result = compare(STUDY, REF, _answer(A))
    assert result.verdict == "fail"
    assert result.missed == [B]
    assert result.extra == []
    assert "missed 1" in result.reasons[0]


def test_extra_overload_is_a_money_fail():
    c = _c((9, 10), (11, 12), 130.0)
    result = compare(STUDY, REF, _answer(A, B, c))
    assert result.verdict == "fail"
    assert result.extra == [c]
    assert result.missed == []


def test_tolerance_allows_some_extra():
    c = _c((9, 10), (11, 12), 130.0)
    loose = STUDY.model_copy(
        update={"tolerances": STUDY.tolerances.model_copy(update={"max_extra": 1})}
    )
    assert compare(loose, REF, _answer(A, B, c)).verdict == "pass"


def test_loading_error_beyond_tolerance_fails():
    result = compare(STUDY, REF, _answer(_c((1, 2), (3, 4), 122.0), B))
    assert result.verdict == "fail"
    assert result.loading_out_of_tolerance == 1
    assert result.max_loading_error_pp == pytest.approx(2.0)


def test_loading_error_within_tolerance_passes():
    result = compare(STUDY, REF, _answer(_c((1, 2), (3, 4), 120.6), B))
    assert result.verdict == "pass"
    assert result.max_loading_error_pp == pytest.approx(0.6)


def test_borderline_disagreement_reported_not_counted():
    near = _c((5, 6), (13, 14), 100.4)  # 0.4 pp over the limit, tolerance 1 pp
    result = compare(STUDY, _answer(A, B, near), _answer(A, B))
    assert result.verdict == "pass"
    assert result.borderline_missed == [near]
    other = _c((5, 6), (15, 16), 100.8)
    result = compare(STUDY, REF, _answer(A, B, other))
    assert result.verdict == "pass"
    assert result.borderline_extra == [other]


def test_unsolved_outage_in_answer_is_never_clean():
    result = compare(STUDY, REF, _answer(A, unknown=[(5, 6)]))
    assert result.verdict == "fail"
    assert result.missed == [B]
    assert result.unsolved_by_answer == 1


def test_unsolved_outage_with_no_overload_still_fails_as_incomplete():
    result = compare(STUDY, REF, _answer(A, B, unknown=[(20, 21)]))
    assert result.verdict == "fail"
    assert "unsolved" in result.reasons[0]


def test_reference_that_failed_gives_no_verdict_on_the_answer():
    broken = _answer(A, unknown=[(5, 6)])
    result = compare(STUDY, broken, _answer(A, B))
    assert result.verdict == "reference_failed"
    assert result.unsolved_by_reference == 1


def test_answer_for_another_study_refused():
    other = REF.model_copy(update={"study_id": "s2"})
    with pytest.raises(ValueError, match="s2"):
        compare(STUDY, REF, other)


def test_summary_line():
    line = compare(STUDY, REF, _answer(A)).summary()
    assert line.startswith("s1: FAIL") and "missed 1" in line


# --- verify: the reference is run first ----------------------------------------------


class FakeTool:
    def __init__(self, answer: StudyAnswer | Exception, name: str = "fake") -> None:
        self._answer = answer
        self._name = name

    @property
    def info(self) -> ReferenceInfo:
        return ReferenceInfo(
            name=self._name,
            tool="fake",
            tool_version="0",
            capabilities={"dc_power_flow", "contingency_n1", "thermal_limits"},
            cost_gbp_per_run=0.0,
            seconds_per_run=0.1,
        )

    def run(self, study: Study, case_path: Path) -> StudyAnswer:
        if isinstance(self._answer, Exception):
            raise self._answer
        return self._answer


def test_verify_passes_and_fails_through_the_tool():
    assert verify(STUDY, _answer(A, B), Path("x"), FakeTool(REF)).verdict == "pass"
    assert verify(STUDY, _answer(A), Path("x"), FakeTool(REF)).verdict == "fail"


def test_reference_crash_is_reference_failed():
    result = verify(STUDY, REF, Path("x"), FakeTool(RuntimeError("solver died")))
    assert result.verdict == "reference_failed"
    assert "solver died" in result.reasons[0]


def test_tools_disagree_constraint_is_contested_not_blamed():
    second = FakeTool(_answer(A), name="other")  # the second tool does not see B
    result = verify(STUDY, _answer(A), Path("x"), FakeTool(REF), second_tool=second)
    assert result.verdict == "pass"  # the answer is judged only on A
    assert result.contested == [B]
    assert result.second_reference["name"] == "other"
    assert tools_agree(STUDY, REF, REF)
    assert not tools_agree(STUDY, REF, _answer(A))


def test_too_many_contested_gives_tool_mismatch_not_fail():
    strict = STUDY.model_copy(
        update={"tolerances": STUDY.tolerances.model_copy(update={"max_contested": 0})}
    )
    second = FakeTool(_answer(A), name="other")
    result = verify(strict, _answer(A), Path("x"), FakeTool(REF), second_tool=second)
    assert result.verdict == "tool_mismatch"
    assert result.contested == [B]


def test_ai_error_on_an_agreed_line_still_fails_with_two_tools():
    second = FakeTool(_answer(A), name="other")  # tools disagree on B only
    result = verify(STUDY, _answer(B), Path("x"), FakeTool(REF), second_tool=second)
    assert result.verdict == "fail"  # A is agreed by both tools and was missed
    assert result.missed == [A]


def test_tools_differ_in_loading_beyond_tolerance_is_contested():
    second = FakeTool(_answer(A, _c((5, 6), (7, 8), 113.0)), name="other")
    result = verify(STUDY, _answer(A), Path("x"), FakeTool(REF), second_tool=second)
    assert result.contested == [B]


def test_outage_only_one_tool_solved_is_excused():
    second = FakeTool(_answer(A, unknown=[(5, 6)]), name="other")
    result = verify(
        STUDY, _answer(A, unknown=[(5, 6)]), Path("x"), FakeTool(REF), second
    )
    assert result.verdict == "pass"
    assert result.excused_outages == 1


def test_outage_neither_tool_solved_is_reference_failed():
    broken = _answer(A, unknown=[(5, 6)])
    result = verify(
        STUDY, _answer(A), Path("x"), FakeTool(broken), FakeTool(broken, name="b")
    )
    assert result.verdict == "reference_failed"


def test_second_tool_crash_is_reference_failed_not_an_error():
    crash = FakeTool(RuntimeError("licence server down"), name="other")
    result = verify(STUDY, _answer(A, B), Path("x"), FakeTool(REF), second_tool=crash)
    assert result.verdict == "reference_failed"
    assert "other" in result.reasons[0] and "licence" in result.reasons[0]


# --- end to end on PGLib IEEE 118 -------------------------------------------------------


def test_end_to_end_on_pglib118():
    pytest.importorskip("pypowsybl")
    from assay_grid.ref_pypowsybl import PypowsyblDC

    case = DATA / "pglib_opf_case118_ieee.m"
    study = STUDY.model_copy(update={"study_id": "pglib118-200mw-bus59"})
    tool = PypowsyblDC()
    perfect = tool.run(study, case)
    assert verify(study, perfect, case, tool).verdict == "pass"

    # an "agent" that drops the worst overload: Assay must catch it as a missed constraint
    worst = max(perfect.constraints, key=lambda c: c.loading_pct)
    sloppy = perfect.model_copy(
        update={"constraints": [c for c in perfect.constraints if c != worst]}
    )
    result = verify(study, sloppy, case, tool)
    assert result.verdict == "fail"
    assert result.missed == [worst]

    # out of scope: an AC study on a DC-only tool
    ac = study.model_copy(update={"study_type": "ac_n1_thermal"})
    assert verify(ac, perfect, case, tool).verdict == "out_of_scope"
