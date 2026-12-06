"""Step 12a: a line is identified by what it is, so answers from different tools compare."""

import pytest
from assay_grid import BranchKey, Constraint, Outage, StudyAnswer
from grid_examples import SYSTEM
from pydantic import ValidationError


def k(a, b, c="1"):
    return BranchKey(a=a, b=b, circuit=c)


def con(outage, monitored, loading=110.0, **kw):
    return Constraint(
        outage=Outage(branches=frozenset({outage})),
        monitored=monitored,
        loading_pct=loading,
        **kw,
    )


def test_the_same_line_in_either_direction_is_one_line():
    assert k(59, 61) == k(61, 59)
    assert k(59, 61, " 1 ") == k(59, 61, "1")
    assert k(59, 61, "a") == k(59, 61, "A")
    assert len({k(59, 61), k(61, 59)}) == 1


def test_parallel_circuits_are_different_lines():
    assert k(59, 61, "1") != k(59, 61, "2")


@pytest.mark.parametrize(
    "bad", [{"a": 5, "b": 5}, {"a": -1, "b": 2}, {"a": 1, "b": 2, "circuit": " "}]
)
def test_impossible_branches_are_refused(bad):
    with pytest.raises(ValidationError):
        BranchKey(**bad)


def test_the_tools_outage_name_does_not_change_the_constraint():
    one = con(k(59, 61), k(59, 60), outage_label="SINGLE 59-61(1)")
    two = con(k(61, 59), k(60, 59), outage_label="c-59-61")
    assert one.key == two.key


def test_a_constraint_listed_twice_is_refused():
    c = con(k(59, 61), k(59, 60))
    with pytest.raises(ValidationError, match="listed twice"):
        StudyAnswer(
            study_id="s",
            system=SYSTEM,
            constraints=[c, c.model_copy(update={"loading_pct": 120})],
        )


@pytest.mark.parametrize("loading", [-1.0, float("nan"), float("inf")])
def test_impossible_loadings_are_refused(loading):
    with pytest.raises(ValidationError):
        con(k(59, 61), k(59, 60), loading)


def test_an_outage_cannot_be_both_unsolved_and_constrained():
    c = con(k(59, 61), k(59, 60))
    with pytest.raises(ValidationError, match="unsolved"):
        StudyAnswer(
            study_id="s", system=SYSTEM, constraints=[c], unknown_outages={c.outage}
        )
