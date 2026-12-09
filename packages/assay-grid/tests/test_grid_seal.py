"""Step 12b-4: a check sealed as a trial, with the hash of every input and output."""

import subprocess
import sys

import pytest
from assay_grid import BranchKey, Outage
from assay_grid.check import CheckResult, compare
from assay_grid.seal import answer_hash, counts_toward_rate, sha256_of, to_trial
from grid_examples import DATA
from test_grid_check import REF, STUDY, A, B, _answer, _c

from assay_core.record.store import Ledger

CASE = DATA / "pglib_opf_case118_ieee.m"


@pytest.fixture
def ledger(tmp_path):
    led = Ledger(tmp_path / "ledger.duckdb")
    yield led
    led.close()


def _seal(answer, result=None, **kw):
    result = result or compare(STUDY, REF, answer)
    return to_trial(STUDY, answer, result, CASE, reference=REF, campaign_id="c1", **kw)


def test_pass_is_sealed_and_verifies(ledger):
    trial, items = _seal(_answer(A, B))
    ledger.add_trial(trial, items)
    back = ledger.get_trial(trial.trial_id)
    assert back.passed and back.cause is None
    assert set(back.hashes) == {"study", "data", "answer", "reference", "check"}
    assert [i.item_id.split(":")[0] for i in ledger.trial_items(trial.trial_id)] == [
        "loading",
        "loading",
    ]
    assert ledger.verify().ok


def test_fail_names_the_kind_of_error_and_each_item():
    c = _c((9, 10), (11, 12), 130.0)
    trial, items = _seal(_answer(A, c))
    assert not trial.passed
    assert trial.cause == "missed;extra"
    assert trial.severity == 1.0  # one missed overload
    kinds = sorted(i.item_id.split(":")[0] for i in items)
    assert kinds == ["extra", "loading", "missed"]
    assert all(not i.passed for i in items if not i.item_id.startswith("loading"))


def test_loading_margin_in_percentage_points():
    _, items = _seal(_answer(_c((1, 2), (3, 4), 120.4), B))
    margins = sorted(i.margin for i in items)
    assert margins == [pytest.approx(0.6), pytest.approx(1.0)]


def test_no_verdict_is_sealed_but_not_counted_in_rates():
    result = CheckResult(study_id="s1", verdict="tool_mismatch", reasons=["x"])
    trial, _ = _seal(_answer(A, B), result=result)
    assert trial.cause == "tool_mismatch"
    assert not counts_toward_rate(trial)
    failed, _ = _seal(_answer(A))
    assert counts_toward_rate(failed)


def test_same_check_twice_is_one_trial(ledger):
    trial, items = _seal(_answer(A, B))
    ledger.add_trial(trial, items)
    again, _ = _seal(_answer(B, A))  # same answer, listed in another order
    assert again.trial_id == trial.trial_id
    with pytest.raises(ValueError, match="already exists"):
        ledger.add_trial(again)


def test_answer_hash_ignores_order_and_tool_notes():
    one = _answer(A, B)
    two = _answer(B, A).model_copy(update={"extensions": {"seconds": 9}})
    assert answer_hash(one) == answer_hash(two)
    assert answer_hash(one) != answer_hash(_answer(A))


def test_hashes_are_the_same_in_a_new_python_process():
    """Sets have no fixed order in Python: the JSON must sort them, or hashes drift."""
    outage = Outage(branches=frozenset({BranchKey(a=1, b=2), BranchKey(a=3, b=4)}))
    code = (
        "from assay_grid import BranchKey, Outage; from assay_grid.seal import sha256_of;"
        "print(sha256_of(Outage(branches=frozenset({BranchKey(a=3, b=4),"
        " BranchKey(a=1, b=2)}))))"
    )
    other = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert other.stdout.strip() == sha256_of(outage)


def test_different_studies_refused():
    other = STUDY.model_copy(update={"study_id": "s2"})
    with pytest.raises(ValueError, match="different studies"):
        to_trial(
            other, _answer(A), compare(STUDY, REF, _answer(A)), CASE, campaign_id="c1"
        )


def test_end_to_end_check_then_seal_on_pglib118(ledger):
    pytest.importorskip("pypowsybl")
    from assay_grid.check import verify
    from assay_grid.ref_pypowsybl import PypowsyblDC

    study = STUDY.model_copy(update={"study_id": "pglib118-200mw-bus59"})
    tool = PypowsyblDC()
    reference = tool.run(study, CASE)
    worst = max(reference.constraints, key=lambda c: c.loading_pct)
    sloppy = reference.model_copy(
        update={"constraints": [c for c in reference.constraints if c != worst]}
    )
    result = verify(study, sloppy, CASE, tool)
    trial, items = to_trial(
        study, sloppy, result, CASE, reference=reference, campaign_id="pilot-dev"
    )
    ledger.add_trial(trial, items)
    assert ledger.get_trial(trial.trial_id).cause == "missed"
    assert "pypowsybl" in trial.checker_version
    assert ledger.verify().ok


def test_same_check_on_two_reference_runs_is_one_trial():
    """The reference's run time changes every run; the trial id must not."""
    pytest.importorskip("pypowsybl")
    from assay_grid.ref_pypowsybl import PypowsyblDC

    study = STUDY.model_copy(update={"study_id": "pglib118-200mw-bus59"})
    tool = PypowsyblDC()
    ids = set()
    for _ in range(2):
        reference = tool.run(study, CASE)
        result = compare(study, reference, reference)
        trial, _ = to_trial(
            study, reference, result, CASE, reference=reference, campaign_id="c1"
        )
        ids.add(trial.trial_id)
    assert len(ids) == 1
