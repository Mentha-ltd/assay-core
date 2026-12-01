"""Step 2: one Trial row per trial, stored in the same sealed record as claims."""

import pytest
from pydantic import ValidationError
from test_ledger_models import pillswood_claim

from assay_core.record.models import Claim
from assay_core.record.store import Ledger
from assay_core.record.trial import Trial, TrialItem


def a_trial(**change) -> Trial:
    fields = {
        "trial_id": "camp1-0001",
        "campaign_id": "camp1",
        "purpose": "estimate",
        "model_version": "model-a",
        "harness_version": "harness-1",
        "environment_version": "toy-tank-0.1",
        "checker_version": "kit-0.1",
        "condition": {"start_level_pct": 20.0, "scenario": "dry-week"},
        "env_seed": 42,
        "agent_seed": None,
        "sampler": "random",
        "passed": False,
        "margin": -1.5,
        "tokens": 1200,
        "seconds": 3.4,
        "cost": 0.02,
        "currency": "GBP",
    }
    fields.update(change)
    return Trial(**fields)


ITEMS = (
    TrialItem(item_id="level_max", passed=True, margin=4.0),
    TrialItem(item_id="level_min", passed=False, margin=-1.5),
)


@pytest.fixture
def ledger(tmp_path):
    led = Ledger(tmp_path / "ledger.duckdb")
    yield led
    led.close()


def test_trial_is_stored_and_read_back_identical(ledger):
    trial = a_trial()
    ledger.add_trial(trial, ITEMS)
    assert ledger.get_trial(trial.trial_id) == trial
    assert ledger.trial_items(trial.trial_id) == list(ITEMS)
    assert ledger.verify().ok


def test_a_trial_is_written_once(ledger):
    ledger.add_trial(a_trial())
    with pytest.raises(ValueError, match="already exists"):
        ledger.add_trial(a_trial(passed=True))


def test_editing_a_trial_afterwards_is_caught(ledger):
    ledger.add_trial(a_trial(), ITEMS)
    ledger.con.execute("UPDATE trials SET passed = true")
    assert any("trial" in p and "changed" in p for p in ledger.verify().problems)


def test_editing_an_item_afterwards_is_caught(ledger):
    ledger.add_trial(a_trial(), ITEMS)
    ledger.con.execute(
        "UPDATE trial_items SET passed = true WHERE item_id = 'level_min'"
    )
    assert any("trial_item" in p and "changed" in p for p in ledger.verify().problems)


def test_deleting_a_trial_is_caught(ledger):
    ledger.add_trial(a_trial())
    ledger.con.execute("DELETE FROM trials")
    assert any("missing" in p for p in ledger.verify().problems)


def test_claims_and_trials_share_one_chain(ledger):
    ledger.add_claim(Claim(**pillswood_claim()))
    ledger.add_trial(a_trial(), ITEMS)
    report = ledger.verify()
    assert report.ok, report.problems
    assert report.entries == 4  # 1 claim + 1 trial + 2 items


def test_condition_holds_numbers_and_categories():
    t = a_trial(condition={"spike_gbp_mwh": 500, "line_out": "L12"})
    assert t.condition == {"spike_gbp_mwh": 500, "line_out": "L12"}
    with pytest.raises(ValidationError):
        a_trial(condition={"flag": True})
    with pytest.raises(ValidationError):
        a_trial(condition={"many": [1, 2]})


def test_cost_needs_a_currency():
    with pytest.raises(ValidationError, match="currency"):
        a_trial(currency=None)
    assert a_trial(cost=None, currency=None).cost is None


def test_weight_must_be_positive_and_purpose_known():
    with pytest.raises(ValidationError):
        a_trial(weight=0)
    with pytest.raises(ValidationError):
        a_trial(purpose="guess")
