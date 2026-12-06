"""Step 2: one Trial row per trial, stored in the same sealed record as claims."""

import pytest
from pydantic import ValidationError
from test_ledger_models import example_claim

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
    ledger.add_claim(Claim(**example_claim()))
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


# --- step 12b-4: hashes of every input and output --------------------------------------

H = "a" * 64


def test_hashes_are_stored_sealed_and_read_back(ledger):
    trial = a_trial(hashes={"study": H, "data": "b" * 64})
    ledger.add_trial(trial, ITEMS)
    assert ledger.get_trial(trial.trial_id).hashes == {"study": H, "data": "b" * 64}
    assert ledger.verify().ok


def test_a_changed_hash_is_detected(ledger):
    ledger.add_trial(a_trial(hashes={"data": H}))
    ledger.con.execute(
        'UPDATE trials SET hashes = \'{"data": "' + "c" * 64 + "\"}' "
        "WHERE trial_id = 'camp1-0001'"
    )
    assert not ledger.verify().ok


@pytest.mark.parametrize(
    "bad", [{"Data": H}, {"data": "abc"}, {"data": "A" * 64}, {"": H}]
)
def test_bad_hashes_refused(bad):
    with pytest.raises(ValidationError):
        a_trial(hashes=bad)


def test_trial_without_hashes_is_chained_as_before(ledger):
    """Chains written before the hashes column existed must still verify."""
    from assay_core.record import chain

    ledger.add_trial(a_trial())
    row = ledger.con.execute("SELECT * FROM trials").fetchone()
    names = [d[0] for d in ledger.con.description]
    old_style = {k: v for k, v in zip(names, row, strict=True) if k != "hashes"}
    stored = ledger.con.execute(
        "SELECT payload_hash FROM chain WHERE kind = 'trial'"
    ).fetchone()[0]
    assert chain.payload_hash(old_style) == stored


def test_old_ledger_file_gets_the_column(tmp_path):
    import duckdb

    from assay_core.record import store

    path = tmp_path / "old.duckdb"
    old_schema = store.SCHEMA.replace(
        "recorded_at            TIMESTAMP NOT NULL,\n"
        "    hashes                 VARCHAR NOT NULL DEFAULT '{}'",
        "recorded_at            TIMESTAMP NOT NULL",
    )
    assert "hashes" not in old_schema
    con = duckdb.connect(str(path))
    con.execute(old_schema)  # a ledger file made before this step
    con.close()
    led = Ledger(path)  # opening it adds the column
    led.add_trial(a_trial())
    assert led.get_trial("camp1-0001").hashes == {}
    assert led.verify().ok
    led.close()
