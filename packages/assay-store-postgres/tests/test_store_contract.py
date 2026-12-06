"""Step 9: the shared record contract. Every test runs on DuckDB and on Postgres."""

import pytest
from store_examples import ITEMS, example_claim, example_trial


def tamper(store, sql_duckdb: str, kind: str, key: str, field: str, value) -> None:
    """Change one stored value behind the store's back, the way an insider could."""
    if hasattr(store, "con"):  # DuckDB
        store.con.execute(sql_duckdb)
        return
    import psycopg
    from psycopg.types.json import Jsonb

    with psycopg.connect(store.log.dsn) as conn, conn.transaction():
        conn.execute(
            "ALTER TABLE ledger_events DISABLE TRIGGER ledger_events_no_change"
        )
        conn.execute(
            "UPDATE ledger_events SET payload = jsonb_set(payload, %s, %s) "
            "WHERE tenant = %s AND kind = %s AND record_key = %s",
            ([field], Jsonb(value), store.log.tenant, kind, key),
        )
        conn.execute("ALTER TABLE ledger_events ENABLE TRIGGER ledger_events_no_change")


def test_claim_is_read_back_identical(store):
    claim = example_claim()
    store.add_claim(claim)
    assert store.get_claim(claim.claim_id) == claim
    assert store.verify().ok


def test_a_different_claim_under_the_same_id_is_refused(store):
    store.add_claim(example_claim())
    with pytest.raises(ValueError, match="already exists"):
        store.add_claim(example_claim(point=9999.0))
    assert store.get_claim("example-claim-001").point == 4000.0


def test_missing_records_raise_key_error(store):
    with pytest.raises(KeyError):
        store.get_claim("nope")
    with pytest.raises(KeyError):
        store.get_trial("nope")


def test_resolution_versions(store):
    store.add_claim(example_claim())
    first = store.resolve("example-claim-001", 4100.0, "truth-1")
    again = store.resolve("example-claim-001", 4100.0, "truth-1")
    corrected = store.resolve("example-claim-001", 4200.0, "truth-2")
    assert again == first
    assert (first.resolution_version, corrected.resolution_version) == (1, 2)
    assert store.count_resolutions("example-claim-001") == 2
    assert store.latest_resolution("example-claim-001") == corrected
    with pytest.raises(ValueError, match="not repeatable"):
        store.resolve("example-claim-001", 1.0, "truth-2")
    assert store.verify().ok


def test_trial_and_items_are_read_back_identical(store):
    trial = example_trial()
    store.add_trial(trial, ITEMS)
    assert store.get_trial(trial.trial_id) == trial
    assert store.trial_items(trial.trial_id) == list(ITEMS)
    assert store.verify().ok


def test_a_different_trial_under_the_same_id_is_refused(store):
    store.add_trial(example_trial(), ITEMS)
    with pytest.raises(ValueError):
        store.add_trial(example_trial(passed=True), ITEMS)
    assert store.get_trial("camp1-0001").passed is False


def test_repeated_items_are_refused_and_nothing_is_written(store):
    item = ITEMS[0]
    with pytest.raises(ValueError):
        store.add_trial(example_trial(), (item, item))
    with pytest.raises(KeyError):
        store.get_trial("camp1-0001")


def test_a_changed_claim_is_detected(store):
    store.add_claim(example_claim())
    tamper(
        store,
        "UPDATE claims SET point = 1 WHERE claim_id = 'example-claim-001'",
        "claim",
        "example-claim-001",
        "point",
        1.0,
    )
    report = store.verify()
    assert not report.ok
    assert any("changed" in p for p in report.problems)


def test_a_changed_trial_verdict_is_detected(store):
    store.add_trial(example_trial(), ITEMS)
    tamper(
        store,
        "UPDATE trials SET passed = true WHERE trial_id = 'camp1-0001'",
        "trial",
        "camp1-0001",
        "passed",
        True,
    )
    assert not store.verify().ok


def test_a_published_head_still_verifies_as_the_record_grows(store):
    store.add_claim(example_claim())
    published = store.head()
    store.add_trial(example_trial(), ITEMS)
    assert store.head() != published
    assert store.verify(expected_head=published).ok
    assert not store.verify(expected_head="f" * 64).ok


def test_trial_hashes_are_read_back_and_sealed(store):
    hashes = {"study": "a" * 64, "data": "b" * 64}
    store.add_trial(example_trial(hashes=hashes), ITEMS)
    assert store.get_trial("camp1-0001").hashes == hashes
    assert store.verify().ok
    tamper(
        store,
        'UPDATE trials SET hashes = \'{"data": "' + "c" * 64 + "\"}' "
        "WHERE trial_id = 'camp1-0001'",
        "trial",
        "camp1-0001",
        "hashes",
        {"data": "c" * 64},
    )
    assert not store.verify().ok
