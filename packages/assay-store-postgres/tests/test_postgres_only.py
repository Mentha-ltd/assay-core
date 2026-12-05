"""Step 9: what only the Postgres store promises: retry safety, a database-level
append-only rule, separate tenants, and a safe chain under parallel writers."""

from concurrent.futures import ThreadPoolExecutor

import psycopg
import pytest
from assay_store_postgres import PostgresStore
from store_examples import ITEMS, example_claim, example_trial


@pytest.fixture
def pg(pg_dsn, tenant):
    return PostgresStore(pg_dsn, tenant)


def test_writing_the_same_record_again_is_a_safe_no_op(pg):
    trial = example_trial()
    pg.add_trial(trial, ITEMS)
    head = pg.head()
    pg.add_trial(trial, ITEMS)  # a crashed run, retried
    assert pg.head() == head
    assert pg.verify().entries == 3


@pytest.mark.parametrize(
    "sql",
    [
        "UPDATE ledger_events SET record_key = 'x' WHERE tenant = %s",
        "DELETE FROM ledger_events WHERE tenant = %s",
    ],
)
def test_the_database_refuses_changes_and_deletes(pg, sql):
    pg.add_claim(example_claim())
    with (
        pytest.raises(psycopg.errors.RaiseException, match="append-only"),
        psycopg.connect(pg.log.dsn) as conn,
    ):
        conn.execute(sql, (pg.log.tenant,))
    assert pg.verify().ok


def test_tenants_have_separate_chains(pg_dsn, tenant):
    a = PostgresStore(pg_dsn, tenant + "-a")
    b = PostgresStore(pg_dsn, tenant + "-b")
    a.add_claim(example_claim())
    b.add_trial(example_trial())
    assert a.verify().entries == 1 and b.verify().entries == 1
    with pytest.raises(KeyError):
        b.get_claim("example-claim-001")


def test_parallel_writers_keep_one_unbroken_chain(pg):
    def write(i: int) -> None:
        pg.add_trial(example_trial(trial_id=f"camp1-{i:04d}"), ITEMS)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(write, range(40)))
    report = pg.verify()
    assert report.ok, report.problems
    assert report.entries == 40 * 3


def test_a_record_kind_outside_the_list_is_refused(pg):
    with pytest.raises(ValueError, match="unknown record kind"), pg.log.writer() as w:
        w.append("note", "n1", {"text": "hello"})
