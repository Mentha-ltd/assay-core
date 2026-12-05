"""Postgres tests need a database. Set ASSAY_PG_DSN to run them, for example:

    docker run -d --name assay-pg -e POSTGRES_USER=assay -e POSTGRES_PASSWORD=assay \
        -e POSTGRES_DB=assay_test -p 5432:5432 postgres:16
    export ASSAY_PG_DSN="host=localhost user=assay password=assay dbname=assay_test"

Without it, the Postgres tests are skipped and the DuckDB half of the shared tests still runs.
Each test writes under its own tenant, so tests never see each other's records.
"""

import os
import uuid

import pytest

from assay_core.record.store import Ledger

DSN = os.environ.get("ASSAY_PG_DSN")


@pytest.fixture(scope="session")
def pg_dsn():
    if not DSN:
        pytest.skip("ASSAY_PG_DSN not set: no Postgres to test against")
    from assay_store_postgres import create_schema

    create_schema(DSN)
    return DSN


@pytest.fixture
def tenant():
    return f"test-{uuid.uuid4().hex[:12]}"


@pytest.fixture(params=["duckdb", "postgres"])
def store(request, tmp_path, tenant):
    """The same tests run on both stores: they must behave the same."""
    if request.param == "duckdb":
        s = Ledger(tmp_path / "ledger.duckdb")
    else:
        from assay_store_postgres import PostgresStore

        s = PostgresStore(request.getfixturevalue("pg_dsn"), tenant)
    yield s
    s.close()
