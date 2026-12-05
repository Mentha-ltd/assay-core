"""Postgres store for the Assay record, adapted from Alessio's gb-power-data ledger.

Use it when several people or machines write to one record, or when a customer runs
Assay on its own servers. It has the same calls as assay_core's DuckDB Ledger.
"""

from assay_store_postgres.events import create_schema
from assay_store_postgres.store import PostgresStore

__all__ = ["PostgresStore", "create_schema"]
