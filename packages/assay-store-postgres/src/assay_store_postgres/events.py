"""Append-only event log in PostgreSQL. Adapted from Alessio's gb-power-data ledger.

One table holds every record as an event: (tenant, seq, kind, key, payload).
Each event's hash covers the one before it, so a change to any old event is visible.

What the log guarantees:
- append only: the schema blocks UPDATE, DELETE and TRUNCATE on events
- one chain per tenant; writers for a tenant queue on a row lock
- payloads are stored as canonical JSON bytes, so the hash is the same on any machine
- (tenant, kind, key) is written once: the same payload again is a no-op,
  a different payload under the same key is refused

This module is storage only. It does not check who may write for a tenant.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import psycopg
from psycopg.rows import dict_row

ZERO = "0" * 64
MAX_PAYLOAD_BYTES = 1_000_000
EVENT_DOMAIN = "assay-ledger-event-v1"

SCHEMA = """
CREATE TABLE IF NOT EXISTS ledger_heads (
    tenant TEXT PRIMARY KEY,
    seq    BIGINT NOT NULL CHECK (seq >= 0),
    head   CHAR(64) NOT NULL
);
CREATE TABLE IF NOT EXISTS ledger_events (
    tenant        TEXT NOT NULL,
    seq           BIGINT NOT NULL CHECK (seq >= 1),
    kind          TEXT NOT NULL,
    record_key    TEXT NOT NULL,
    payload       JSONB NOT NULL,
    payload_bytes BYTEA NOT NULL,
    payload_hash  CHAR(64) NOT NULL,
    prev_hash     CHAR(64) NOT NULL,
    event_hash    CHAR(64) NOT NULL,
    recorded_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (tenant, seq),
    UNIQUE (tenant, kind, record_key)
);
CREATE INDEX IF NOT EXISTS ledger_events_payload ON ledger_events USING GIN (payload);
CREATE OR REPLACE FUNCTION ledger_events_append_only() RETURNS trigger AS $$
BEGIN
    RAISE EXCEPTION 'ledger_events is append-only';
END;
$$ LANGUAGE plpgsql;
DROP TRIGGER IF EXISTS ledger_events_no_change ON ledger_events;
CREATE TRIGGER ledger_events_no_change
    BEFORE UPDATE OR DELETE ON ledger_events
    FOR EACH ROW EXECUTE FUNCTION ledger_events_append_only();
DROP TRIGGER IF EXISTS ledger_events_no_truncate ON ledger_events;
CREATE TRIGGER ledger_events_no_truncate
    BEFORE TRUNCATE ON ledger_events
    FOR EACH STATEMENT EXECUTE FUNCTION ledger_events_append_only();
"""


def create_schema(dsn: str) -> None:
    """Create the tables and the append-only triggers. Safe to run again."""
    with psycopg.connect(dsn) as conn, conn.transaction():
        conn.execute(SCHEMA)


def canonical(value: Any) -> bytes:
    """JSON with sorted keys and no spaces: the same data always gives the same bytes."""
    _check_finite(value)
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _check_finite(value: Any) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("payload holds a non-finite number")
    if isinstance(value, dict):
        for k, v in value.items():
            if not isinstance(k, str):
                raise TypeError("payload keys must be strings")
            _check_finite(v)
    elif isinstance(value, list | tuple):
        for v in value:
            _check_finite(v)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def event_hash(
    tenant: str, seq: int, kind: str, key: str, payload_hash: str, prev_hash: str
) -> str:
    """Hash of one event. The domain string keeps it from matching any other kind of hash."""
    return sha256(
        canonical(
            {
                "domain": EVENT_DOMAIN,
                "tenant": tenant,
                "seq": seq,
                "kind": kind,
                "key": key,
                "payload_hash": payload_hash,
                "prev_hash": prev_hash,
            }
        )
    )


@dataclass(frozen=True)
class Receipt:
    seq: int
    event_hash: str
    duplicate: bool = False


class Writer:
    """Appends events inside one transaction, after the tenant's head is locked."""

    def __init__(self, conn: psycopg.Connection, tenant: str, kinds: frozenset[str]):
        self.conn = conn
        self.tenant = tenant
        self.kinds = kinds
        conn.execute(
            "INSERT INTO ledger_heads (tenant, seq, head) VALUES (%s, 0, %s) "
            "ON CONFLICT (tenant) DO NOTHING",
            (tenant, ZERO),
        )
        row = conn.execute(
            "SELECT seq, head FROM ledger_heads WHERE tenant = %s FOR UPDATE", (tenant,)
        ).fetchone()
        self.seq, self.head = row["seq"], row["head"]

    def append(self, kind: str, key: str, payload: dict[str, Any]) -> Receipt:
        if kind not in self.kinds:
            raise ValueError(f"unknown record kind {kind!r}")
        if not key:
            raise ValueError("record key is required")
        raw = canonical(payload)
        if len(raw) > MAX_PAYLOAD_BYTES:
            raise ValueError("payload exceeds 1 MB")
        p_hash = sha256(raw)
        old = self.conn.execute(
            "SELECT seq, event_hash, payload_bytes FROM ledger_events "
            "WHERE tenant = %s AND kind = %s AND record_key = %s",
            (self.tenant, kind, key),
        ).fetchone()
        if old is not None:
            if bytes(old["payload_bytes"]) != raw:
                raise ValueError(f"{kind} {key} already exists with different content")
            return Receipt(old["seq"], old["event_hash"], duplicate=True)
        seq = self.seq + 1
        e_hash = event_hash(self.tenant, seq, kind, key, p_hash, self.head)
        self.conn.execute(
            "INSERT INTO ledger_events (tenant, seq, kind, record_key, payload, "
            "payload_bytes, payload_hash, prev_hash, event_hash) "
            "VALUES (%s, %s, %s, %s, %s::jsonb, %s, %s, %s, %s)",
            (self.tenant, seq, kind, key, raw.decode(), raw, p_hash, self.head, e_hash),
        )
        self.seq, self.head = seq, e_hash
        return Receipt(seq, e_hash)

    def _close(self) -> None:
        self.conn.execute(
            "UPDATE ledger_heads SET seq = %s, head = %s WHERE tenant = %s",
            (self.seq, self.head, self.tenant),
        )


class EventLog:
    """One tenant's chain. Opens a connection per operation."""

    def __init__(self, dsn: str, tenant: str, kinds: frozenset[str]):
        if not dsn or not tenant:
            raise ValueError("dsn and tenant are required")
        self.dsn, self.tenant, self.kinds = dsn, tenant, kinds

    @contextmanager
    def writer(self) -> Iterator[Writer]:
        """All appends inside the block are written together, or none are."""
        with (
            psycopg.connect(self.dsn, row_factory=dict_row) as conn,
            conn.transaction(),
        ):
            w = Writer(conn, self.tenant, self.kinds)
            yield w
            w._close()

    def query(self, sql: str, params: tuple = ()) -> list[dict]:
        with psycopg.connect(self.dsn, row_factory=dict_row) as conn:
            return conn.execute(sql, params).fetchall()

    def head(self) -> tuple[int, str]:
        rows = self.query(
            "SELECT seq, head FROM ledger_heads WHERE tenant = %s", (self.tenant,)
        )
        return (0, ZERO) if not rows else (rows[0]["seq"], rows[0]["head"])

    def check(self, expected_head: str | None = None) -> tuple[int, str, list[str]]:
        """Recompute every hash and link. Returns (events, head, problems).

        expected_head: a head published earlier. It must still be one of the chain's
        event hashes. Events added after it are fine; nothing up to it may change."""
        problems: list[str] = []
        with psycopg.connect(self.dsn, row_factory=dict_row) as conn:
            conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
            rows = conn.execute(
                "SELECT seq, kind, record_key, payload, payload_bytes, payload_hash, "
                "prev_hash, event_hash FROM ledger_events WHERE tenant = %s ORDER BY seq",
                (self.tenant,),
            ).fetchall()
            state = conn.execute(
                "SELECT seq, head FROM ledger_heads WHERE tenant = %s", (self.tenant,)
            ).fetchone()
        prev, hashes = ZERO, set()
        for i, r in enumerate(rows, 1):
            where = f"event {r['seq']} ({r['kind']} {r['record_key']})"
            if r["seq"] != i:
                problems.append(f"{where}: sequence gap, expected {i}")
            if r["prev_hash"] != prev:
                problems.append(f"{where}: does not link to the event before it")
            if r["kind"] not in self.kinds:
                problems.append(f"{where}: unknown record kind")
            raw = bytes(r["payload_bytes"])
            try:
                decoded = json.loads(raw.decode("utf-8"))
                if canonical(decoded) != raw:
                    problems.append(f"{where}: stored bytes are not canonical")
                if decoded != r["payload"]:
                    problems.append(
                        f"{where}: payload was changed after it was written"
                    )
            except (UnicodeError, ValueError):
                problems.append(f"{where}: stored bytes are not valid JSON")
            if sha256(raw) != r["payload_hash"]:
                problems.append(f"{where}: payload bytes were changed")
            expected = event_hash(
                self.tenant,
                r["seq"],
                r["kind"],
                r["record_key"],
                r["payload_hash"],
                prev,
            )
            if r["event_hash"] != expected:
                problems.append(f"{where}: event hash was changed")
            prev = r["event_hash"]
            hashes.add(prev)
        if state is None:
            if rows:
                problems.append("tenant head is missing")
        elif state["seq"] != len(rows) or state["head"] != prev:
            problems.append("tenant head does not match the last event")
        if expected_head is not None and expected_head not in hashes:
            problems.append(
                "published head not found: the chain before it was rewritten"
            )
        return len(rows), prev, problems
