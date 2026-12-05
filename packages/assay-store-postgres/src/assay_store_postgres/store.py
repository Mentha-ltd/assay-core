"""PostgresStore: the same record as assay_core's DuckDB Ledger, for shared and live use.

Same calls as the DuckDB Ledger: add_claim, get_claim, resolve, latest_resolution,
count_resolutions, add_trial, get_trial, trial_items, head, verify.
So code written against one runs against the other.

Differences, on purpose:
- every record lives in the event log (events.py); there are no separate tables to drift
- one chain per tenant (a customer, or a team), so tenants never block each other
- writing the exact same record again is a no-op, so a crashed run can be retried safely.
  The DuckDB Ledger refuses it instead. A different record under the same id is refused by both.
"""

from __future__ import annotations

from assay_core.record import chain
from assay_core.record.models import Claim, Resolution
from assay_core.record.scoring import check_pair
from assay_core.record.trial import Trial, TrialItem
from assay_store_postgres.events import EventLog, create_schema

KINDS = frozenset({"claim", "resolution", "trial", "trial_item"})


class PostgresStore:
    def __init__(self, dsn: str, tenant: str, *, create: bool = False) -> None:
        if create:
            create_schema(dsn)
        self.log = EventLog(dsn, tenant, KINDS)

    def close(self) -> None:
        """Nothing to close: each operation opens and closes its own connection."""

    # ---- claims and resolutions -------------------------------------------------------

    def add_claim(self, claim: Claim) -> None:
        with self.log.writer() as w:
            w.append("claim", claim.claim_id, claim.model_dump(mode="json"))

    def get_claim(self, claim_id: str) -> Claim:
        rows = self._payloads("claim", "record_key = %s", (claim_id,))
        if not rows:
            raise KeyError(f"no claim {claim_id}")
        return Claim.model_validate(rows[0])

    def latest_resolution(self, claim_id: str) -> Resolution | None:
        rows = self._payloads(
            "resolution",
            "payload->>'claim_id' = %s",
            (claim_id,),
            order="(payload->>'resolution_version')::int DESC LIMIT 1",
        )
        return Resolution.model_validate(rows[0]) if rows else None

    def resolve(
        self,
        claim_id: str,
        realised_value: float,
        truth_data_hash: str,
        realised_class: str | None = None,
    ) -> Resolution:
        """Same truth data again: no new record. Corrected data: the next version."""
        claim = self.get_claim(claim_id)
        with self.log.writer() as w:  # the head lock makes read-then-write safe
            found = w.conn.execute(
                "SELECT payload FROM ledger_events WHERE tenant = %s AND kind = 'resolution' "
                "AND payload->>'claim_id' = %s "
                "ORDER BY (payload->>'resolution_version')::int DESC LIMIT 1",
                (self.log.tenant, claim_id),
            ).fetchone()
            latest = (
                None if found is None else Resolution.model_validate(found["payload"])
            )
            if latest is not None and latest.truth_data_hash == truth_data_hash:
                if latest.realised_value != realised_value:
                    raise ValueError(
                        "same truth data gave a different value: resolution not repeatable"
                    )
                return latest
            res = Resolution(
                claim_id=claim_id,
                resolution_version=1
                if latest is None
                else latest.resolution_version + 1,
                realised_value=realised_value,
                realised_class=realised_class,
                truth_data_hash=truth_data_hash,
            )
            check_pair(claim, res)
            key = chain.resolution_key(claim_id, res.resolution_version)
            w.append("resolution", key, res.model_dump(mode="json"))
        return res

    def count_resolutions(self, claim_id: str) -> int:
        return len(
            self._payloads("resolution", "payload->>'claim_id' = %s", (claim_id,))
        )

    # ---- trials -----------------------------------------------------------------------

    def add_trial(
        self, trial: Trial, items: tuple[TrialItem, ...] | list[TrialItem] = ()
    ) -> None:
        """Write a trial and its checked items together, or none of them."""
        ids = [i.item_id for i in items]
        if len(ids) != len(set(ids)):
            raise ValueError(f"trial {trial.trial_id}: an item is repeated")
        with self.log.writer() as w:
            w.append("trial", trial.trial_id, trial.model_dump(mode="json"))
            for item in items:
                w.append(
                    "trial_item",
                    chain.item_key(trial.trial_id, item.item_id),
                    {"trial_id": trial.trial_id, **item.model_dump(mode="json")},
                )

    def get_trial(self, trial_id: str) -> Trial:
        rows = self._payloads("trial", "record_key = %s", (trial_id,))
        if not rows:
            raise KeyError(f"no trial {trial_id}")
        return Trial.model_validate(rows[0])

    def trial_items(self, trial_id: str) -> list[TrialItem]:
        rows = self._payloads(
            "trial_item", "payload->>'trial_id' = %s", (trial_id,), order="record_key"
        )
        return [
            TrialItem.model_validate({k: v for k, v in r.items() if k != "trial_id"})
            for r in rows
        ]

    # ---- chain ------------------------------------------------------------------------

    def head(self) -> str:
        """Hash of the newest event: publish it (or sign it) to anchor the record."""
        return self.log.head()[1]

    def verify(self, expected_head: str | None = None) -> chain.ChainReport:
        events, head, problems = self.log.check(expected_head)
        return chain.ChainReport(
            entries=events, backfilled=0, head=head, problems=problems
        )

    def _payloads(
        self, kind: str, where: str, params: tuple, order: str = "seq"
    ) -> list[dict]:
        rows = self.log.query(
            f"SELECT payload FROM ledger_events WHERE tenant = %s AND kind = %s "
            f"AND {where} ORDER BY {order}",
            (self.log.tenant, kind, *params),
        )
        return [r["payload"] for r in rows]
