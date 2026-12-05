"""Signed checkpoints for the Assay record, adapted from Alessio's gb-power-data ledger.

A checkpoint says: "on this date, record R had N entries and its newest hash was H",
signed with an Ed25519 key. Publish it outside the record (a write-once bucket, an email,
a report). Later, anyone with the public key can check two things:
1. the checkpoint was signed by us and not edited;
2. the record still contains H at entry N, so nothing up to that point was rewritten.

Works with any store that has verify(): the DuckDB Ledger and the PostgresStore.
"""

from assay_sign.checkpoint import (
    CHECKPOINT_DOMAIN,
    CheckpointError,
    make_checkpoint,
    verify_checkpoint,
)
from assay_sign.keys import KeyRegistry, generate_key

__all__ = [
    "CHECKPOINT_DOMAIN",
    "CheckpointError",
    "KeyRegistry",
    "generate_key",
    "make_checkpoint",
    "verify_checkpoint",
]
