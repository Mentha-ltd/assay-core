"""Make and check signed checkpoints.

Changes from Alessio's version:
- the key id is inside the signed document, so it cannot be swapped afterwards;
- the record name replaces the tenant, so it works for DuckDB files too;
- signing refuses a record that fails verify() (fail closed);
- checking a checkpoint against the record is part of verify_checkpoint, not a separate step.
"""

from __future__ import annotations

import json
import re
from base64 import b64decode, b64encode
from datetime import UTC, datetime
from typing import Any, Protocol

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

from assay_core.record.chain import ChainReport

CHECKPOINT_DOMAIN = "assay-ledger-checkpoint-v1"
HEX64 = re.compile(r"[0-9a-f]{64}")
FIELDS = {"domain", "record", "seq", "head", "key_id", "signed_at"}


class Store(Protocol):
    def verify(self, expected_head: str | None = None) -> ChainReport: ...


class CheckpointError(ValueError):
    """The checkpoint is malformed, badly signed, or does not match the record."""


def canonical(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def make_checkpoint(
    store: Store, record: str, private_key: Ed25519PrivateKey, key_id: str
) -> dict[str, Any]:
    """Sign the record's current head. Refuses if the record does not verify."""
    if not record or not key_id:
        raise ValueError("record name and key_id are required")
    report = store.verify()
    if not report.ok:
        raise CheckpointError(
            "record does not verify, refusing to sign: "
            + "; ".join(report.problems[:3])
        )
    document = {
        "domain": CHECKPOINT_DOMAIN,
        "record": record,
        "seq": report.entries,
        "head": report.head,
        "key_id": key_id,
        "signed_at": datetime.now(UTC).isoformat(),
    }
    signature = private_key.sign(canonical(document))
    return {
        "checkpoint": document,
        "signature_b64": b64encode(signature).decode("ascii"),
    }


def verify_checkpoint(
    signed: dict[str, Any],
    public_key: Ed25519PublicKey,
    store: Store | None = None,
) -> dict[str, Any]:
    """Check the signature, then (if a store is given) that the record still holds the head.

    Returns the checkpoint document. Raises CheckpointError on any failure."""
    try:
        document = signed["checkpoint"]
        signature = b64decode(signed["signature_b64"], validate=True)
    except (KeyError, TypeError, ValueError) as exc:
        raise CheckpointError("checkpoint is malformed") from exc
    if (
        not isinstance(document, dict)
        or set(document) != FIELDS
        or document["domain"] != CHECKPOINT_DOMAIN
        or not isinstance(document["record"], str)
        or not document["record"]
        or type(document["seq"]) is not int
        or document["seq"] < 0
        or not isinstance(document["head"], str)
        or not HEX64.fullmatch(document["head"])
    ):
        raise CheckpointError("checkpoint is malformed")
    try:
        public_key.verify(signature, canonical(document))
    except InvalidSignature as exc:
        raise CheckpointError(
            "signature does not match: checkpoint edited or wrong key"
        ) from exc
    if store is not None:
        report = store.verify(expected_head=document["head"])
        if not report.ok:
            raise CheckpointError(
                "record no longer matches the checkpoint: "
                + "; ".join(report.problems[:3])
            )
        if report.entries < document["seq"]:
            raise CheckpointError(
                "record has fewer entries than the checkpoint: entries removed"
            )
    return document
