"""Publish a signed checkpoint to a write-once S3 bucket. Adapted from Alessio's publisher.

Why: a checkpoint kept only next to the record can be rewritten with it. A bucket with
Object Lock keeps each checkpoint for its retention period, even from our own admins.

Needs the s3 extra (boto3) and a bucket with Object Lock, default retention and versioning.
Fail closed: if the bucket is not protected, nothing is published.
"""

from __future__ import annotations

import hashlib
from typing import Any

from assay_sign.checkpoint import canonical


def publish_checkpoint(
    signed: dict[str, Any], bucket: str, s3_client: Any = None
) -> str:
    """Write the checkpoint once. Returns the object key. Never overwrites."""
    if not bucket:
        raise ValueError("bucket is required")
    if s3_client is None:
        import boto3  # optional dependency: pip install assay-sign[s3]

        s3_client = boto3.client("s3")
    lock = s3_client.get_object_lock_configuration(Bucket=bucket)[
        "ObjectLockConfiguration"
    ]
    if lock.get("ObjectLockEnabled") != "Enabled" or not lock.get("Rule", {}).get(
        "DefaultRetention"
    ):
        raise RuntimeError("bucket must have Object Lock with a default retention")
    if s3_client.get_bucket_versioning(Bucket=bucket).get("Status") != "Enabled":
        raise RuntimeError("bucket versioning must be enabled")
    doc = signed["checkpoint"]
    prefix = hashlib.sha256(doc["record"].encode("utf-8")).hexdigest()
    key = f"checkpoints/{prefix}/{doc['seq']:020d}-{doc['head']}.json"
    try:
        s3_client.put_object(
            Bucket=bucket,
            Key=key,
            Body=canonical(signed),
            ContentType="application/json",
            IfNoneMatch="*",
            ServerSideEncryption="AES256",
        )
    except Exception as exc:
        code = getattr(exc, "response", {}).get("Error", {}).get("Code")
        if code in ("PreconditionFailed", "412", "ConditionalRequestConflict", "409"):
            raise RuntimeError(
                "checkpoint already published, or a write conflicted"
            ) from exc
        raise
    return key
