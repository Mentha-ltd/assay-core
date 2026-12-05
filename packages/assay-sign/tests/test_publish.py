"""Step 10: publishing refuses an unprotected bucket and never overwrites. Uses a fake S3."""

import pytest
from assay_sign import KeyRegistry, make_checkpoint
from assay_sign.publish import publish_checkpoint
from sign_examples import PASS, a_trial, write_registry

from assay_core.record.store import Ledger


class FakeS3:
    def __init__(self, locked=True, versioned=True):
        self.locked, self.versioned, self.objects = locked, versioned, {}

    def get_object_lock_configuration(self, Bucket):
        rule = (
            {"DefaultRetention": {"Mode": "COMPLIANCE", "Years": 7}}
            if self.locked
            else {}
        )
        return {
            "ObjectLockConfiguration": {"ObjectLockEnabled": "Enabled", "Rule": rule}
        }

    def get_bucket_versioning(self, Bucket):
        return {"Status": "Enabled" if self.versioned else "Suspended"}

    def put_object(self, Bucket, Key, Body, IfNoneMatch, **kw):
        if Key in self.objects:
            err = RuntimeError("exists")
            err.response = {"Error": {"Code": "PreconditionFailed"}}
            raise err
        self.objects[Key] = Body


@pytest.fixture
def signed(tmp_path):
    led = Ledger(tmp_path / "l.duckdb")
    led.add_trial(a_trial("t1"))
    key_id, key = KeyRegistry(
        write_registry(tmp_path, [("k1", "active")], "k1")
    ).signing_key(PASS)
    yield make_checkpoint(led, "pilot-record", key, key_id)
    led.close()


def test_publishes_once_and_refuses_to_overwrite(signed):
    s3 = FakeS3()
    key = publish_checkpoint(signed, "bucket", s3)
    assert key in s3.objects and key.endswith(f"-{signed['checkpoint']['head']}.json")
    with pytest.raises(RuntimeError, match="already published"):
        publish_checkpoint(signed, "bucket", s3)


@pytest.mark.parametrize("s3", [FakeS3(locked=False), FakeS3(versioned=False)])
def test_an_unprotected_bucket_gets_nothing(signed, s3):
    with pytest.raises(RuntimeError, match="must"):
        publish_checkpoint(signed, "bucket", s3)
    assert s3.objects == {}
