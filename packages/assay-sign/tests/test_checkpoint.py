"""Step 10: signed checkpoints. A checkpoint must catch an edited checkpoint, a wrong key,
and a record rewritten after it was signed, while allowing the record to keep growing."""

import copy

import pytest
from assay_sign import CheckpointError, KeyRegistry, make_checkpoint, verify_checkpoint
from sign_examples import PASS, a_trial, write_registry

from assay_core.record.store import Ledger


@pytest.fixture
def ledger(tmp_path):
    led = Ledger(tmp_path / "ledger.duckdb")
    led.add_trial(a_trial("t1"))
    led.add_trial(a_trial("t2"))
    yield led
    led.close()


@pytest.fixture
def registry(tmp_path):
    return KeyRegistry(write_registry(tmp_path, [("k1", "active")], "k1"))


def signed_by(registry, ledger):
    key_id, key = registry.signing_key(PASS)
    return make_checkpoint(ledger, "pilot-record", key, key_id)


def test_a_checkpoint_verifies_against_its_record(registry, ledger):
    signed = signed_by(registry, ledger)
    doc = verify_checkpoint(signed, registry.verifying_key("k1"), ledger)
    assert doc["seq"] == 2 and doc["head"] == ledger.head() and doc["key_id"] == "k1"


def test_the_record_may_grow_after_the_checkpoint(registry, ledger):
    signed = signed_by(registry, ledger)
    ledger.add_trial(a_trial("t3"))
    verify_checkpoint(signed, registry.verifying_key("k1"), ledger)


@pytest.mark.parametrize(
    ("field", "value"),
    [("seq", 99), ("head", "a" * 64), ("key_id", "k9"), ("record", "x")],
)
def test_an_edited_checkpoint_fails(registry, ledger, field, value):
    signed = copy.deepcopy(signed_by(registry, ledger))
    signed["checkpoint"][field] = value
    with pytest.raises(CheckpointError, match="signature"):
        verify_checkpoint(signed, registry.verifying_key("k1"))


def test_a_different_key_fails(tmp_path, registry, ledger):
    other = KeyRegistry(write_registry(tmp_path / "other", [("k2", "active")], "k2"))
    with pytest.raises(CheckpointError, match="signature"):
        verify_checkpoint(signed_by(registry, ledger), other.verifying_key("k2"))


def test_a_record_rewritten_after_signing_fails(registry, ledger):
    signed = signed_by(registry, ledger)
    ledger.con.execute("UPDATE trials SET passed = true WHERE trial_id = 't1'")
    with pytest.raises(CheckpointError, match="no longer matches"):
        verify_checkpoint(signed, registry.verifying_key("k1"), ledger)


def test_a_broken_record_is_never_signed(registry, ledger):
    ledger.con.execute("UPDATE trials SET passed = true WHERE trial_id = 't1'")
    with pytest.raises(CheckpointError, match="refusing to sign"):
        signed_by(registry, ledger)


@pytest.mark.parametrize(
    "bad",
    [
        {},
        {"checkpoint": {}, "signature_b64": "AAAA"},
        {"checkpoint": {"domain": "x"}, "signature_b64": "not base64!"},
    ],
)
def test_malformed_checkpoints_are_refused(registry, bad):
    with pytest.raises(CheckpointError, match="malformed"):
        verify_checkpoint(bad, registry.verifying_key("k1"))
