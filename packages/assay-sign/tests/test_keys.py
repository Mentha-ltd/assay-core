"""Step 10: the key registry fails closed. Any doubt about the key stops signing."""

import json

import pytest
from assay_sign import KeyRegistry, generate_key
from sign_examples import PASS, write_registry


def test_one_active_key_loads(tmp_path):
    reg = KeyRegistry(
        write_registry(tmp_path, [("k1", "retired"), ("k2", "active")], "k2")
    )
    key_id, _ = reg.signing_key(PASS)
    assert key_id == "k2"


def test_two_active_keys_stop_signing(tmp_path):
    reg = KeyRegistry(
        write_registry(tmp_path, [("k1", "active"), ("k2", "active")], "k2")
    )
    with pytest.raises(RuntimeError, match="exactly one active"):
        reg.signing_key(PASS)


def test_active_id_must_name_the_active_key(tmp_path):
    reg = KeyRegistry(
        write_registry(tmp_path, [("k1", "active"), ("k2", "retired")], "k2")
    )
    with pytest.raises(RuntimeError, match="exactly one active"):
        reg.signing_key(PASS)


def test_a_swapped_private_key_file_is_refused(tmp_path):
    path = write_registry(tmp_path, [("k1", "active"), ("k2", "retired")], "k1")
    (tmp_path / "keys" / "k1.pem").write_bytes(
        (tmp_path / "keys" / "k2.pem").read_bytes()
    )
    with pytest.raises(RuntimeError, match="does not match"):
        KeyRegistry(path).signing_key(PASS)


def test_a_wrong_passphrase_is_refused(tmp_path):
    reg = KeyRegistry(write_registry(tmp_path, [("k1", "active")], "k1"))
    with pytest.raises(ValueError):
        reg.signing_key(b"wrong-passphrase-here")


def test_revoked_and_unknown_keys_are_not_trusted(tmp_path):
    reg = KeyRegistry(
        write_registry(tmp_path, [("k1", "revoked"), ("k2", "active")], "k2")
    )
    with pytest.raises(RuntimeError, match="revoked"):
        reg.verifying_key("k1")
    with pytest.raises(RuntimeError, match="unknown"):
        reg.verifying_key("k9")
    reg.verifying_key("k2")


def test_a_repeated_key_id_or_unknown_status_is_refused(tmp_path):
    path = write_registry(tmp_path, [("k1", "active")], "k1")
    data = json.loads(path.read_text())
    path.write_text(json.dumps(data | {"keys": data["keys"] * 2}))
    with pytest.raises(RuntimeError, match="twice"):
        KeyRegistry(path)
    data["keys"][0]["status"] = "maybe"
    path.write_text(json.dumps(data))
    with pytest.raises(RuntimeError, match="unknown status"):
        KeyRegistry(path)


def test_keys_are_never_overwritten_and_need_a_real_passphrase(tmp_path):
    generate_key(tmp_path / "k.pem", PASS)
    with pytest.raises(FileExistsError):
        generate_key(tmp_path / "k.pem", PASS)
    with pytest.raises(ValueError, match="12 bytes"):
        generate_key(tmp_path / "k2.pem", b"short")
