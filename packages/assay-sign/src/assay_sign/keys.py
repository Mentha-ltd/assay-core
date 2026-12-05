"""Signing keys and the public key registry. Adapted from Alessio's signing_keys.py.

The registry is a JSON file that can be shared (it holds public keys only):

    {"active_key_id": "assay-2026-12",
     "keys": [{"key_id": "assay-2026-12", "status": "active",
               "public_key_pem": "-----BEGIN PUBLIC KEY-----...",
               "private_key_file": "keys/assay-2026-12.pem"}]}

status: active (signs now), retired (old checkpoints still verify), revoked (never trusted).
Private key files never go in git: keys/ is in .gitignore.

Fail closed: any doubt about which key to use stops signing.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

STATUSES = {"active", "retired", "revoked"}


def _raw(public_key: Ed25519PublicKey) -> bytes:
    return public_key.public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw
    )


def generate_key(private_path: Path, passphrase: bytes) -> str:
    """Write a new encrypted Ed25519 private key. Returns the public key in PEM form."""
    if len(passphrase) < 12:
        raise ValueError("passphrase must be at least 12 bytes")
    if private_path.exists():
        raise FileExistsError(f"{private_path} exists: refusing to overwrite a key")
    key = Ed25519PrivateKey.generate()
    private_path.parent.mkdir(parents=True, exist_ok=True)
    private_path.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.BestAvailableEncryption(passphrase),
        )
    )
    return (
        key.public_key()
        .public_bytes(
            serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
        )
        .decode("ascii")
    )


@dataclass(frozen=True)
class KeyEntry:
    key_id: str
    status: str
    public_key: Ed25519PublicKey
    private_key_file: str | None


class KeyRegistry:
    def __init__(self, path: Path):
        self.path = path
        self.base_dir = path.parent
        data = json.loads(path.read_text(encoding="utf-8"))
        self.active_key_id: str = data["active_key_id"]
        self.entries: dict[str, KeyEntry] = {}
        for e in data["keys"]:
            if e["key_id"] in self.entries:
                raise RuntimeError(
                    f"key id {e['key_id']} appears twice in the registry"
                )
            if e["status"] not in STATUSES:
                raise RuntimeError(f"key {e['key_id']}: unknown status {e['status']!r}")
            public = serialization.load_pem_public_key(
                e["public_key_pem"].encode("utf-8")
            )
            if not isinstance(public, Ed25519PublicKey):
                raise TypeError(f"key {e['key_id']}: registered key must be Ed25519")
            self.entries[e["key_id"]] = KeyEntry(
                e["key_id"], e["status"], public, e.get("private_key_file")
            )

    def signing_key(self, passphrase: bytes) -> tuple[str, Ed25519PrivateKey]:
        """Return (key_id, private key) for the one active key, or refuse."""
        active = [e for e in self.entries.values() if e.status == "active"]
        if len(active) != 1 or active[0].key_id != self.active_key_id:
            raise RuntimeError(
                "expected exactly one active key, named by active_key_id"
            )
        entry = active[0]
        if not entry.private_key_file:
            raise RuntimeError("active key has no private_key_file")
        private = serialization.load_pem_private_key(
            (self.base_dir / entry.private_key_file).read_bytes(), password=passphrase
        )
        if not isinstance(private, Ed25519PrivateKey):
            raise TypeError("private key must be Ed25519")
        if _raw(private.public_key()) != _raw(entry.public_key):
            raise RuntimeError("active private key does not match the registry")
        return entry.key_id, private

    def verifying_key(self, key_id: str) -> Ed25519PublicKey:
        """Public key for checking a checkpoint. Active and retired keys count; revoked do not."""
        entry = self.entries.get(key_id)
        if entry is None:
            raise RuntimeError(f"unknown key id {key_id!r}")
        if entry.status == "revoked":
            raise RuntimeError(
                f"key {key_id} is revoked: its checkpoints are not trusted"
            )
        return entry.public_key
