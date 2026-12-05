"""Shared helpers for the signing tests. Made-up records and throwaway keys."""

import json
from pathlib import Path

from assay_sign import generate_key

from assay_core.record.trial import Trial

PASS = b"test-passphrase-only"


def a_trial(trial_id: str, passed: bool = False) -> Trial:
    return Trial(
        trial_id=trial_id,
        campaign_id="camp1",
        purpose="estimate",
        model_version="model-a",
        harness_version="h1",
        environment_version="env-0.1",
        checker_version="kit-0.1",
        condition={"load_mw": 200.0},
        env_seed=1,
        sampler="fixed",
        passed=passed,
    )


def write_registry(base: Path, keys: list[tuple[str, str]], active: str) -> Path:
    """keys: (key_id, status). Creates each private key file under base/keys/."""
    entries = []
    for key_id, status in keys:
        public = generate_key(base / "keys" / f"{key_id}.pem", PASS)
        entries.append(
            {
                "key_id": key_id,
                "status": status,
                "public_key_pem": public,
                "private_key_file": f"keys/{key_id}.pem",
            }
        )
    path = base / "registry.json"
    path.write_text(
        json.dumps({"active_key_id": active, "keys": entries}), encoding="utf-8"
    )
    return path
