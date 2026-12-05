"""Example records shared by the store tests. Made-up values."""

from datetime import UTC, datetime

from assay_core.record.models import Claim
from assay_core.record.trial import Trial, TrialItem


def example_claim(**change) -> Claim:
    fields = {
        "claim_id": "example-claim-001",
        "agent_id": "baseline",
        "model_version": "0.1",
        "code_version": "test",
        "as_of": datetime(2025, 1, 8, tzinfo=UTC),
        "data_cutoff": datetime(2025, 1, 8, tzinfo=UTC),
        "target_name": "daily_revenue",
        "unit": "GBP",
        "target_start": datetime(2025, 1, 8, tzinfo=UTC),
        "target_end": datetime(2025, 1, 9, tzinfo=UTC),
        "point": 4000.0,
        "lower": 2500.0,
        "upper": 5500.0,
        "coverage": 0.9,
        "resolution_rule": "example rule",
        "input_data_hash": "abc",
        "context": {"site": "Example"},
    }
    fields.update(change)
    return Claim(**fields)


def example_trial(**change) -> Trial:
    fields = {
        "trial_id": "camp1-0001",
        "campaign_id": "camp1",
        "purpose": "estimate",
        "model_version": "model-a",
        "harness_version": "harness-1",
        "environment_version": "env-0.1",
        "checker_version": "kit-0.1",
        "condition": {"load_mw": 200.0, "bus": 59, "rating": "emergency"},
        "env_seed": 42,
        "sampler": "random",
        "passed": False,
        "margin": -1.5,
        "cause": "timeout",
        "tokens": 1200,
        "seconds": 3.4,
        "cost": 0.02,
        "currency": "GBP",
    }
    fields.update(change)
    return Trial(**fields)


ITEMS = (
    TrialItem(item_id="limit_a", passed=True, margin=4.0),
    TrialItem(item_id="limit_b", passed=False, margin=-1.5),
)
