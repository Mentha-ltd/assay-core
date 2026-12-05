from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from assay_core.record.models import Claim


def example_claim(**overrides) -> dict:
    """Made-up persistence claim for a made-up site, 8 Jan 2025 (GMT, so UTC = UK time)."""
    base = {
        "claim_id": "example-rev-2025-01-08-001",
        "agent_id": "persistence-baseline",
        "model_version": "0.1",
        "code_version": "test",
        "as_of": datetime(2025, 1, 8, 0, 0, tzinfo=UTC),
        "data_cutoff": datetime(2025, 1, 8, 0, 0, tzinfo=UTC),
        "target_name": "daily_trading_revenue",
        "unit": "GBP",
        "target_start": datetime(2025, 1, 8, 0, 0, tzinfo=UTC),
        "target_end": datetime(2025, 1, 9, 0, 0, tzinfo=UTC),
        "point": 8382,
        "lower": 5029,
        "upper": 11735,
        "coverage": 0.90,
        "resolution_rule": "crude one-cycle revenue on realised prices, 100 MWh, eff 0.85",
        "input_data_hash": "TODO",
        "context": {"site": "Example site", "energy_mwh": 100},
    }
    return base | overrides


def test_backtest_claim_is_accepted_and_marked_as_backtest():
    claim = Claim(**example_claim())
    assert (
        claim.is_live is False
    )  # written in 2026 about 2025: a replay, weaker evidence


def test_rejects_data_from_after_the_claim_moment():
    # the 18:00 / 23:00 mistake from the design exercise
    with pytest.raises(ValidationError, match="data from the future"):
        Claim(
            **example_claim(
                as_of=datetime(2025, 1, 7, 18, 0, tzinfo=UTC),
                data_cutoff=datetime(2025, 1, 7, 23, 0, tzinfo=UTC),
            )
        )


def test_rejects_a_range_where_lower_is_above_upper():
    with pytest.raises(ValidationError, match="lower <= upper"):
        Claim(**example_claim(lower=12000))


def test_accepts_a_one_sided_range_that_sits_below_the_point():
    # a forecaster that is too high: the honest range sits under its own forecast
    claim = Claim(**example_claim(point=11623, lower=2000, upper=9000))
    assert claim.upper < claim.point


def test_rejects_times_without_a_timezone():
    with pytest.raises(ValidationError):
        Claim(**example_claim(as_of=datetime(2025, 1, 8, 0, 0)))


def test_claim_cannot_be_edited_after_creation():
    claim = Claim(**example_claim())
    with pytest.raises(ValidationError):
        claim.point = 23259
