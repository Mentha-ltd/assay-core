"""Shared helpers for the grid tests."""

from pathlib import Path

from assay_grid import SystemInfo
from assay_grid.study import Columns

DATA = Path(__file__).parent / "data"
SYSTEM = SystemInfo(name="test-tool", model="model-a", harness="h1")

PSSE_COLUMNS = Columns(
    monitored_from_bus="Branch From",
    monitored_to_bus="Branch To",
    monitored_circuit="Branch Ckt",
    outage_from_bus="Outage From",
    outage_to_bus="Outage To",
    outage_circuit="Outage Ckt",
    loading="% Loading",
    outage_label="Contingency",
)

GOOD_STUDY = """
study_id = "ieee118-200mw-bus59"
case = "ieee118"
study_type = "dc_n1_thermal"

[change]
new_load_mw = 200.0
bus = 59

[rules]
overload_above_pct = 100.0
worse_by_pct_points = 5.0

[rules.rating]
factor = 1.25
floor_mw = 100.0

[answer]
format = "csv"
path = "answers/export.csv"

[answer.columns]
monitored_from_bus = "Branch From"
monitored_to_bus = "Branch To"
outage_from_bus = "Outage From"
outage_to_bus = "Outage To"
loading = "% Loading"
"""
