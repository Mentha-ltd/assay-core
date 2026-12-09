"""study.toml: the question, written once by the engineer.

Example:

    study_id = "ieee118-200mw-bus59"
    case = "ieee118"
    study_type = "dc_n1_thermal"

    [change]
    new_load_mw = 200.0
    bus = 59

    [rules]                       # Piq-style attribution, all settable
    overload_above_pct = 100.0
    worse_by_pct_points = 5.0

    [rules.rating]                # only for cases that come without line ratings
    factor = 1.25                 # rating = factor x worst single-outage flow before the change
    floor_mw = 100.0

    [tolerances]
    max_missed = 0
    max_extra = 0
    loading_pct_points = 1.0

    [answer]
    format = "csv"
    path = "answers/psse_export.csv"

    [answer.columns]              # names of the columns in the engineer's export
    monitored_from_bus = "From Bus"
    ...
"""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from assay_grid.study_types import get_study_type


class _Strict(BaseModel):
    model_config = ConfigDict(
        extra="forbid"
    )  # a typo in study.toml is an error, not ignored


class Change(_Strict):
    new_load_mw: float = Field(gt=0, allow_inf_nan=False)
    bus: int = Field(ge=0)


class RatingRule(_Strict):
    factor: float = Field(default=1.25, gt=1)
    floor_mw: float = Field(default=100.0, gt=0)


class Rules(_Strict):
    contingencies: Literal["all_branches"] = "all_branches"
    overload_above_pct: float = Field(default=100.0, gt=0)
    worse_by_pct_points: float = Field(default=5.0, ge=0)
    # who supplies the new load's MW: generators already running, in proportion to their
    # maximum MW, or the case's reference bus alone. Tools differ here, so the study
    # states it. Exact rules: reference_common.py.
    balance: Literal["proportional_to_pmax", "slack_bus"] = "proportional_to_pmax"
    rating: RatingRule | None = None


class Tolerances(_Strict):
    max_missed: int = Field(default=0, ge=0)
    max_extra: int = Field(default=0, ge=0)
    loading_pct_points: float = Field(default=1.0, ge=0)
    # constraints two reference tools may disagree on before the case is "tool mismatch";
    # None: no limit, contested constraints are only left out of the verdict
    max_contested: int | None = Field(default=None, ge=0)


class Columns(_Strict):
    """Which column of the engineer's CSV holds what."""

    monitored_from_bus: str
    monitored_to_bus: str
    monitored_circuit: str | None = None  # absent: every circuit id is "1"
    outage_from_bus: str
    outage_to_bus: str
    outage_circuit: str | None = None
    loading: str
    loading_unit: Literal["percent", "fraction"] = "percent"
    outage_label: str | None = None


class AnswerSource(_Strict):
    format: Literal["powsybl_json", "csv"]
    path: str
    columns: Columns | None = None

    @model_validator(mode="after")
    def _csv_needs_columns(self) -> AnswerSource:
        if self.format == "csv" and self.columns is None:
            raise ValueError("a csv answer needs an [answer.columns] table")
        return self


class Study(_Strict):
    study_id: str = Field(min_length=1)
    case: str = Field(min_length=1)
    study_type: str  # a registered study type, see study_types.py
    change: Change
    rules: Rules = Field(default_factory=Rules)
    tolerances: Tolerances = Field(default_factory=Tolerances)
    answer: AnswerSource | None = None

    @field_validator("study_type")
    @classmethod
    def _registered(cls, value: str) -> str:
        get_study_type(value)  # raises with the list of known types
        return value


def load_study(path: Path) -> Study:
    """Read study.toml. Errors name the file and the field, in plain words."""
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(f"{path}: not valid TOML: {exc}") from exc
    try:
        return Study.model_validate(data)
    except ValidationError as exc:
        lines = [
            f"  {'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()
        ]
        raise ValueError(
            f"{path}: study definition is not valid:\n" + "\n".join(lines)
        ) from exc
