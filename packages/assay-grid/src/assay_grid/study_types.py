"""Study types are plugins: a name, what it means, and what a reference must be able to do.

Assay ships with the types below. A new type (for example a distribution hosting-capacity
study) is added with register_study_type(); nothing else in the core changes.

    register_study_type(StudyType(
        name="dist_hosting_capacity",
        description="MW a feeder can host at each bus before a limit is broken",
        needs=frozenset({"ac_power_flow", "three_phase", "thermal_limits", "voltage_limits"}),
    ))
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_serializer, field_validator

from assay_grid.capabilities import check_capabilities


class StudyType(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    description: str = Field(min_length=1)
    needs: frozenset[str] = Field(min_length=1)

    @field_validator("needs", mode="before")
    @classmethod
    def _known(cls, value: object) -> frozenset[str]:
        return check_capabilities(set(value))  # type: ignore[arg-type]

    @field_serializer("needs")
    def _sorted(self, value: frozenset[str]) -> list[str]:
        return sorted(value)


_REGISTRY: dict[str, StudyType] = {}


def register_study_type(study_type: StudyType) -> None:
    """Add a study type. Registering the same name with a different meaning is refused."""
    current = _REGISTRY.get(study_type.name)
    if current is not None and current != study_type:
        raise ValueError(
            f"study type {study_type.name!r} is already registered differently"
        )
    _REGISTRY[study_type.name] = study_type


def get_study_type(name: str) -> StudyType:
    try:
        return _REGISTRY[name]
    except KeyError:
        raise ValueError(
            f"unknown study type {name!r}; known: {sorted(_REGISTRY)}"
        ) from None


def study_type_names() -> list[str]:
    return sorted(_REGISTRY)


register_study_type(
    StudyType(
        name="dc_n1_thermal",
        description="DC power flow, every single-branch outage, line loading against ratings",
        needs=frozenset({"dc_power_flow", "contingency_n1", "thermal_limits"}),
    )
)
register_study_type(
    StudyType(
        name="ac_n1_thermal",
        description="AC power flow, every single-branch outage, line loading against ratings",
        needs=frozenset({"ac_power_flow", "contingency_n1", "thermal_limits"}),
    )
)
