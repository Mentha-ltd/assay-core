"""Grid study checks for Assay.

Step 12a: what a study asks (study.toml) and what a tool answered (a constraint list),
read from the files tools already produce: PowSyBl results JSON, or a CSV table exported
from PSS/E, PowerWorld, PowerFactory, Excel or a script.

Lines are identified by what they physically are (two bus numbers and a circuit),
never by one tool's text ID, so results from different tools can be compared.

Step 12b-1: ready for distribution. A line key can carry its phases, study types are
plugins, and each reference tool declares what it can do and what one run costs.

Step 12b-3: compare() and verify() turn an answer and a reference into a verdict.
"""

from assay_grid.answer import BranchKey, Constraint, Outage, StudyAnswer, SystemInfo
from assay_grid.capabilities import CAPABILITIES, ReferenceInfo, check_capabilities
from assay_grid.check import CheckResult, compare, verify
from assay_grid.loaders import (
    AnswerFileError,
    from_csv,
    from_powsybl_json,
    ieee_style_key,
)
from assay_grid.study import Study, load_study
from assay_grid.study_types import (
    StudyType,
    get_study_type,
    register_study_type,
    study_type_names,
)

__all__ = [
    "CAPABILITIES",
    "AnswerFileError",
    "BranchKey",
    "CheckResult",
    "Constraint",
    "Outage",
    "ReferenceInfo",
    "Study",
    "StudyAnswer",
    "StudyType",
    "SystemInfo",
    "check_capabilities",
    "compare",
    "from_csv",
    "from_powsybl_json",
    "get_study_type",
    "ieee_style_key",
    "load_study",
    "register_study_type",
    "study_type_names",
    "verify",
]
