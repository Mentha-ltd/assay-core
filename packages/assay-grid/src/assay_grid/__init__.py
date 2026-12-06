"""Grid study checks for Assay.

Step 12a: what a study asks (study.toml) and what a tool answered (a constraint list),
read from the files tools already produce: PowSyBl results JSON, or a CSV table exported
from PSS/E, PowerWorld, PowerFactory, Excel or a script.

Lines are identified by what they physically are (two bus numbers and a circuit),
never by one tool's text ID, so results from different tools can be compared.
"""

from assay_grid.answer import BranchKey, Constraint, Outage, StudyAnswer, SystemInfo
from assay_grid.loaders import (
    AnswerFileError,
    from_csv,
    from_powsybl_json,
    ieee_style_key,
)
from assay_grid.study import Study, load_study

__all__ = [
    "AnswerFileError",
    "BranchKey",
    "Constraint",
    "Outage",
    "Study",
    "StudyAnswer",
    "SystemInfo",
    "from_csv",
    "from_powsybl_json",
    "ieee_style_key",
    "load_study",
]
