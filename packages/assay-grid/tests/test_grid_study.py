"""Step 12a: study.toml is read strictly. A bad question gives a clear message, not a guess."""

import pytest
from assay_grid import load_study
from grid_examples import GOOD_STUDY


def write(tmp_path, text):
    p = tmp_path / "study.toml"
    p.write_text(text, encoding="utf-8")
    return p


def test_a_good_study_loads(tmp_path):
    s = load_study(write(tmp_path, GOOD_STUDY))
    assert s.change.new_load_mw == 200.0 and s.change.bus == 59
    assert s.rules.rating.factor == 1.25
    assert s.tolerances.max_missed == 0  # default: no missed constraint is acceptable
    assert s.answer.columns.loading_unit == "percent"


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (("new_load_mw = 200.0", "new_load_mw = -5.0"), "change.new_load_mw"),
        (('study_type = "dc_n1_thermal"', 'study_type = "emt"'), "study_type"),
        (("factor = 1.25", "factor = 0.9"), "rules.rating.factor"),
        (("bus = 59", "bus = 59\nbuss = 60"), "change.buss"),  # a typo is caught
    ],
)
def test_a_bad_study_names_the_field(tmp_path, change, message):
    with pytest.raises(ValueError, match=message):
        load_study(write(tmp_path, GOOD_STUDY.replace(*change)))


def test_a_csv_answer_needs_its_columns(tmp_path):
    text = GOOD_STUDY.split("[answer.columns]")[0]
    with pytest.raises(ValueError, match="needs an \\[answer.columns\\]"):
        load_study(write(tmp_path, text))


def test_broken_toml_is_reported(tmp_path):
    with pytest.raises(ValueError, match="not valid TOML"):
        load_study(write(tmp_path, "study_id = "))
