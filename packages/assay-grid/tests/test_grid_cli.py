"""Step 12b-5: the assay-grid command, run as an engineer would."""

import csv

import pytest
from assay_grid.cli import main
from assay_grid.loaders import DEFAULT_COLUMNS, from_csv, to_csv
from grid_examples import DATA, SYSTEM
from test_grid_check import REF, A, B, _answer

from assay_core.record.store import Ledger

CASE = DATA / "pglib_opf_case118_ieee.m"


def _study(tmp_path, study_type="dc_n1_thermal", case=CASE):
    path = tmp_path / "study.toml"
    path.write_text(
        f'study_id = "s1"\ncase = "{case.as_posix()}"\nstudy_type = "{study_type}"\n'
        "[change]\nnew_load_mw = 200.0\nbus = 59\n",
        encoding="utf-8",
    )
    return path


# --- CSV written by Assay reads back the same ---------------------------------------------


def test_csv_round_trip(tmp_path):
    out = tmp_path / "a.csv"
    to_csv(_answer(A, B), out)
    back = from_csv(out, DEFAULT_COLUMNS, "s1", SYSTEM)
    assert back.by_key().keys() == REF.by_key().keys()


# --- input errors: exit code 3, plain message -------------------------------------------------


def test_missing_answer_file(tmp_path, capsys):
    assert main(["check", str(_study(tmp_path)), "--answer", "nope.csv"]) == 3
    assert "answer file not found" in capsys.readouterr().err


def test_missing_case_file(tmp_path, capsys):
    study = _study(tmp_path, case=tmp_path / "missing.m")
    assert main(["check", str(study), "--answer", "x.csv"]) == 3
    assert "case file not found" in capsys.readouterr().err


def test_bad_study_file(tmp_path, capsys):
    bad = tmp_path / "study.toml"
    bad.write_text('study_id = "s1"\n', encoding="utf-8")
    assert main(["check", str(bad), "--answer", "x.csv"]) == 3
    assert "not valid" in capsys.readouterr().err


# --- the demo, end to end ----------------------------------------------------------------------


@pytest.fixture
def reference_csv(tmp_path):
    pytest.importorskip("pypowsybl")
    out = tmp_path / "reference.csv"
    assert main(["reference", str(_study(tmp_path)), "--out", str(out)]) == 0
    return out


def test_reference_answer_passes_and_is_sealed(tmp_path, reference_csv, capsys):
    ledger = tmp_path / "checks.duckdb"
    argv = ["check", str(_study(tmp_path)), "--answer", str(reference_csv)]
    assert main([*argv, "--ledger", str(ledger), "--model", "copy"]) == 0
    out = capsys.readouterr().out
    assert "PASS" in out and "sealed: trial s1:" in out and "verify: True" in out
    assert main([*argv, "--ledger", str(ledger), "--model", "copy"]) == 0
    assert "already sealed" in capsys.readouterr().out
    led = Ledger(ledger)
    assert led.con.execute("SELECT count(*) FROM trials").fetchone()[0] == 1
    led.close()


def test_sloppy_answer_fails_and_names_the_missed_lines(
    tmp_path, reference_csv, capsys
):
    sloppy = tmp_path / "sloppy.csv"
    with reference_csv.open(encoding="utf-8") as f:
        rows = list(csv.reader(f))
    with sloppy.open("w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows([rows[0], *[r for r in rows[1:] if float(r[7]) < 120]])
    code = main(["check", str(_study(tmp_path)), "--answer", str(sloppy)])
    out = capsys.readouterr().out
    assert code == 1
    assert "FAIL" in out and "MISSED (safety" in out and "158.3%" in out
    assert "not sealed" in out


def test_study_the_reference_cannot_run_gives_exit_2(tmp_path, reference_csv, capsys):
    study = _study(tmp_path, study_type="ac_n1_thermal")
    assert main(["check", str(study), "--answer", str(reference_csv)]) == 2
    assert "OUT_OF_SCOPE" in capsys.readouterr().out
