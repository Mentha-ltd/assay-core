"""Step 12a: the same study answer, from PowSyBl JSON, a PSS/E-style CSV or a European
Excel export, reads as the same constraint list."""

import json

import pytest
from assay_grid import (
    AnswerFileError,
    BranchKey,
    from_csv,
    from_powsybl_json,
    ieee_style_key,
)
from assay_grid.study import Columns
from grid_examples import DATA, PSSE_COLUMNS, SYSTEM


def keys(answer):
    return {(str(c.outage), str(c.monitored)) for c in answer.constraints}


EXPECTED = {("59-61(1)", "59-60(1)"), ("5-8(1)", "4-5(1)")}


def test_powsybl_json_reads_thermal_violations_once_per_line():
    ans = from_powsybl_json(DATA / "powsybl_result.json", "s", SYSTEM)
    assert keys(ans) == EXPECTED  # voltage violation ignored, two sides counted once
    by = {str(c.monitored): c for c in ans.constraints}
    assert by["59-60(1)"].loading_pct == pytest.approx(112.4)  # the higher side
    assert by["4-5(1)"].loading_pct == pytest.approx(115.0)  # sign of the flow ignored
    assert by["4-5(1)"].limit_type == "active_power"


def test_a_psse_style_csv_gives_the_same_constraints():
    assert (
        keys(from_csv(DATA / "psse_export.csv", PSSE_COLUMNS, "s", SYSTEM)) == EXPECTED
    )


def test_a_european_excel_export_gives_the_same_constraints(tmp_path):
    p = tmp_path / "excel.csv"  # semicolons, decimal commas, Excel's BOM, a blank line
    p.write_text(
        "\ufeffContingency;Outage From;Outage To;Outage Ckt;Branch From;Branch To;"
        "Branch Ckt;% Loading\n"
        "SINGLE 59-61(1);61;59;1;59;60;1;112,4\n"
        "\n"
        "SINGLE T8-5(1);8;5;1;4;5;1;115,0\n",
        encoding="utf-8",
    )
    ans = from_csv(p, PSSE_COLUMNS, "s", SYSTEM)
    assert keys(ans) == EXPECTED
    assert {c.loading_pct for c in ans.constraints} == {112.4, 115.0}


def test_loading_given_as_a_fraction_is_converted(tmp_path):
    p = tmp_path / "f.csv"
    p.write_text("of,ot,mf,mt,load\n59,61,59,60,1.124\n", encoding="utf-8")
    cols = Columns(
        monitored_from_bus="mf",
        monitored_to_bus="mt",
        outage_from_bus="of",
        outage_to_bus="ot",
        loading="load",
        loading_unit="fraction",
    )
    (c,) = from_csv(p, cols, "s", SYSTEM).constraints
    assert c.loading_pct == pytest.approx(112.4) and c.monitored.circuit == "1"


def test_a_missing_column_lists_the_columns_the_file_has(tmp_path):
    p = tmp_path / "f.csv"
    p.write_text("From,To,Loading\n1,2,110\n", encoding="utf-8")
    with pytest.raises(
        AnswerFileError, match=r"not found; the file has: \['From', 'To', 'Loading'\]"
    ):
        from_csv(p, PSSE_COLUMNS, "s", SYSTEM)


@pytest.mark.parametrize(
    ("row", "message"),
    [
        ("X,61,59,1,59,60,1,high", "row 2: 'high' is not a number"),
        ("X,61,59,1,59.5,60,1,110", "row 2: bus number '59.5'"),
        ("X,61,59,1,60,60,1,110", "row 2: .*two different buses"),
    ],
)
def test_a_bad_row_names_its_row(tmp_path, row, message):
    p = tmp_path / "f.csv"
    header = (DATA / "psse_export.csv").read_text().splitlines()[0]
    p.write_text(f"{header}\n{row}\n", encoding="utf-8")
    with pytest.raises(AnswerFileError, match=message):
        from_csv(p, PSSE_COLUMNS, "s", SYSTEM)


def test_an_unsolved_contingency_is_unknown_not_clean(tmp_path):
    data = json.loads((DATA / "powsybl_result.json").read_text())
    data["postContingencyResults"][1]["status"] = "FAILED"
    p = tmp_path / "r.json"
    p.write_text(json.dumps(data))
    ans = from_powsybl_json(p, "s", SYSTEM)
    assert [str(o) for o in ans.unknown_outages] == ["5-8(1)"]
    assert keys(ans) == {("59-61(1)", "59-60(1)")}  # its constraint is not invented


def test_unknown_elements_and_other_files_are_refused(tmp_path):
    with pytest.raises(AnswerFileError, match="not in the network"):
        from_powsybl_json(DATA / "powsybl_result.json", "s", SYSTEM, branch_key={})
    p = tmp_path / "x.json"
    p.write_text('{"hello": 1}')
    with pytest.raises(AnswerFileError, match="not a PowSyBl security analysis result"):
        from_powsybl_json(p, "s", SYSTEM)


def test_a_network_id_map_can_replace_the_ieee_naming():
    id_map = {
        "L59-61-1": BranchKey(a=59, b=61),
        "L59-60-1": BranchKey(a=59, b=60),
        "T8-5-1": BranchKey(a=5, b=8),
        "L4-5-1": BranchKey(a=4, b=5),
        "L1-2-1": BranchKey(a=1, b=2),
    }
    assert (
        keys(from_powsybl_json(DATA / "powsybl_result.json", "s", SYSTEM, id_map))
        == EXPECTED
    )


def test_ieee_style_ids():
    assert ieee_style_key("T8-5-1") == BranchKey(a=5, b=8, circuit="1")
    with pytest.raises(AnswerFileError):
        ieee_style_key("NHV1_NHV2_1")


def test_a_real_pypowsybl_export_reads(tmp_path):
    """data/powsybl_real_eurostag.json was written by pypowsybl 1.17.1's export_to_json
    (format version 1.10) on its Eurostag tutorial network, AC, a line and a transformer out.
    Its element ids are names, not bus numbers, so the network's id map is given."""
    id_map = {
        "NHV1_NHV2_1": BranchKey(a=1, b=2, circuit="1"),
        "NHV1_NHV2_2": BranchKey(a=1, b=2, circuit="2"),
        "NGEN_NHV1": BranchKey(a=0, b=1, circuit="1"),
        "NHV2_NLOAD": BranchKey(a=2, b=3, circuit="1"),
    }
    ans = from_powsybl_json(DATA / "powsybl_real_eurostag.json", "s", SYSTEM, id_map)
    by = {(str(c.outage), str(c.monitored)): c for c in ans.constraints}
    c = by[("1-2(1)", "1-2(2)")]  # line 1 out: parallel line 2 overloads
    assert c.limit_type == "current"
    assert c.loading_pct == pytest.approx(100 * 1047.8257692377492 / 500.0)
    assert all(x.limit_type != "voltage" for x in ans.constraints)
    # outage 2 cuts the generator off: pypowsybl reports SOLVER_FAILED
    assert [str(o) for o in ans.unknown_outages] == ["0-1(1)"]
