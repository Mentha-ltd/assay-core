"""Read a constraint list from the files tools already produce.

- PowSyBl security analysis results JSON (what pypowsybl's export_to_json writes)
- CSV exported from PSS/E, PowerWorld, PowerFactory, Excel or a script, with the column
  names given in study.toml. Comma or semicolon separated; decimal commas accepted.

Rule: a file Assay cannot read is refused with a message that says why. Nothing is guessed.
"""

from __future__ import annotations

import csv
import json
import re
from collections.abc import Callable, Mapping
from pathlib import Path

from pydantic import ValidationError

from assay_grid.answer import BranchKey, Constraint, Outage, StudyAnswer, SystemInfo
from assay_grid.study import Columns

IEEE_ID = re.compile(r"^[LT](\d+)-(\d+)-(\w+)$")
LIMIT_TYPES = {
    "CURRENT": "current",
    "ACTIVE_POWER": "active_power",
    "APPARENT_POWER": "apparent_power",
}


class AnswerFileError(ValueError):
    """The answer file cannot be read as a constraint list."""


def ieee_style_key(element_id: str) -> BranchKey:
    """PowSyBl's IEEE test-case ids: 'L59-61-1' (line), 'T8-5-1' (transformer)."""
    m = IEEE_ID.match(element_id)
    if not m:
        raise AnswerFileError(f"cannot read bus numbers from element id {element_id!r}")
    return BranchKey(a=int(m.group(1)), b=int(m.group(2)), circuit=m.group(3))


# ---- PowSyBl JSON -----------------------------------------------------------------------


def from_powsybl_json(
    path: Path,
    study_id: str,
    system: SystemInfo,
    branch_key: Callable[[str], BranchKey] | Mapping[str, BranchKey] = ieee_style_key,
) -> StudyAnswer:
    """Post-contingency limit violations become constraints.

    branch_key turns a PowSyBl element id into a BranchKey: a function, or a dict built
    from the network. Violations on both sides of a branch count once, at the higher
    loading. A contingency that did not converge is kept in unknown_outages: its result
    is unknown, which must never read as "no constraints"."""
    to_key = branch_key.__getitem__ if isinstance(branch_key, Mapping) else branch_key

    def key(element_id: str) -> BranchKey:
        try:
            return to_key(element_id)
        except KeyError as exc:
            raise AnswerFileError(
                f"element {element_id!r} is not in the network"
            ) from exc

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        version = str(data["version"])
        results = data["postContingencyResults"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise AnswerFileError(
            f"{path}: not a PowSyBl security analysis result"
        ) from exc
    if not version.startswith("1."):
        raise AnswerFileError(
            f"{path}: result format version {version} is not supported"
        )

    best: dict[tuple[Outage, BranchKey], Constraint] = {}
    unknown: set[Outage] = set()
    for res in results:
        contingency = res["contingency"]
        outage = Outage(
            branches=frozenset(key(e["id"]) for e in contingency["elements"])
        )
        if res.get("status") != "CONVERGED":
            unknown.add(outage)
            continue
        for v in res["limitViolationsResult"]["limitViolations"]:
            if v["limitType"] not in LIMIT_TYPES:
                continue  # voltage limits are not thermal constraints
            if not v["limit"] > 0:
                raise AnswerFileError(f"{path}: violation with limit {v['limit']}")
            c = Constraint(
                outage=outage,
                monitored=key(v["subjectId"]),
                loading_pct=100.0 * abs(v["value"]) / v["limit"],
                limit_type=LIMIT_TYPES[v["limitType"]],
                outage_label=contingency["id"],
            )
            old = best.get(c.key)
            if old is None or c.loading_pct > old.loading_pct:
                best[c.key] = c
    return StudyAnswer(
        study_id=study_id,
        system=system,
        constraints=list(best.values()),
        unknown_outages=frozenset(unknown),
    )


# ---- CSV --------------------------------------------------------------------------------


def _number(text: str, where: str) -> float:
    t = text.strip().replace("%", "").replace(" ", "")
    if "," in t and "." not in t:
        t = t.replace(",", ".")  # decimal comma, as in European Excel exports
    try:
        return float(t)
    except ValueError:
        raise AnswerFileError(f"{where}: {text!r} is not a number") from None


def _bus(text: str, where: str) -> int:
    value = _number(text, where)
    if value != int(value):
        raise AnswerFileError(f"{where}: bus number {text!r} is not a whole number")
    return int(value)


def from_csv(
    path: Path, columns: Columns, study_id: str, system: SystemInfo
) -> StudyAnswer:
    """One row per constraint. Columns are named in study.toml, so any tool's export works."""
    try:
        text = path.read_text(encoding="utf-8-sig")  # -sig: drops Excel's invisible BOM
    except (OSError, UnicodeError) as exc:
        raise AnswerFileError(f"{path}: cannot read the file as UTF-8 text") from exc
    first = text.splitlines()[0] if text.strip() else ""
    delimiter = ";" if first.count(";") > first.count(",") else ","
    reader = csv.DictReader(text.splitlines(), delimiter=delimiter)
    header = [h.strip() for h in (reader.fieldnames or [])]
    reader.fieldnames = header
    wanted = [
        c
        for c in (
            columns.monitored_from_bus,
            columns.monitored_to_bus,
            columns.monitored_circuit,
            columns.outage_from_bus,
            columns.outage_to_bus,
            columns.outage_circuit,
            columns.loading,
            columns.outage_label,
        )
        if c is not None
    ]
    missing = [c for c in wanted if c not in header]
    if missing:
        raise AnswerFileError(
            f"{path}: column(s) {missing} not found; the file has: {header}"
        )
    scale = 100.0 if columns.loading_unit == "fraction" else 1.0
    out = []
    for n, row in enumerate(reader, start=2):  # row 1 is the header
        where = f"{path} row {n}"
        if not any((v or "").strip() for v in row.values()):
            continue  # blank line
        try:
            monitored = BranchKey(
                a=_bus(row[columns.monitored_from_bus], where),
                b=_bus(row[columns.monitored_to_bus], where),
                circuit=row[columns.monitored_circuit]
                if columns.monitored_circuit
                else "1",
            )
            outage_branch = BranchKey(
                a=_bus(row[columns.outage_from_bus], where),
                b=_bus(row[columns.outage_to_bus], where),
                circuit=row[columns.outage_circuit] if columns.outage_circuit else "1",
            )
            out.append(
                Constraint(
                    outage=Outage(branches=frozenset({outage_branch})),
                    monitored=monitored,
                    loading_pct=scale * _number(row[columns.loading], where),
                    outage_label=row[columns.outage_label]
                    if columns.outage_label
                    else None,
                )
            )
        except ValidationError as exc:
            raise AnswerFileError(f"{where}: {exc.errors()[0]['msg']}") from None
    try:
        return StudyAnswer(study_id=study_id, system=system, constraints=out)
    except ValidationError as exc:
        raise AnswerFileError(f"{path}: {exc.errors()[0]['msg']}") from None


# ---- writing an answer as CSV -----------------------------------------------------------

DEFAULT_COLUMNS = Columns(
    monitored_from_bus="Branch From",
    monitored_to_bus="Branch To",
    monitored_circuit="Branch Ckt",
    outage_from_bus="Outage From",
    outage_to_bus="Outage To",
    outage_circuit="Outage Ckt",
    loading="% Loading",
    outage_label="Contingency",
)


def to_csv(answer: StudyAnswer, path: Path) -> None:
    """Write an answer in the CSV layout of DEFAULT_COLUMNS: one row per constraint.

    Used to hand the reference answer to an engineer, who can open it in Excel."""
    c = DEFAULT_COLUMNS
    header = [
        c.outage_label, c.outage_from_bus, c.outage_to_bus, c.outage_circuit,
        c.monitored_from_bus, c.monitored_to_bus, c.monitored_circuit, c.loading,
    ]  # fmt: skip
    rows = []
    for con in sorted(
        answer.constraints, key=lambda x: (str(x.outage), str(x.monitored))
    ):
        if len(con.outage.branches) != 1:
            raise AnswerFileError("CSV holds single-branch outages only")
        (out,) = con.outage.branches
        m = con.monitored
        rows.append(
            [
                con.outage_label or str(con.outage),
                out.a,
                out.b,
                out.circuit,
                m.a,
                m.b,
                m.circuit,
                f"{con.loading_pct:.4f}",
            ]
        )
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
