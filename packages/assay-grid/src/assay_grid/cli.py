"""assay-grid: the command an engineer runs. No Python needed.

    assay-grid reference study.toml --out reference.csv
        Run the reference study (pypowsybl) and write its answer as CSV.

    assay-grid check study.toml --answer answer.csv --ledger checks.duckdb --model my-agent
        Run the reference, compare the answer with it, print the verdict, and seal the
        check in the ledger if --ledger is given.

    assay-grid check study.toml --answer answer.csv --second-tool pypower
        Tool agreement first: a second, independent reference runs the same study, and
        constraints the two tools disagree on are reported as contested, not judged.

The grid case is study.toml's `case`, as a path relative to study.toml, or --case.
The answer is read as study.toml's [answer] table says; without one, as a CSV in the
layout `reference --out` writes.

Exit codes, so a pipeline can act on them:
    0 pass   1 fail   2 no verdict (tool mismatch, reference failed, out of scope)
    3 the inputs could not be read (study.toml, case or answer file)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from assay_grid.answer import StudyAnswer, SystemInfo
from assay_grid.check import CheckResult, judge, run_references
from assay_grid.loaders import (
    DEFAULT_COLUMNS,
    AnswerFileError,
    from_csv,
    from_powsybl_json,
    ieee_style_key,
    to_csv,
)
from assay_grid.study import Study, load_study

EXIT = {
    "pass": 0,
    "fail": 1,
    "tool_mismatch": 2,
    "reference_failed": 2,
    "out_of_scope": 2,
}
INPUT_ERROR = 3


def _pypower():  # imported only when asked for: pandapower is slow to import
    from assay_grid.ref_pandapower import PandapowerDC

    return PandapowerDC()


SECOND_TOOLS = {"pypower": _pypower}
SHOW = 10  # constraints listed on screen; the ledger keeps them all


class InputError(Exception):
    pass


def _case(study: Study, study_path: Path, given: str | None) -> Path:
    path = Path(given) if given else study_path.parent / study.case
    if not path.is_file():
        raise InputError(
            f"case file not found: {path}. Set `case` in study.toml to the file's path "
            "(relative to study.toml) or pass --case"
        )
    return path


def _answer(
    study: Study, study_path: Path, given: str | None, system: SystemInfo
) -> StudyAnswer:
    source = study.answer
    if given:
        path = Path(given)
    elif source is not None:
        path = study_path.parent / source.path
    else:
        raise InputError("no answer file: pass --answer or add an [answer] table")
    if not path.is_file():
        raise InputError(f"answer file not found: {path}")
    if source is not None and source.format == "powsybl_json":
        return from_powsybl_json(path, study.study_id, system, ieee_style_key)
    columns = (
        source.columns if source is not None and source.columns else DEFAULT_COLUMNS
    )
    return from_csv(path, columns, study.study_id, system)


def _print_result(result: CheckResult) -> None:
    print(result.summary())
    for reason in result.reasons:
        print(f"  - {reason}")
    for title, items in (
        ("MISSED (safety: overload not found)", result.missed),
        ("EXTRA (money: overload that is not there)", result.extra),
    ):
        if items:
            print(f"  {title}:")
            for c in items[:SHOW]:
                print(
                    f"    line {c.monitored} after outage {c.outage}: {c.loading_pct:.1f}%"
                )
            if len(items) > SHOW:
                print(f"    ... and {len(items) - SHOW} more (all are in the ledger)")
    if result.contested or result.excused_outages:
        print(
            f"  tool agreement: {len(result.contested)} constraints contested and "
            f"{result.excused_outages} outages solved by one tool only: not judged"
        )


def _reference(args: argparse.Namespace) -> int:
    from assay_grid.ref_pypowsybl import PypowsyblDC

    study_path = Path(args.study)
    study = load_study(study_path)
    tool = PypowsyblDC()
    answer = tool.run(study, _case(study, study_path, args.case))
    to_csv(answer, Path(args.out))
    print(
        f"{study.study_id}: {len(answer.constraints)} constraints, "
        f"{answer.extensions['outages_run']} outages, {answer.extensions['seconds']} s "
        f"-> {args.out}"
    )
    return 0


def _check(args: argparse.Namespace) -> int:
    from assay_grid.ref_pypowsybl import PypowsyblDC
    from assay_grid.seal import to_trial

    study_path = Path(args.study)
    study = load_study(study_path)
    case = _case(study, study_path, args.case)
    system = SystemInfo(name=args.system, model=args.model, harness=args.harness)
    answer = _answer(study, study_path, args.answer, system)

    tool = PypowsyblDC()
    second_tool = SECOND_TOOLS[args.second_tool]() if args.second_tool else None
    reference, second, early = run_references(study, case, tool, second_tool)
    if early is not None:
        result = early
    else:
        assert reference is not None
        result = judge(study, answer, reference, second)
    _print_result(result)

    if args.ledger:
        from assay_core.record.store import Ledger

        trial, items = to_trial(
            study,
            answer,
            result,
            case,
            reference=reference,
            second_reference=second,
            campaign_id=args.campaign,
        )
        ledger = Ledger(args.ledger)
        try:
            ledger.add_trial(trial, items)
            print(f"sealed: trial {trial.trial_id} in {args.ledger}")
        except ValueError:
            print(f"already sealed: trial {trial.trial_id} in {args.ledger}")
        print(f"ledger head: {ledger.head()}  (verify: {ledger.verify().ok})")
        ledger.close()
    else:
        print("not sealed (add --ledger FILE to keep a sealed record)")
    return EXIT[result.verdict]


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="assay-grid", description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="command", required=True)

    r = sub.add_parser(
        "reference", help="run the reference study, write its answer as CSV"
    )
    r.add_argument("study", help="path to study.toml")
    r.add_argument("--out", required=True, help="CSV file to write")
    r.add_argument("--case", help="grid case file (default: `case` in study.toml)")
    r.set_defaults(run=_reference)

    c = sub.add_parser("check", help="check an answer against the reference")
    c.add_argument("study", help="path to study.toml")
    c.add_argument("--answer", help="answer file (default: [answer] in study.toml)")
    c.add_argument("--case", help="grid case file (default: `case` in study.toml)")
    c.add_argument("--ledger", help="DuckDB ledger file to seal the check in")
    c.add_argument("--campaign", default="manual", help="campaign id (default: manual)")
    c.add_argument("--system", default="unnamed", help="name of the system under test")
    c.add_argument("--model", help="model under test, if any")
    c.add_argument("--harness", help="harness under test, if any")
    c.add_argument(
        "--second-tool",
        choices=sorted(SECOND_TOOLS),
        help="run a second reference tool first and leave out what the tools disagree on",
    )
    c.set_defaults(run=_check)
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        return args.run(args)
    except (InputError, AnswerFileError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return INPUT_ERROR


if __name__ == "__main__":
    raise SystemExit(main())
