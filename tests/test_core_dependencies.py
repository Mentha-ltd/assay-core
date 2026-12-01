# Gate for buyers: the core package declares exactly four runtime packages.
# Heavier code (Harbor bridge, Postgres store, examples) lives in other packages
# of the same repo, never in the core.
import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORE_PACKAGES = {"duckdb", "numpy", "pandas", "pydantic"}


def _name(requirement: str) -> str:
    return re.split(r"[<>=!~\[; ]", requirement, maxsplit=1)[0].lower()


def test_core_declares_only_four_packages():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))[
        "project"
    ]
    names = {_name(r) for r in project["dependencies"]}
    assert names == CORE_PACKAGES, f"core dependencies changed: {sorted(names)}"


def test_workspace_members_are_outside_the_core():
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    members = config["tool"]["uv"]["workspace"]["members"]
    assert members, "no workspace members declared"
    assert all(not m.startswith("src") for m in members), (
        "a member sits inside the core"
    )
