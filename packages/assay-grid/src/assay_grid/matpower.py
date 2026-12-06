"""Read MATPOWER cases (PGLib-OPF and others) into pypowsybl.

pypowsybl reads MATPOWER only as a binary .mat file. PGLib publishes text .m files.
read_matpower_m() reads the text file into arrays; load_matpower() writes a temporary
.mat file with scipy and loads it. Only the tables a power-flow study needs are kept:
baseMVA, bus, gen, branch.

case_hash() is the data hash sealed with every trial. Windows line endings are turned
into Unix ones first, so the same case gives the same hash on every computer.
"""

from __future__ import annotations

import hashlib
import re
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

_TABLE = re.compile(r"mpc\.(bus|gen|branch)\s*=\s*\[(.*?)\];", re.DOTALL)
_BASE = re.compile(r"mpc\.baseMVA\s*=\s*([0-9.eE+-]+)\s*;")


class CaseFileError(ValueError):
    """The case file cannot be read. The message names the file and the problem."""


def case_hash(path: Path) -> str:
    data = path.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def read_matpower_m(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8", errors="replace")
    base = _BASE.search(text)
    if base is None:
        raise CaseFileError(f"{path}: no 'mpc.baseMVA = ...;' line")
    tables: dict[str, np.ndarray] = {}
    for name, body in _TABLE.findall(text):
        rows = []
        for line in body.splitlines():
            line = line.split("%")[0].strip().rstrip(";").strip()
            if line:
                rows.append([float(x) for x in line.split()])
        tables[name] = np.array(rows, dtype=float)
    missing = {"bus", "gen", "branch"} - set(tables)
    if missing:
        raise CaseFileError(f"{path}: missing tables {sorted(missing)}")
    return {"version": "2", "baseMVA": float(base.group(1)), **tables}


def load_matpower(path: Path) -> Any:
    """Return a pypowsybl Network from a MATPOWER .m or .mat file."""
    import pypowsybl as pp  # heavy: imported only when a case is loaded

    if path.suffix == ".mat":
        return pp.network.load(str(path))
    if path.suffix != ".m":
        raise CaseFileError(f"{path}: expected a .m or .mat MATPOWER file")
    import scipy.io

    mpc = read_matpower_m(path)
    with tempfile.TemporaryDirectory() as tmp:
        mat = Path(tmp) / f"{path.stem}.mat"
        scipy.io.savemat(str(mat), {"mpc": mpc})
        return pp.network.load(str(mat))
