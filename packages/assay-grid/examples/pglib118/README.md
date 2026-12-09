# Demo: check an answer to a grid study

```bash
# 1. The correct answer, from the reference study (pypowsybl). Open it in Excel if you like.
uv run assay-grid reference packages/assay-grid/examples/pglib118/study.toml --out reference.csv

# 2. A "sloppy agent": the same answer without the severe overloads (above 120%).
awk -F, 'NR == 1 || $8 < 120' reference.csv > sloppy.csv

# 3. Check both. The first passes (exit code 0); the second fails (exit code 1)
#    and names the missed line. Both are sealed in checks.duckdb.
uv run assay-grid check packages/assay-grid/examples/pglib118/study.toml --answer reference.csv --ledger checks.duckdb --model reference-copy
uv run assay-grid check packages/assay-grid/examples/pglib118/study.toml --answer sloppy.csv --ledger checks.duckdb --model sloppy-agent
```

Files written by the demo (`reference.csv`, `sloppy.csv`, `checks.duckdb`) are yours: do not
commit them.
