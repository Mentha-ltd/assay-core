# Assay (`assay-core`)

Assay automates the verification of grid studies at scale. Builders automate the studies;
Assay checks that their results are right.

**Status: early.** The core, the sealed record, the agent runner and the snapshot grid check
(DC N-1 thermal, two independent reference tools) are built and tested on public grids.
Not yet tried on a customer's network.

## What it does

Assay checks the results of an AI agent, a surrogate model or a fixed workflow against the
full study the rules require (for example an AC N-1 contingency study), on many cases,
within a budget:

1. **Compares** each answer with a reference study, check by check, within tolerances
   written in `study.toml`. Missed overloads (safety errors) and extra ones (money errors)
   are reported separately.
2. **Separates** tool differences from AI errors (tool-agreement check).
3. **Measures** how often the system fails, with confidence intervals, and where.
4. **Seals** every trial in a hash-chained, append-only record with signed checkpoints,
   so any verdict can be reproduced later.

Assay never replaces a required study, and never delivers study answers itself.

## Packages

| Package | What it is |
|---|---|
| `src/assay_core` | Domain-free core: sealed record, checker kit, statistics engines. Four dependencies only |
| `packages/assay` | Harbor bridge: runs agents in containers, reads and classifies results |
| `packages/assay-grid` | Grid studies: study.toml, answer loaders (PowSyBl JSON, CSV), reference tools (pypowsybl, PYPOWER), tool agreement, check, seal, the `assay-grid` command |
| `packages/assay-store-postgres` | Postgres store: same calls as the DuckDB ledger, one chain per tenant |
| `packages/assay-sign` | Ed25519 signed checkpoints and write-once publishing |
| `examples/battery` | Battery test bench (frozen) |

Design and plan: the technical handover document, and `docs/handover.md` for working
details.

## Try it

Check two answers to an N-1 study on the public IEEE 118-bus grid (+200 MW of new load at
bus 59): the reference answer passes; an answer missing the severe overloads fails, and
Assay names each missed line.

```bash
uv sync
S=$PWD/packages/assay-grid/examples/pglib118/study.toml
cd /tmp
uv run --project ~/assay-core assay-grid reference $S --out reference.csv
awk -F, 'NR == 1 || $8 < 120' reference.csv > sloppy.csv
uv run --project ~/assay-core assay-grid check $S --answer reference.csv --ledger checks.duckdb
uv run --project ~/assay-core assay-grid check $S --answer sloppy.csv --ledger checks.duckdb --second-tool pypower
```

Exit codes: 0 pass, 1 fail, 2 no verdict (tool mismatch, reference failed, out of scope),
3 bad input.

## Develop

```bash
uv sync
uv run pytest -q
uv run ruff check . && uv run ruff format --check .
```

Postgres tests run when `ASSAY_PG_DSN` is set; see `docs/handover.md`, which also lists
what is built, the decisions taken and what comes next.

## Statistics engines in the core

The core also holds the engines that give honest ranges and failure rates. They work on any
table: your column names, your units.

### Use the engines

```python
import assay_core

# 1. CHECK (add condition="weather" to give each condition its own range)
report = assay_core.assess(
    df, forecast="forecast_mw", actual="actual_mw", sort_by="hour"
)
print(report)

# 2. EXPLAIN: where and why the misses happened
print(report.explain(df, by=["weather"], features=["temp_c"]))

# 3. RANGE (or side="floor" / side="ceiling")
model = assay_core.fit(df, "forecast_mw", "actual_mw", condition="weather")
lower, upper, borrowed = model.range(point=100.0, condition="windy")

# 4. SEAL
seal = assay_core.Sealer(
    agent_id="demo",
    model_version="1",
    target_name="wind_output",
    unit="MW",
    resolution_rule="metered MW, hourly mean",
)
claim_id = seal.claim_from(
    model, 100.0, target_start=t0, target_end=t1, condition="windy", as_of=now
)
seal.resolve(claim_id, actual=93.0)
seal.check().ok  # False if any sealed row was changed
```

A complete example that runs on made-up data: `examples/quickstart.py`.
Add `features=["temp", "load"]` to `assess` to judge each case in or out of scope.

### What the engines need

- A table with one row per past case: forecast, actual, optionally a time column, a
  condition column and input columns. At least 19 past cases for a two-sided 90% range
  (9 for a floor or ceiling). A condition with fewer cases borrows the pooled range and
  says so (`borrowed=True`).
- Rows with a missing forecast or actual are left out, and the report says how many
  (`missing="refuse"` raises an error instead).
- The forecast must have been made before the actual value was known. Assay cannot check this.

### Speed

Measured on made-up data, 100,000 rows, on the author's test machine (not on a customer's
data or machine): `assess` 1.3 seconds, with the scope check 3.0 seconds, `explain` 3.6
seconds. The fast versions are proven identical to the simple versions by tests that compare
them on random tables.

### Known limits of the engines (read these)

- Ranges assume future errors look like past errors. If the world changes, the hit rate
  falls. `assess` and `explain` show this as hit rate by time period, not as a promise.
- The scope check looks at each input column alone. An unusual combination of normal values
  passes. The 1% tail cut is a choice, not a theorem. On test data it flagged about 1.4% of
  harmless cases for every real shock it caught.
- `explain` finds where misses cluster. A cluster is a lead, not proof of the cause. It counts
  many groups at once and widens its intervals for that, so a mild real problem can be
  missed: on test data it found a cause that doubled the errors every time, and one that made
  them 1.5 times larger in 15 of 20 runs.
- Only numeric errors and floors or ceilings. Yes/no and probability forecasts need
  different methods and are not here yet.
- Hit rates are measured on rows treated as independent. Rows close in time are not.

### Method (sources)

- Split conformal prediction with the finite-sample rank correction, one tail at a time:
  Angelopoulos and Bates, "A Gentle Introduction to Conformal Prediction" (arXiv 2107.07511).
- Per-condition ranges (Mondrian conformal): Vovk et al., 2005.
- Adaptive version: Gibbs and Candes, 2021 (arXiv 2106.00170), with a cap so the range
  never becomes infinite.
- Intervals on hit rates: Wilson score interval (Brown, Cai and DasGupta, 2001), widened by
  the number of groups tested (Bonferroni).
- Hash chain: each record's SHA-256 depends on the one before it.
