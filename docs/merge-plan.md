# Merge plan: Alessio's gb-power-data into assay-core

Status: draft v2, 1 December 2026. Direction: Assay architecture v0.4 and
"Assay on Harbor: the design in our shared words".

## Rule

For each part, we compare Alessio's version with assay-core's and keep the better one.
"Better" means, in this order:

1. It fits the v0.4 direction.
2. It has tests that pass.
3. It keeps the core free of the network and of heavy packages.
4. It is simpler to read and maintain.

No side wins by default. Where both have something good, we join them.

## The big picture

- **Harbor runs the trials** (the inner loop): agent and environment in boxes, repeats,
  traces, `reward.json`.
- **Assay decides which trials to run and what they mean** (the outer loop): conditions,
  model and harness versions, failure rates with margins of error, causes, cost, stop rule.
- **First test bed: the battery case**, built from Alessio's code. Second: Grid2Op.
  Third: the SCADA Skill, as a noise test only.

## What we compared

- Alessio: `gb-power-data` 0.1.0, about 120 own files, 36 test files in `tests/` and
  11 Postgres test files at the root.
- assay-core: branch `autonomy-level` (commit 8c63f39), about 3,100 lines in `src/`.

## Decisions, part by part

| Part | Alessio | assay-core | Winner | Slot |
|---|---|---|---|---|
| Hash chain (`chain.py`) | identical | identical | either (same code) | Core record |
| Claim and Resolution (`models.py`) | both limits required | one-sided claims allowed | assay-core | Core record |
| DuckDB store (`store.py`) | same logic, better docstrings | same logic, one-sided support | assay-core logic + Alessio's docstrings | Core record |
| Postgres store (`postgres.py`, `postgres_store.py`, 1,528 lines + 11 tests) | yes: tenants, append in one transaction, receipts | none | Alessio | Add-on `assay-store-postgres`, for shadow mode and live use |
| Signed checkpoints (Ed25519, S3 Object Lock) | yes | head published by hand | Alessio | Add-on; closes the "full rewrite" gap in buyer-readiness |
| Battery physics (`physics/adapter.py`): `respond(schedule, state) -> verdict` | yes | none | Alessio | **Checker** now (it checks a whole schedule). A `step()` is cut out of it for the battery **environment** |
| Perfect-foresight optimiser (`optimise/dispatch.py`, Linopy + HiGHS) | yes | none | Alessio | **Oracle, upper level** (the 100% line) |
| Capture rate (`value/money.py`): share of perfect-foresight revenue, in £ | yes | `rank.py` turns ranks into euros | Alessio | **The agent's score in money** |
| Physical scope (`physics/scope.py`) | yes | none | Alessio | Battery case; later a cause rule (spec side) |
| Input scope (`scopegate/gate.py`) | 59 lines | `scope.py`, 153 lines, walk-forward | assay-core | Core |
| Split conformal (`calibration/split_conformal.py`) | 71 lines | `bounds.py`, `conditional.py`, `adaptive.py`, `onesided.py` | assay-core | Core |
| LLM agent (`agent/dispatch_agent.py`, DSPy ReAct, model from `CALIBRA_LM`) | yes | none | Alessio | First real agent, run as a **Harbor agent** |
| Agent tools over MCP (`scope_check`, `explain_flag`, `make_claim`) | yes | none | Alessio | Part of that agent's harness, not Assay |
| Future-data guard in Claim (`data_cutoff <= as_of`) | yes | yes | both | Reused in the environment template against information leaks |
| PyPSA cross-check (`crosscheck/`) | yes | none | Alessio | Validity check |
| Elexon prices (`ingest/`, `validate/`, `pipelines/`) | yes | none | Alessio | Battery case data; later p(x) for importance sampling |
| API, tenants, remote | yes | none | parked | Not needed now. Kept in the add-on, not wired in |
| Agent prompt tuning (`agent/tune.py`) | yes | none | outside Assay | Engineer's side. Assay tests agents, it does not tune them |
| zenml, plotly, blast-lite | listed | none | dropped | Not imported by the kept parts |

## Target layout

One repo, several packages (a uv workspace):

    assay-core/
      src/assay_core/           core: sums only, no network, 4 packages
        record/                 claims, resolutions, trials, chain for any record kind
        checks/                 checker kit: limit checks, margin to limit, energy balance
        plan/                   falsification, importance sampling, Bayesian choice, pairing
      packages/
        assay/                  command line + thin Harbor bridge (Harbor version pinned)
        assay-store-postgres/   Alessio's Postgres store + signed checkpoints
      examples/
        toy-tank/               tiny second environment: proves nothing battery-specific leaked
        battery/                Alessio's physics, oracle, agent, prices, capture rate
        grid2op/                later

The buyer installs `assay`. It brings `assay-core` (4 packages, no network) and Harbor.
Only `assay` and Harbor touch the network: model API calls and container images.

## Four guards so Grid2Op needs no rewrite

The environment interface has the Gymnasium shape: `reset(seed, options)` and `step(action)`.

1. **Action shape.** Shared code never reads the action. It passes it through as opaque data.
2. **Condition types.** The condition record holds numbers *and* categories
   (for example a scenario name, or which line fails).
3. **Number of limits.** The checker kit takes a list of limits of any length and reports the
   smallest margin and which limit it was.
4. **Time step.** The step length lives in the case config, never in shared code.

Test: the toy tank and the battery both run through the shared code with no change.

## What changes in assay-core

1. Add the Trial record (v0.4 section 11, plus `condition` as numbers and categories,
   `weight`, `proposal_id`, `purpose`, `env_seed`, `agent_seed`) and a table of per-item results.
2. Make the chain and `verify()` accept any record kind, not only claims and resolutions.
3. Keep one Wilson function (today there are two: `coverage.py` and `explain.py`).
4. Add version tags (model, agent harness, environment, checker) and a currency field.
5. Add the checker kit.
6. Change the headline to "evaluation harness for agents on physical assets".

## Notes on Harbor

- `reward.json` accepts numbers only. Pass/fail (1 or 0), margin to limit and severity go
  there. Cause labels do not: Assay's cause rules run afterwards, on the trace.
- All contact with Harbor goes through one small module. If Harbor stops fitting, only that
  module changes.

## Shared tests for the two stores

The DuckDB store (core) and the Postgres store (add-on) must behave the same.
Alessio's atomicity, concurrency, rollback and tamper tests become one test suite that both
stores must pass.

## Dependency fixes found

- `psycopg`, `cryptography` and `boto3` are imported but not listed in `pyproject.toml`.
  The Postgres add-on must list them.
- Signing keys are read from `keys/*.pem` at run time. No key file is in the repo, and none
  must ever be committed. Add `keys/` to `.gitignore`.

## Order of work

| # | Step | Test that must pass first |
|---|---|---|
| 1 | Repo layout (workspace) | Core still has 4 packages and the no-network test passes |
| 2 | Trial record + chain for any kind | A stub trial is stored and read back identical; editing it makes `verify()` fail |
| 3 | Checker kit: limits, margin, energy balance | A stub breaking each limit is caught; a stub that creates energy is caught |
| 4 | Toy tank environment | Runs through the shared code with a number and a category condition |
| 5 | Battery: cut `step()` out of the physics adapter | Same answers as `respond()` on a recorded schedule |
| 6 | Harbor bridge | The oracle agent passes a battery task; the null agent fails it |
| 7 | Battery oracle at two levels: perfect foresight (exists) + rolling horizon (new) | Rolling horizon scores at or below perfect foresight on every day |
| 8 | Dispatch agent as a Harbor agent, acting through `step()` | One trial lands in the record with its capture rate |
| 9 | Postgres add-on + shared store tests | Alessio's tests pass on Postgres, and the same tests pass on DuckDB |
| 10 | Signed checkpoints add-on | A rebuilt chain fails against a signed published head |
| 11 | Clean-up: one Wilson, headline, remove what lost | All tests pass |

Then the methods: falsification, importance sampling and Bayesian choice on the toy and the
battery, then Grid2Op.

## Decisions taken (1 December 2026)

1. **Both Postgres files are kept**, in the `assay-store-postgres` add-on.
   `postgres_store.py` has the same methods as the DuckDB store, so the shared store tests run
   against it. `postgres.py` (event ledger with tenants and receipts) sits beside it.
2. **zenml, plotly and blast-lite are dropped.** None of the kept parts imports them.
3. **The physics adapter mixes checks and the energy update in one loop**, one pass per
   interval. Step 5 lifts the loop body into `step()`; `respond()` then calls `step()` for
   each interval. Two additions: the margin to each limit as a number (MWh, MW), and the
   interval where a limit was broken. The adapter cuts a bad action down to the allowed value
   and records a violation; the checker counts any violation as a failure.
4. **Pillswood's numbers stay private.** The battery example uses a made-up site with
   realistic numbers. Real site settings live in a local file listed in `.gitignore`.
   This is done before any battery code is pushed. The private Pillswood config is used for
   the first sim-to-real check against public BMRS dispatch data. Results stay internal
   until the owner agrees.