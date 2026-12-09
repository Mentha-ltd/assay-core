# Assay: working handover for the CTO

This file says how to work in this repo today: what is built, how to run it, what was
decided, and what comes next. The documents "Assay — Technical Handover v2" and "Assay —
Problem, Evidence and Pilots (Results 0 and 3)" say what Assay is, why, and the pilot experiments.
Keep this file up to date: when a fact here changes, change it in the same pull request.

Labels: [C] cited or measured by us, [D] derived, [H] judgement not yet checked.

## 0. Start here

- **What Assay is:** software that checks the answers of AI grid studies (an AI agent, a
  surrogate or a fixed workflow) against a full reference study, and seals every check in a
  tamper-evident record. Assay never delivers study answers itself.
- **State (Dec 2026):** the snapshot study loop works end to end on the public IEEE 118 grid:
  study file, two independent reference tools, tool agreement, check, verdict, seal, one
  command (section 2.1).
- **Next job: Result 0** (section 6): AI agents (2 or 3 language models × 2 harnesses) run a
  snapshot N-1 study inside Harbor; Assay grades every answer. Start with the grid task.
- **Rule that shapes every design choice:** pilots are demonstrations. Assay must work on any
  user's input. No pilot detail (case name, bus number) goes into package code (section 3).

## 1. Repo map

| Path | What it is | Status |
|---|---|---|
| `src/assay_core/record/` | Sealed record: claims, resolutions, trials, trial items; SHA-256 hash chain; DuckDB ledger. Every trial carries `hashes` (name → SHA-256) of its inputs and outputs | Done |
| `src/assay_core/checks/` | Checker kit: limits with units, margins, scale, energy balance | Done |
| `src/assay_core/env.py` | Environment protocol (`reset`/`step`) and `run_episode` | Done |
| `src/assay_core/*.py` (coverage, explain, bounds, scope, threshold, ...) | Statistics engines: Wilson intervals, where misses concentrate, scope check | Done |
| `packages/assay/` | Harbor bridge: runs any model × harness in containers, reads results, classifies outcomes (ok / agent_fail / infra_error) and causes | Done |
| `packages/assay-store-postgres/` | Postgres store, same calls as the DuckDB ledger, one chain per tenant, append-only by triggers | Done |
| `packages/assay-sign/` | Ed25519 signed checkpoints; fail-closed key registry; write-once S3 publisher | Done |
| `packages/assay-grid/` | Grid studies (table below) | Snapshot loop done |
| `examples/battery/` | Battery test bench | Frozen |
| `docs/merge-plan.md` | How the gb-power-data code was merged | Reference |

`packages/assay-grid/src/assay_grid/`:

| Module | What it does | Step |
|---|---|---|
| `study.py` | `study.toml`: case, study type, change (new load MW at a bus), rules (overload limit, "worse by" rule, balance), tolerances (missed, extra, loading pp, contested) | 12a, 12b-2, 12b-6 |
| `answer.py` | Answer model: lines by physical identity `BranchKey(bus a, bus b, circuit, phases)`, outages, constraints, unsolved outages | 12a, 12b-1 |
| `loaders.py` | Read answers: PowSyBl results JSON, CSV/Excel with a column map; write CSV | 12a, 12b-5 |
| `study_types.py`, `capabilities.py` | Study types are plugins; each reference tool declares what it can do and its £ and seconds per run | 12b-1 |
| `matpower.py` | Read MATPOWER `.m` (PGLib) into pypowsybl; case hash ignores line endings | 12b-2 |
| `reference_common.py` | Rules shared by every reference: attribution, dispatch (balance rules written out), conversion check | 12b-6 |
| `ref_pypowsybl.py` | Reference 1: pypowsybl DC N-1. Loading computed from flows; slack bus pinned | 12b-2, 12b-6 |
| `ref_pandapower.py` | Reference 2: PYPOWER (MATPOWER's DC model, inside pandapower), LODF outages, grid splits found by graph | 12b-6 |
| `check.py` | Compare answer vs reference: missed, extra, loading error, borderline; tool agreement (contested constraints, excused outages); five verdicts | 12b-3, 12b-6 |
| `seal.py` | Check → trial with hashes (study, data, answer, reference, second reference, check); same check sealed twice = one trial | 12b-4, 12b-5 |
| `cli.py` | `assay-grid reference` and `assay-grid check`; exit codes 0 pass, 1 fail, 2 no verdict, 3 bad input | 12b-5, 12b-6 |

The core (`src/assay_core`) has exactly four dependencies: duckdb, numpy, pandas, pydantic.
Tests enforce this. Anything heavier goes in a package under `packages/`.

## 2. How to run things

```bash
uv sync
uv run ruff check . && uv run ruff format --check .
uv run pytest -q          # ~636 passed, 17 skipped without Postgres; CI runs all (~653)
```

Postgres tests need a database:

```bash
docker run -d --name assay-pg -e POSTGRES_USER=assay -e POSTGRES_PASSWORD=assay \
  -e POSTGRES_DB=assay_test -p 5432:5432 postgres:16
export ASSAY_PG_DSN="host=localhost user=assay password=assay dbname=assay_test"
uv run pytest -q packages/assay-store-postgres
docker rm -f assay-pg
```

### 2.1 The demo (IEEE 118, +200 MW at bus 59)

Files are written to /tmp so they never enter the repo.

```bash
S=$PWD/packages/assay-grid/examples/pglib118/study.toml
cd /tmp
uv run --project ~/assay-core assay-grid reference $S --out reference.csv
awk -F, 'NR == 1 || $8 < 120' reference.csv > sloppy.csv     # drop the severe overloads
uv run --project ~/assay-core assay-grid check $S --answer reference.csv --ledger checks.duckdb
uv run --project ~/assay-core assay-grid check $S --answer sloppy.csv --ledger checks.duckdb --second-tool pypower
```

Expected [C, our runs]: PASS, then FAIL with 5 missed overloads (up to 158.3%), "tool
agreement: 0 constraints contested and 9 outages solved by one tool only", sealed, verify True.

## 3. Working rules

- One branch per step, one pull request per step, merge when CI is green. Start each step
  from an up-to-date main; check `git branch --show-current` before every commit.
- Add files by name. Never `git add .`.
- Never commit: notebooks, `connectors/`, `keys/`, any API key. Keys only in the shell.
- Ask André before any paid model run.
- Pillswood data is private: a test fails if the name appears in the battery package.
- Test-first: write the test that defines "done", then the code.
- **Pilots are demonstrations; Assay serves any user's input.** Guardrails:
  1. Pilot details (`ACTIVSg2000`, `6255`, `Texas2k`, `pglib`) only under `examples/` and
     `tests/data/`. Add a test that fails if they appear in package code.
  2. Every feature is tested on at least two different inputs.
  3. A "new user" test: a case and study the code has never seen, through `study.toml` only,
     run end to end with no code change.
- **Pin every setting that changes an answer.** Tools have hidden defaults (decision 18).

## 4. Harbor: what we learned on real runs

- Install: `uv tool install harbor` (we used 0.27.0). Docker Desktop must be running.
- Run: `harbor run -p <task> -a <agent> -m <model> -k <attempts> -n <parallel> -o <jobs_dir> --job-name <name>`.
- New `--job-name` every run (a reused name fails on `lock.json`); `--force-build` after changing a task.
- Windows: `echo 'export PYTHONUTF8=1' >> ~/.bashrc`, or Harbor's logging fails on cp1252.
- Results: `<job>/<task>__<id>/result.json` (rewards, `exception_info`, tokens and cost) and `trial.log`.
- Harness A (terminus-2 defaults) looped until `max_tokens` and timed out after ~10 min.
  Harness B fixed it: `--ak 'llm_call_kwargs={"max_tokens": 4000}' --ak max_turns=80 --agent-timeout-multiplier 2`.
- Sonnet 5.5 + harness B on the battery task: reward 1, 91% of perfect-foresight revenue,
  about $0.09 and 6 minutes per trial [C, our run]. Harbor's cost may undercount [H].
- Sanity checks for any task: oracle agent = 1, nop agent = 0.

## 5. Decisions already taken

| # | Decision | Why |
|---|---|---|
| 1 | Core stays domain-free with 4 dependencies | Installs anywhere, including customer networks |
| 2 | Postgres store keeps the DuckDB ledger's calls; contract tests run on both | Stores are interchangeable |
| 3 | Same record twice: no-op in Postgres, refused in DuckDB | Safe retries in production; strict locally |
| 4 | Key id inside the signed checkpoint; never sign a record that fails `verify()` | Key cannot be swapped |
| 5 | References: pypowsybl first, PYPOWER second (tool agreement), OpenDSS for distribution later | Independent tools; open source |
| 6 | Answers read through adapters: PowSyBl JSON, CSV/Excel with column map; CGMES later | Users send what they already have |
| 7 | Lines matched by physical identity, order-free; phases part of the key | Tool IDs differ; distribution needs phases |
| 8 | Missed and extra reported separately | Missed = safety error; extra = money error |
| 9 | Optimisation answers: exact solver (HiGHS) gives a proven floor; neutral trial fields | Bounded over-sizing in MW and £ |
| 10 | Assay verifies results; it never delivers study answers | Builders stay customers |
| 11 | An unsolved outage is unknown, never "no overloads"; an answer that leaves outages unsolved fails | Unknown read as clean is a false pass |
| 12 | DC loading = abs(P) / MVA rating × 100, computed by us from flows | pypowsybl's own DC limit check ignored MVA ratings [C, our test] |
| 13 | Grids: PGLib IEEE 118 for development and CI; Texas cases for pilots (section 7) | Public, rated |
| 14 | Study types and checks are plugins; references declare capabilities | New study types without a rewrite |
| 15 | Constraints within 1 pp of the limit are "borderline": reported, not counted | Two correct tools differ there |
| 16 | Every trial stores SHA-256 of study, data, answer, reference(s) and check; volatile fields (run time) left out of the hash | A verdict can be reproduced and audited; no double counting |
| 17 | Tool agreement per constraint: disputed constraints "contested", outages one tool cannot solve "excused"; both left out of the verdict; whole case `tool_mismatch` only above `max_contested` | One disputed line must not hide real AI errors |
| 18 | Balance rules written out in `reference_common.py`; pypowsybl's slack bus named explicitly (`read_slack_bus=False`) | pypowsybl otherwise reads an importer mark or picks the "most meshed" bus [C, our test] |
| 19 | Conversion check: each tool's network must match the file's branch count and MW of load, or "reference failed" | Data lost in conversion must never pass silently |
| 20 | Only pandapower's PYPOWER functions are used | Newer pandapower needs numpy < 2.5; the core needs numpy ≥ 2.5.4 |

Measured on IEEE 118 [C, our runs]: the two references agree to 0.0 pp on every constraint
both can solve (14 of 14 at +200 MW with generators sharing; 1,057 of 1,057 with the
reference bus taking all). All differences sit under the 9 outages that split the grid.

## 6. Next: Result 0 (AI agents on a snapshot study)

Specified in "Assay — Problem, Evidence and Pilots (Results 0 and 3)", sections 9 and 11.

1. **Grid task for Harbor (0.3).** A container with the case, a `study.toml`, pypowsybl and a
   short instruction; the agent writes the answer CSV (layout of `assay-grid reference --out`);
   the verifier runs `assay-grid check` and turns the verdict into the reward. Sanity: the
   oracle agent (copies the reference) scores 1, the nop agent 0.
2. **Question set (0.4).** About 10 questions, each with a detail where real studies go
   wrong. Two need small code extensions first:
   - rating choice in `study.toml` (rating A or B). Today the reference uses rating A only;
   - several changes in one study (a list of loads/generators). Today: one new load.
   Seal questions, tolerances and reference answers in the ledger before any agent runs.
3. **Runs.** 2–3 models × 2 harnesses × 10 questions × 5 runs = 300 runs, about $27–$150
   [D]. About 30 hours one at a time; use Harbor's `-n` to run in parallel. Approval first.
4. **Report (0.5).** Pass rate per pair with 95% intervals (`coverage.wilson_interval`),
   missed vs extra, repeat flip rate, £ per verified answer, where each pair breaks.

Then, in order, the general features Result 3 needs (each tested on two inputs):
verdict table (case, criterion) → verdict + margin, shared by snapshot and dynamic studies;
PSS/E `.raw` + `.dyr` importer; pre-registration record in the ledger; ANDES dynamic
reference as a separate process; criterion plugins (loss of synchronism, ride-through);
model variants (load model first). Result 3 is then a `study.toml` in `examples/`.

## 7. Open issues and known risks

- **ANDES default load model** [C, our check of ANDES 2.0.0]: time-domain runs convert all
  loads to constant impedance (`p2z = 1`, `q2z = 1`). The Texas paper used ANDES 2.0.0, so
  its 44 verdicts may already be under Z, not P: read the paper's settings before Result 3.
  ANDES converts loads at the start of the run, so P and Z start from the same power flow [D].
  ANDES 2.0 has no dynamic tap-changer model as far as we know [H].
- **ANDES is GPL-3.0-or-later** [C]: run it as a separate process, never imported into Assay.
- Result 3 grid: ACTIVSg2000 (the paper's case). Series25 was the earlier snapshot plan;
  its licence is not confirmed [H]. Texas A&M's site is blocked from some cloud sandboxes.
- Reproducing the paper's 44 cases needs its dispatch patterns, contingencies and project
  model: check they are published before building Result 3.
- PYPOWER's LODF cannot solve outages that split the grid: they are excused (decision 17).
- pandapower is effectively held at 3.1.x by the numpy pin; its `from_ppc` converter breaks
  with pandas 3, which is why it is not used.
- Not built: skipping the second tool when hashes match a previous agreement (saves £ at volume).
- Battery task: `task.json` in the container holds future prices. Fix before publishing.
- AC studies can fail to converge after some outages: that is "reference failed".
- Harbor does not resume an agent mid-trajectory as far as we know [H]: replay needs our harness.
- Utilities: Assay must run inside their network (CEII data); decide the install model.

## 8. Licences of dependencies (for the lawyer)

| Package | Licence | Note |
|---|---|---|
| pypowsybl | MPL-2.0 | File-level copyleft; changes to its files must be shared |
| pandapower | BSD-3-Clause | Permissive |
| scipy | BSD-3-Clause | Permissive |
| psycopg | LGPL-3.0 | Library use is fine; check before shipping modified copies |
| ANDES (planned) | GPL-3.0-or-later | Separate process only [H: confirm with a lawyer] |
| PGLib-OPF cases | CC BY 4.0 | Credit in `packages/assay-grid/tests/data/README.md` |

## 9. Where things are

- "Assay — Technical Handover v2": product, architecture, decisions, roles.
- "Assay — Problem, Evidence and Pilots (Results 0 and 3)": the problem, evidence, Result 0 and Result 3.
- `docs/merge-plan.md`: how the gb-power-data code was merged.
- Questions on product, customers or priorities: André. Technical choices: the CTO.
