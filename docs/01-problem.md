# 01 Problem and users

Status: draft, 2026-11-20

## What we have today
assay-core checks forecasts that were logged in the past.
You give it a table. It gives you a report.
It does not connect to any live system.

The report shows:
- how often each forecast range was right, with a margin of error
- where the misses happen
- how much freedom the evidence supports for the forecaster

What it cannot do yet: see docs/buyer-readiness.md, section 6.

## What is new
We want to test an AI agent before anyone uses it on a real machine.
An AI agent is a language model plus the code around it.

We run the agent many times on a simulated machine.
Each run is one row in a table:
- what the agent decided
- whether it broke a safety limit (yes or no)
- the time

assay-core should then read that table.
Still to check: does assay-core accept a yes/no result?

## Hypothesis
What I am testing:
It will be right if:
It will be wrong if:

## User A: the engineer who builds the agent
## User A: the engineer who builds the agent
I need to know:
- which model, which harness, and which pair works best for the job
- what each pair costs
- where each pair breaks
- how long the testing will take

So that I can choose between options quickly,
using the physical limits of the machine (for example, battery temperature).

I can measure it with:
- hours to reach a decision (h)
- calendar days to reach a decision (days)
- cost of one test campaign (€)
- share of runs that break a limit (%), with a margin of error

## User B: the person who approves it (later)
I need:
So that:
I can measure it with (a number and a unit):

## What would stop the project