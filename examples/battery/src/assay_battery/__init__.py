"""Battery test bed for Assay (order-of-work step 5).

Built from Alessio's gb-power-data physics adapter. The adapter checked a whole schedule in
one loop; here one pass of that loop is `step_interval`, so the battery can run step by step
as an environment, and `respond_schedule` rebuilds the adapter's whole-schedule answer from it.

The site is made up (50 MW / 100 MWh). Real site settings stay private, outside the repo.
"""
