# SPE1

SPE1 (Odeh, A. S. (1981). *Comparison of solutions to a three-dimensional
black-oil reservoir simulation problem*. JPT) is the standard "hello world"
black-oil benchmark: a 10x10x3 grid, one producer (oil-rate-controlled), one
injector (gas-rate-controlled). It simulates in about 2 seconds, which makes
it useful for exercising the whole `petlab` pipeline -- including a real
simulator run -- quickly, rather than committing to an Egg-scale run just to
check the plumbing works.

## What's in this folder

- `SPE1.DATA` -- the base ensemble-ready deck (already had `$POROSITY`/
  `$PERMX1`/`$PERMX2`/`$PERMX3` placeholders before this was added), with a
  single fixed well-control period for the whole 10-year run.
- `SPE1_CLRM.DATA` -- the same deck restaged into 3 checkpoints of 40 months
  each (same total 3650-day / 10-year horizon and monthly discretization,
  just with control breakpoints inserted), with `$PRODRATE{stage}` (oil-rate
  target) / `$INJRATE{stage}` (gas-injection rate) placeholders, following
  the same convention as `data/Egg/Egg_Model_Data_Files_v2/Eclipse/EGG_CLRM.DATA`.
- `SPE1_CLRM_Prior.json` / `SPE1_CLRM_Truth.json` -- ensemble configs for a
  12-member prior (POROSITY/PERMX1-3 sampled around the textbook Odeh
  values) and a single truth realization *fixed* at those exact textbook
  values (porosity 0.3, layer permeabilities 500/50/200 mD) -- there's no
  ambiguity about what the "true" reservoir looks like here, unlike Egg's
  held-out realization, which makes this a simple, easy-to-reason-about
  sanity check: does the loop recover known values from a deliberately
  biased prior? `SPE1_CLRM_Prior.json` also doubles as a plain (non-CLRM)
  ensemble config -- see `examples/optimization/spe1/test_script.sh` for a
  single-shot create/run/extract/optimize demo using it.
- `SPE1_CLRM.json` -- the top-level `petlab.clrm` config tying the two
  together with the 3-stage schedule.

## Note on the DRSDT comment

The base deck's header says "This deck is currently not supported by the
OPM simulator flow due to lack of support for DRSDT" -- that comment is from
2015-2016-era OPM `flow`. It runs fine (DRSDT included) against a current
`flow` build (verified directly: `petlab run` completes successfully in
~2 seconds). If you're on a much older `flow` build and hit a DRSDT-related
error, that's the likely cause.
