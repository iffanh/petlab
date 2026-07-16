# Closed-Loop Reservoir Management (CLRM)

`petlab clrm` runs the receding-horizon loop described in the thesis (Ch. 7):
at each of a handful of checkpoints, re-optimize the remaining controls
against the current ensemble, apply the decided control to a held-out
"truth" model, history-match the ensemble against the truth's production
data so far, and repeat with the updated ensemble.

```
for each stage p:
    1. optimize  : DFTR over the current ensemble -> best control for the
                   remaining horizon; freeze this stage's slice of it
    2. apply     : run the (frozen-so-far + best-guessed-future) control on
                   the truth model
    3. history-match : truncate the truth's production data to this
                   checkpoint, ES-MDA (PLSR-reduced) the ensemble's log-PERMX
                   field against it
    4. regenerate: rebuild the ensemble's decks with the posterior PERMX
                   field, becoming the "current ensemble" for stage p+1
```

## Why re-simulate from t=0 every stage

Rather than an Eclipse `RESTART`-based warm start, every stage reruns every
realization (ensemble and truth) from the beginning with the full control
history applied so far. This is simpler and more robust -- no schedule/deck
surgery needed at runtime, no restart-file bookkeeping -- at the cost of
some redundant simulation. A future version of the loop could warm-start
from a `RESTART` file instead, if that redundancy becomes a problem.

## Why PERMX, not a discrete relperm-curve pick

An early version of this plan used an ensemble whose uncertain parameter was
*which* of several pre-baked relative-permeability curves each realization
uses -- a discrete pick, not a continuous field ES-MDA can update. The Egg
model's uncertainty is the full permeability field itself (100 open-source
realizations), which is exactly what ES-MDA is meant for, and matches the
thesis's own real (non-toy) CLRM experiment. See `data/Egg/README.md` for
how the deck/data were adapted for this.

## Running the demo

You need an Eclipse-compatible simulator on your machine (OPM `flow` or
`eclrun`) -- there is no way around actually running the reservoir
simulations. From the repo root, with `petlab` installed
(`pip install -e .`, or just `pip install -r requirements.txt` and run the
`src/*.py` scripts / `python -m petlab.cli` directly):

### Quick test: SPE1 (seconds per simulation)

`data/SPE1_Ensemble/SPE1_CLRM.json` runs the exact same loop on the classic
SPE1 benchmark (10x10x3, one producer, one injector) instead of Egg --
useful for exercising the whole pipeline (including a real simulator) in
a couple of minutes rather than committing to an hours-long Egg run.

```bash
petlab clrm /usr/bin/flow data/SPE1_Ensemble/SPE1_CLRM.json
```

The uncertain parameters here are 4 scalars ($POROSITY, $PERMX1/2/3 -- one
per layer), sampled around the textbook Odeh et al. values, with the
*truth* realization fixed at those exact textbook values (porosity 0.3,
layer permeabilities 500/50/200 mD) -- so "history matching" here means
recovering the known-textbook-case parameters from a biased prior, a small
and easy-to-reason-about sanity check of the whole loop. Results land in
`simulations/clrm/spe1_demo/clrm_result.json`.

### A heavier full-field test: SPE10-style 5-spot (minutes per run)

`data/SPE10_CLRM/SPE10_CLRM.json` runs the same loop on a 60x60x1 five-spot
pattern with three full-field uncertain parameters (PERMX, PERMY, PERMZ --
3600 cells each, 10800 total), instead of Egg's single PERMX field or SPE1's
four scalars. Cheaper than Egg (single layer, ~5x fewer cells) but a real
multi-field-ES-MDA case, unlike SPE1.

```bash
petlab clrm /usr/bin/flow data/SPE10_CLRM/SPE10_CLRM.json
```

Building this demo surfaced two real ES-MDA bugs by running against actual
simulator output (not just unit tests) -- both now fixed in
`petlab.historymatch.esmda` and used by `petlab.clrm` by default (a
multi-step `alphas` schedule + covariance inflation instead of one
full-strength step, and filtering near-constant response columns before
fitting PLSR). See `data/SPE10_CLRM/README.md`'s "On ensemble collapse"
section for what went wrong and how it was diagnosed -- worth reading
before adapting this to a new full-field case, since neither failure mode
is SPE10-specific.

### The real thing: Egg (hours per run)

```bash
petlab clrm /usr/bin/flow data/Egg/Egg_CLRM.json
```

This creates the 16-member prior ensemble and the single held-out truth
realization (Egg permeability realization #100), then runs the 3-stage loop
described above. Expect this to take a while on a real machine -- it's
16 (ensemble) x DFTR's internal iterations x 3 stages, plus 1 truth run per
stage, all real Eclipse-format simulations of a 60x60x7 model. Results
(per-stage diagnostics: predicted vs. truth objective, parameter RMSE
before/after each update, the fully-applied control sequence) are written to
`simulations/clrm/egg_demo/clrm_result.json`.

To inspect one stage's intermediate state directly, look under
`simulations/clrm/<name>/stage_{n}/`: `ensemble/`/`truth/` hold the
simulated decks, `posterior/` holds that stage's ES-MDA posterior parameter
values (`.npy`, one per realization per updated parameter), and
`stage_{n+1}/` (built from the `stage_n` posterior) holds the next
generation's decks.

## What's verified, and how

`tests/unit/` (no simulator needed) covers the ES-MDA (+ PLSR reduction)
math on a small synthetic problem, deck templating (including the
`$PERMFILE`/`$PRODnBHPk`-style substitutions both decks need), the
objective/constraint evaluator against fabricated `.npy` fixtures, and the
full stage-loop control flow (optimize -> apply -> truncate -> history-match
-> regenerate) against a stub simulator that mimics a reservoir's production
response with a simple analytic formula -- a test double, not a real
reservoir model, used only to prove the wiring is correct.

The SPE1 and SPE10 demos above have also been run end-to-end against a real
OPM `flow` install (each SPE1 simulation takes ~2 seconds and each SPE10
one a few seconds, so the full closed loop is practical to verify directly)
-- that's the one part of the pipeline no amount of unit testing can stand
in for, and it's how the two ES-MDA bugs described in `data/SPE10_CLRM/
README.md` were actually found. The Egg demo has not been run end-to-end,
since it takes hours; only its deck generation and control substitution
(not the actual multi-hour simulation) have been checked directly against
the real data.

Each of `examples/optimization/{egg,spe1,spe10}/` also has three standalone
scripts exercising the *non*-CLRM features on the same data:
`test_script_optimization.sh` (single-shot `create-ensemble`/`run`/
`extract`/`optimize`), `test_script_historymatch.sh` (the standalone
`petlab historymatch` command, matching the held-out truth realization's
own production instead of CLRM's built-in truth-vs-ensemble mechanism), and
`test_script_clrm.sh` (the one-line closed loop). `spe10/run_and_plot.py`
additionally produces two diagnostic figures (PERMX-vs-truth progress,
production fan charts) from a CLRM run -- see its module docstring;
`spe10/plotting.py`'s two plotting functions are dataset-agnostic, only
the data-loading half is SPE10-specific.

## Adapting this to a different model

A CLRM config (see `data/Egg/Egg_CLRM.json`, `data/SPE1_Ensemble/
SPE1_CLRM.json`, or `data/SPE10_CLRM/SPE10_CLRM.json`) needs:

- `prior` / `truth`: two `EnsembleConfig` blocks (same shape as any other
  ensemble config in `data/`) sharing one deck, differing only in which
  realizations they cover and how many members they have.
- `truth_case_number`: which realization index is "truth" (held out from
  the prior). For a fixed/textbook truth (no held-out realization to pick),
  as in the SPE1 demo, this can be any number not used by the prior --
  `SingleValue`/`Constant` parameters ignore it.
- `stages`: a list of `{"checkpoint_years": ..., "control_indices": [...]}`
  -- `control_indices` are positions into the shared `controls` list that
  get frozen once that stage's optimization finishes.
- `updated_parameters`: the names of one or more `ParameterSpec`s ES-MDA
  updates each stage. Each can be a full field (Egg's `$PERMFILE`, using
  `IncrementalArray` for the first generation) or a scalar (SPE1's
  `$POROSITY`/`$PERMX1-3`, using `SingleValue`); either way it's switched to
  `IncrementalValue` automatically from the second generation on, reading
  back the ES-MDA posterior this loop writes out. Anything with "PERM" in
  its name is updated in log space and exponentiated back, matching the
  convention used elsewhere in this repo (`hm_ensemble.get_static3d`).

The deck itself needs: (1) each updated parameter's placeholder positioned
so its substituted value is a plain inline value/array (e.g.
`PERMX\n$PERMFILE\n/` or `300*$POROSITY /`, *not* inside an `INCLUDE`, since
later generations substitute raw numbers, not a filename), and (2)
`WCONPROD`/`WCONINJE`-style control blocks with per-stage `$CONTROLNAMEk`
placeholders between `TSTEP` groups, following the same convention already
used by `data/Egg/Egg_Model_Data_Files_v2/Eclipse/EGG_CLRM.DATA`,
`data/SPE1_Ensemble/SPE1_CLRM.DATA`, and `data/SPE10_CLRM/SPE10_CLRM.DATA`.
Any fixed (non-uncertain, non-control) `INCLUDE`d file needs a relative
path matching the actual depth a realization's deck ends up at once
`petlab.clrm` writes it -- `simulations/clrm/<name>/stage_<n>/ensemble/
<realization>/`, 6 levels below the repo root -- not however many levels
an `INCLUDE` elsewhere in the codebase happens to use, since that depends
on `output_dir`'s own path depth too (see `data/SPE10_CLRM/README.md` for
a concrete case where this was gotten wrong by mistake and only caught by
actually running the simulator, since a syntax-valid but wrong relative
path just fails at simulate time, not at deck-templating time).
