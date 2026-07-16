# SPE10-style 5-spot CLRM demo

A 60x60x1 five-spot pattern (1 central water injector, 4 corner producers,
BHP-controlled) with three uncertain full-field parameters: PERMX, PERMY,
and PERMZ, each an independent 3600-cell log-normal-ish random field. This
is a heavier CLRM case than SPE1 (real spatial fields, not scalars) but
much cheaper than Egg (3600 active cells vs. Egg's ~18.5k, and a single
layer instead of 7), useful for exercising the full-field ES-MDA path
without committing to an Egg-scale run.

## Provenance

The deck (`SPE10_CLRM.DATA`) and its fixed PROPS includes
(`ECL_5SPOT_PROPS_MRST.INC`, `ECL_5SPOT_PROPS_PVDO_MULT_MRST.INC`) are a
CLRM-restaged copy of `tests/test_run_folder/ECL_5SPOT_TEST.DATA` (itself an
SPE10-layer-21-style synthetic case, unrelated to the since-removed
`data/SPE10` -- see `docs/CLRM.md`'s "Why PERMX" section for why the SPE10
layer-21 ensemble was dropped as *the* CLRM demo in favor of Egg's full
permeability-field uncertainty). `realizations/PERMX_100.INC` /
`PERMY_100.INC` / `PERMZ_100.INC` are the original deck's true PERMX/PERMY/
PERMZ fields, used directly as this demo's held-out "truth" (case number
100, matching the Egg/SPE1 convention).

## What's in this folder

- `SPE10_CLRM.DATA` -- the restaged deck: `PERMX`/`PERMY`/`PERMZ` are inline
  `$PERMXARR`/`$PERMYARR`/`$PERMZARR` placeholders (substituted by
  `petlab.deck`, either a `RandomField` sample for the prior or an ES-MDA
  posterior for later CLRM generations); `PORO` is inlined as a fixed,
  known array (not part of this demo's uncertainty); the fixed PROPS
  includes are referenced with a `../../../../../../data/SPE10_CLRM/...`
  relative path, matching the actual on-disk depth of a realization's
  deck once `petlab.clrm` writes it under
  `simulations/clrm/<name>/stage_<n>/ensemble/<realization>/` (6 levels
  below the repo root) -- **not** 4 levels, unlike what the Egg deck's
  equivalent include used to say before this was caught and fixed here
  (see `docs/CLRM.md`'s change history / the CLRM.py docstring).
- `SPE10_CLRM_Prior.json` -- a 16-member ensemble, `$PERMXARR`/`$PERMYARR`
  sampled from the same `Normal(mean=247.7, std=323.22, min=1, max=1000)`
  truncated-Gaussian random field (matching the truth's own PERMX/PERMY
  statistics -- in reality you wouldn't know these, but this demo assumes
  you do, same simplification as Egg/SPE1's synthetic-truth setup) and
  `$PERMZARR` from `Normal(mean=87.48, std=195.96, min=1, max=1000)`
  (PERMZ's own statistics). `historymatching.ncomponent=6` and
  `inflation=3.0` are tuned, not defaults -- see "On ensemble collapse"
  below.
- `SPE10_CLRM_Truth.json` -- a single realization (case 100) using the
  real PERMX/PERMY/PERMZ fields from `realizations/`, `IncrementalArray`
  type (same mechanism as Egg's held-out realization).
- `SPE10_CLRM.json` -- the top-level `petlab.clrm` config: 5 stages of
  ~1.6 years each (the deck's existing 5x8x73-day `TSTEP` schedule,
  unchanged), `updated_parameters: ["$PERMXARR", "$PERMYARR", "$PERMZARR"]`.

## On ensemble collapse (why `ncomponent`/`inflation` are tuned, not default)

Building this demo surfaced two real problems in `petlab.historymatch.esmda`,
found by actually running the loop against real simulator output (not just
unit tests) -- both now fixed, and worth understanding if you adapt this to
a new full-field case:

1. **Single-step ES-MDA collapses the ensemble.** A full-strength
   (`alpha=1.0`) single ES-MDA-in-PLSR-space step is prone to collapsing
   the ensemble's spread to (near-)zero when `Ne` is small relative to
   `ncomponent` -- confirmed directly: Ne=16 against this 3-field/3600-cell
   case collapsed ~two-thirds of the field to *exactly* zero spread in one
   step with the naive default settings. Fixed by
   `historymatch.esmda.update_plsr_schedule`, which spreads the correction
   over the configured `alphas` schedule plus covariance inflation between
   steps, instead of one full-strength shot -- `petlab.clrm` uses this by
   default now (`update_plsr` still exists, single-step, for the standalone
   `historymatch` CLI command, matching the old `hm_ensemble.py` behavior).
2. **Near-constant response columns blow up the PLSR fit.** Early in the
   horizon, most producers haven't broken through yet, so most simulated
   summary-vector columns are at (near-)zero variance across the ensemble
   for that truncated window -- not real signal, just floating-point noise
   on an otherwise-constant zero. Fitting PLSR against those columns lets
   the truth's corresponding value blow up to ~1e12-1e14 when projected
   into PLSR score space (against an ensemble score range of roughly
   [-90, 90]), so every posterior converges to that same numerically
   *wrong* target -- collapse that looks identical to problem (1) but has
   a completely different cause, and inflation alone can't fix it (there's
   no diversity left in the *first* step to re-inflate). Fixed by
   `historymatch.esmda._drop_degenerate_response_columns`, which filters
   the raw response by a relative-variance threshold before fitting PLSR,
   not after.

With both fixes, `ncomponent=6, inflation=3.0` gives 0% collapsed cells and
a genuine improvement in both the (unobservable, in reality) PERMX/Y/Z match
*and* the (actually observable) production match -- verified directly:
log-space parameter RMSE 2.67 -> 2.47, and ensemble-mean production RMSE
against the truth's own history 112,332 -> 71,057 over the first stage's
observation window, re-simulating the ES-MDA-updated ensemble with the same
controls as the prior to isolate the parameter update's effect from any
change in controls.

## Running the demo

```bash
petlab clrm /usr/bin/flow data/SPE10_CLRM/SPE10_CLRM.json
```

See `examples/optimization/spe10/`:
- `test_script_optimization.sh` / `test_script_historymatch.sh` /
  `test_script_clrm.sh` -- the three standalone `petlab` CLI features
  (single-shot optimize, standalone history-match against the held-out
  truth's production, and the full closed loop), matching the same three
  scripts under `examples/optimization/egg/` and `examples/optimization/spe1/`.
- `run_and_plot.py` -- runs the CLRM loop via the Python API and saves two
  diagnostic figures under `figs/`: ensemble-mean PERMX vs. truth across
  stages, and production fan charts (ensemble spread vs. truth) across
  stages. `plotting.py`'s two functions are dataset-agnostic (plain numpy
  arrays in, PNG out) -- only the data-loading half of `run_and_plot.py`
  (grid shape, deck parsing, key names) is SPE10-specific.
