# SPE1 example scripts

Quick reference, mirroring `examples/optimization/spe10/README.md`. All
commands assume the repo root as your working directory and the venv
activated (`source .venv/bin/activate`), or prefix `petlab` with
`.venv/bin/`.

## 1. The config files

`data/SPE1_Ensemble/SPE1_CLRM_Prior.json` (12-member ensemble),
`SPE1_CLRM_Truth.json` (held-out truth, case 100), `SPE1_CLRM.json` (ties
them together with the 3-stage schedule). Single producer (`PROD`) / single
injector (`INJ`), rate-controlled (`$PRODRATE{stage}`/`$INJRATE{stage}`),
FIELD units. Uncertain parameters are 4 scalars: `$POROSITY`, `$PERMX1`,
`$PERMX2`, `$PERMX3`.

## 2. Standalone history matching / 3. Standalone optimization / 4. CLRM

```bash
bash examples/optimization/spe1/test_script_historymatch.sh
bash examples/optimization/spe1/test_script_optimization.sh
bash examples/optimization/spe1/test_script_clrm.sh
# equivalently: petlab clrm /usr/bin/flow data/SPE1_Ensemble/SPE1_CLRM.json
```

Results land in `simulations/clrm/spe1_demo/clrm_result.json`. This case
is cheap (~12 realizations x a few seconds each), so re-running CLRM after
a config change is fine.

## 5. Plotting

Unlike SPE10's script, this one never runs CLRM itself -- it only reads
back an already-completed `clrm_result.json` and the saved per-stage
simulation output.

```bash
python3 examples/optimization/spe1/run_and_plot.py /usr/bin/flow
```

`flow` is only used to simulate the "Prior" baseline column of the
production fan chart (original ensemble at default controls) -- not part
of CLRM's own saved output.

Generates, under `figs/`: `control_schedule.png`, `property_bar_chart.png`
(the 4 scalar parameters, ensemble mean +/- std per stage vs. truth),
`production_fan_charts_per_well.png` (WOPR:PROD, WBHP:INJ),
`npv_trajectory.png`, and `objective_vs_iteration.png`/
`constraint_vs_iteration.png` (need `StageDiagnostics.optimizer_history` --
show "no data" for a `clrm_result.json` from before that field existed;
"constraint" is DFTR's aggregate feasibility measure (vartheta), not a
per-constraint value, since this config has no equality/inequality
constraints).
