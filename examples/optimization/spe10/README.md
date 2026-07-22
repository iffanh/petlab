# SPE10 example scripts

Quick reference for the four things you can do with this dataset. All
commands assume the repo root as your working directory and the venv
activated (`source .venv/bin/activate`), or prefix `petlab` with
`.venv/bin/`. See `data/SPE10_CLRM/README.md` for the full write-up (prior
generation, the ES-MDA bugs found building this, etc.) -- this file is just
the commands.

## 1. The config files

Three JSON files under `data/SPE10_CLRM/` define the case:
`SPE10_CLRM_Prior.json` (the 16-member ensemble), `SPE10_CLRM_Truth.json`
(the held-out truth, case 100), and `SPE10_CLRM.json` (ties the two
together with the 5-stage schedule for CLRM specifically -- standalone
optimize/historymatch use `SPE10_CLRM_Prior.json` directly).

To change something, edit the JSON directly -- `parameters` (uncertain
inputs), `controls` (decision variables + bounds), `vectors.summary`
(which simulator output to extract), `historymatching`/`optimization`
(method + settings). If you change `parameters`/`controls`, keep
`SPE10_CLRM.json`'s embedded copies in sync (it duplicates `prior`/`truth`
rather than referencing the other files). PERMX/Y/Z realizations
themselves come from `python3 data/SPE10_CLRM/generate_prior_realizations.py`,
not from the JSON.

## 2. Standalone history matching

Matches the prior ensemble's per-well WOPR/WWCT (producers) and WWIR
(injector) against the held-out truth's own production.

```bash
bash examples/optimization/spe10/test_script_historymatch.sh
```

Posterior saved under `simulations/historymatch/spe10_demo/posterior/`.

## 3. Standalone optimization

Single-shot control optimization (DFTR) over the prior ensemble, no
history matching.

```bash
bash examples/optimization/spe10/test_script_optimization.sh
```

## 4. The closed loop (CLRM)

The actual receding-horizon loop: optimize -> apply to truth ->
history-match -> repeat, across 5 stages.

```bash
bash examples/optimization/spe10/test_script_clrm.sh
# equivalently: petlab clrm /usr/bin/flow data/SPE10_CLRM/SPE10_CLRM.json
```

Takes a while (DFTR's real evaluation count runs well past the configured
budget for this 25-control problem). Results land in
`simulations/clrm/spe10_demo/clrm_result.json`.

## 5. Plotting

Once a CLRM run has completed (step 4), generate the seven diagnostic
figures under `figs/`: PERMX-vs-truth progress, field-level and per-well
production fan charts, the well control schedule, the NPV trajectory fan
chart, and objective/constraint vs. evaluation number.

```bash
# if you haven't run CLRM in this session yet, this runs it first:
python3 examples/optimization/spe10/run_and_plot.py /usr/bin/flow

# if CLRM already finished (e.g. run separately, another terminal):
python3 examples/optimization/spe10/run_and_plot.py /usr/bin/flow --skip-run
```

`--skip-run` skips re-running CLRM, but `flow` is still required: the fan
charts' "Prior" column simulates the original ensemble at default controls
(a quick, separate ~16-realization run), which isn't part of CLRM's own
saved output.

`objective_vs_iteration.png`/`constraint_vs_iteration.png` need
`StageDiagnostics.optimizer_history`, only saved by CLRM runs from after
that field was added -- a `clrm_result.json` from an older run shows "no
data" for those two figures until CLRM is re-run. Also note the shipped
config has no equality/inequality constraints, so "constraint" is DFTR's
aggregate feasibility measure (vartheta), not a per-constraint value.
