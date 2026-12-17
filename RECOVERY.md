# Recovery: getting this study working on a new machine

Written for whoever picks this up on a fresh machine — most likely future
you. Follow the stages in order; each one ends in a state where something
useful works, so you can stop at the stage that covers what you need.

| you want to... | stop after |
|---|---|
| read the findings, quote numbers | Stage 1 |
| re-run the toy model and its figures | Stage 2 |
| redraw the SPE10 figures | Stage 3 |
| run a *new* SPE10 CLRM case | Stage 4 |

Background on what is input vs output is in [ARCHIVE.md](ARCHIVE.md).

---

## Stage 0 — before you leave the old machine

Two things must come off it by hand; everything else is on GitHub.

```bash
# Two files, 436 MB + 648 MB. Everything the analysis/plot scripts read.
scp <olduser>@<oldhost>:/home/muhammih/journal/petlab_backup/clrm_simulation_distillate.tar.gz .
scp <olduser>@<oldhost>:/home/muhammih/journal/petlab_backup/clrm_simulation_supplement.tar.gz .

# verify they arrived intact
sha256sum -c - <<'EOF'
202a542fe6ef4df56b0115922ba8c51a9bfb72309225cf9ca591ae5470762612  clrm_simulation_distillate.tar.gz
113fd75c8339b600282e9c927c930c8f795673cc84eef565b802344d808fc698  clrm_simulation_supplement.tar.gz
EOF
```

Full manifest in [archive/DISTILLATE.md](archive/DISTILLATE.md). Keep it
somewhere you back up. If you also want the untouched raw output (~350 GB of
decks and restart files), copy `petlab/simulations/` too — but nothing
downstream reads it, so that is archival only.

---

## Stage 1 — the findings and the numbers (no simulator, no data)

```bash
git clone https://github.com/iffanh/petlab.git
cd petlab
```

That alone gives you:

- `docs/CLRM_STUDY.md` — the SPE10 study. **Read the callout at the top
  first**: it says which sections are superseded. §19 is the current state.
- `docs/CLRM_STUDY_TOY.md` — the toy study. §7-9 were rewritten 2026-09-03;
  §9.3 is flagged stale on purpose.
- `archive/results/*.json` — the 29 runs' final NPVs and per-stage
  diagnostics. Every headline number traces here.
- `docs/figures/`, `examples/voi_toy/results/` — every figure already rendered.

Pull a number straight out without any environment at all:

```bash
python3 -c "import json;print(json.load(open('archive/results/closed_v3f_s1.json'))['final_truth_objective'])"
# 853013862.4355257
```

---

## Stage 2 — Python environment and the toy model

The toy model is pure NumPy: **no simulator, no study data, runs anywhere
in minutes.** It is the fastest way to confirm the environment is sane.

```bash
python3 -m venv .venv          # developed on Python 3.12.3
.venv/bin/pip install -e .
```

```bash
# the four-scenario study: 100 truths x 3 modes x 4 scenarios
.venv/bin/python examples/voi_toy/run_clrm_study.py --truths 100 --workers <ncores>

# every toy figure, from the result JSONs
.venv/bin/python examples/voi_toy/plot_clrm_study.py

# the model-explainer figures
.venv/bin/python examples/voi_toy/plot_decline_model.py
.venv/bin/python examples/plot_mpc_illustration.py     # conceptual, no data at all
```

Sanity check: `CAP_THRESHOLD` in `examples/voi_toy/clrm_toy.py` must be
**0.9377**, not 0.80. The 0.80 value was a stale regression that silently
broke every capped-scenario breach calculation — see `docs/CLRM_STUDY_TOY.md`
§7.3.

---

## Stage 3 — SPE10 figures and analysis (still no simulator)

Restore the distillate from Stage 0 **at the repo root**; its paths are
relative to it:

```bash
tar -xzf /path/to/clrm_simulation_distillate.tar.gz   # creates simulations/clrm/study/...
tar -xzf /path/to/clrm_simulation_supplement.tar.gz   # decks + sampled_parameters
ls simulations/clrm/study          # expect 29 run directories
```

Restore the generated truth/prior fields — either unpack them:

```bash
tar -xzf archive/bundles/studies_generated_fields.tar.gz
```

or regenerate them deterministically (same bytes, from the repo root):

```bash
python3 data/SPE10_CLRM/generate_study_priors.py
python3 data/SPE10_CLRM/generate_singleperm_prior_t1.py
python3 data/SPE10_CLRM/generate_singleperm_synth_truth_t1.py   # case 201 = the v2/v3 truth
```

Now every SPE10 figure rebuilds:

```bash
.venv/bin/python examples/optimization/spe10/plot_paper_figures.py       # the paper set
.venv/bin/python examples/optimization/spe10/plot_captured_fraction.py   # v2 vs v3 summary
.venv/bin/python examples/optimization/spe10/plot_fopt.py v3             # FOPT across scenarios
.venv/bin/python examples/optimization/spe10/plot_v2_production.py       # production fans
.venv/bin/python examples/optimization/spe10/plot_v2_npv_controls.py     # NPV + controls
.venv/bin/python examples/optimization/spe10/plot_perm_maps.py           # PERMX maps
```

Nothing here touches a simulator — they all read the distillate.

---

## Stage 4 — running a new SPE10 CLRM case

Only needed to produce *new* runs. Expect **~13 GB of disk and several
hours per run**.

1. **Install OPM `flow`** (the simulator the study used; it lived at
   `/usr/bin/flow`). Any Eclipse-compatible binary works — petlab drives it
   non-intrusively through `.DATA` decks and reads results via `resdata`.

2. **Check the config you intend to run.** Configs are in
   `data/SPE10_CLRM/studies/configs/`. Honour the two standing constraints:
   - `updated_parameters: ["$PERMXARR"]` with `tied_parameters` for
     PERMY/PERMZ — the **single-PERM, 3600-unknown** setup. Never the
     3-field 10,800-unknown variant.
   - `truth_case_number: 201`.

3. **Run one case:**

   ```bash
   .venv/bin/petlab clrm /usr/bin/flow data/SPE10_CLRM/studies/configs/closed_v3f_s1.json
   ```

   Or drive the matrix with `./run_study.sh` (completes one truth at a time,
   skips finished runs, resumes failures from `checkpoint.json`, and stops
   if free disk drops below 40 GB). `touch STOP_STUDY` stops it after the
   run in flight.

4. **`perfect_*` runs must be warm-started** from the best control vector any
   case found — not from `openloop`'s. Starting from openloop's basin has
   produced an invalid bound twice (`docs/CLRM_STUDY.md` §6, §8). Use
   `examples/optimization/spe10/seed_perfect.py`.

**A rerun is a new sample, not a replay.** Optimizer paths on this problem
are strongly path-dependent (three warm starts on the same truth landed 23%
apart, §6), so do not expect to reproduce a stored NPV exactly.

---

## Stage 5 — if you need the hand-off packages

`writeup_export/` holds five zips built 2026-09-03. They are **stale**: they
predate the 14 Sep figures (`mpc_illustration.png`, the decline-model pair).
Rebuild from the live tree rather than shipping them as-is.

---

## Things that will bite you

- **`pgrep -f "petlab clrm"` matches its own command line.** Use
  `ps -eo args | grep -E "[p]etlab clrm"`. Kill runs by PID — never
  `pkill -f` on a run name.
- **Figures and `.npy` are gitignored by default.** The backup keeps them
  via explicit `!` exceptions at the bottom of `.gitignore`. If you add new
  figure directories, they will be silently ignored unless you extend that
  list.
- **`parameter_rmse_*` in `clrm_result.json` reports bias only**, not
  per-member error. A rising value does not by itself mean the update hurt
  (`docs/CLRM_STUDY.md` §17.7).
- **`inflation_decay` must be 1.0.** At 1.05 inflation *grows* with stage
  and was the single biggest cause of the damage in the pre-`v2` study (§17.3).
