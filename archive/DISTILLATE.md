# CLRM simulation archives — what the two tarballs are

An identical copy of this file sits next to the tarballs themselves, so it
travels with them. Written for whoever restores this on another machine,
most likely future you. These two tarballs are the **simulation-side half** of the backup of
the SPE10 closed-loop reservoir management (CLRM) study. The other half —
code, docs, study configs, figures, and the headline numbers — is on GitHub
at **github.com/iffanh/petlab**.

Neither half is sufficient alone. The repo gives you every *conclusion*;
these archives give you the *arrays underneath them*, so figures and
analyses can be rebuilt rather than merely re-read.

---

## At a glance

| | part 1 | part 2 |
|---|---|---|
| file | `clrm_simulation_distillate.tar.gz` | `clrm_simulation_supplement.tar.gz` |
| size | 436 MB | 648 MB |
| files | 376,783 | 24,894 |
| sha256 | `202a542fe6ef4df56b0115922ba8c51a9bfb72309225cf9ca591ae5470762612` | `113fd75c8339b600282e9c927c930c8f795673cc84eef565b802344d808fc698` |
| built | 2026-12-17 | 2026-12-17 |

Both unpack **relative to the petlab repo root** into
`simulations/clrm/study/`. Extract them there and every analysis and
plotting script finds its inputs unmodified, because those are the exact
paths the scripts hard-code.

## Why two files, and why not on GitHub

The raw study output is roughly **350 GB** — about 13 GB per run across 29
runs — almost all of it simulator decks, restart files and binary output
that nothing downstream ever reads. That was never a candidate for a git
repository.

So instead of the raw tree, these archives carry the **distillate**: every
file that some script actually opens. Part 1 was built first, from the
obvious set (results and summary arrays). Part 2 was added after auditing
every plotting script line by line, which turned up three paths part 1 had
missed — see "part 2" below. Part 1 was left untouched and part 2 is purely
additive, so the checksums above both remain valid.

---

## The 29 runs

Run directories are named `<mode>_<scenario>[_s<seed>]`.

**Modes** — the four control strategies the study compares:

| mode | stages | assimilates | what it is |
|---|---|---|---|
| `openloop` | 1 | no | optimise once over the whole horizon, commit everything |
| `noassim` | 5 | **no** | re-optimise each stage against the *same, never-updated* prior |
| `closed` | 5 | yes | re-optimise each stage *and* assimilate first — the real closed loop |
| `perfect` | 1 | n/a | optimise directly on the true field: the best-achievable reference |

`noassim` is the control that separates the two effects:
`noassim − openloop` is the value of re-planning structure alone, and
`closed − noassim` is the value of the information.

**Scenarios** — the output constraint applied:

| suffix | constraint |
|---|---|
| `v3` | unconstrained |
| `v3c` | per-well capping, `WWCT:PRODn <= 0.90`, 90% chance constraint |
| `v3d` | demanding, `FOPT >= 2.30e6`, enforced with **VaR** |
| `v3e` | same, with **CVaR** but a miscalibrated margin — **superseded, excluded from all analysis** |
| `v3f` | same, with CVaR and the corrected margin — the final demanding scenario |

`closed` has three seeds (`_s1/_s2/_s3`); seeds differ only in ES-MDA's
observation-perturbation draw. That gives 5 scenarios × (1 + 1 + 3) = 25,
plus `perfect` for four of the five scenarios = **29 runs**.

**`perfect_v3f` does not exist** — it was never run, so the demanding-CVaR
scenario has no perfect-information bound and therefore no captured-fraction
figure. This is a known open item, recorded in [`../ARCHIVE.md`](../ARCHIVE.md).

---

## Part 1 — `clrm_simulation_distillate.tar.gz`

For every one of the 29 runs:

```
simulations/clrm/study/<run>/
├── clrm_result.json          the run's whole story: final NPV on the truth,
│                             per-stage diagnostics, applied controls,
│                             optimizer traces, constraint margins
├── checkpoint.json           resume bookkeeping
├── final/truth/results/summary/<case>/*.npy
│                             what the TRUTH actually produced under the
│                             controls the run ended up applying
└── stage_<N>/
    ├── ensemble/results/summary/<member>/*.npy
    │                         each of the 50 ensemble members' predicted
    │                         production at that stage
    ├── truth/results/summary/<case>/*.npy
    ├── cvar_probe/…          extra ensemble evaluations used to measure the
    ├── e0_ensemble/…         CVaR margin's Lipschitz constant
    └── posterior/*.npy       the ES-MDA posterior parameter fields
```

`stage_<N>` runs 0–5 for `noassim`/`closed`, and is just stage 0 for the
single-stage `openloop`/`perfect`.

**The summary arrays.** Each `<case>` or `<member>` directory holds one
`.npy` per simulator vector, each a 1-D `float64` time series (43 samples
over the 8-year horizon), with `YEARS.npy` as the shared time axis:

- *Field totals*: `FOPR`, `FOPT`, `FWPR`, `FWPT`, `FWCT`, `FWIR`, `FLPR`
- *Per well*, for `INJ1` and `PROD1`–`PROD4`: `WBHP`, `WOPR`, `WWPR`,
  `WWCT`, `WWIR`

These are what every production, ensemble-fan, water-cut and FOPT figure is
drawn from, and what the constraint checks are evaluated against.

**The posterior arrays.** `stage_<N>/posterior/PERMXARR_<i>.npy` — one per
ensemble member, each a `float64` array of **3600 values**, the permeability
field on the 60×60 grid after that stage's assimilation. Note the study uses
the **single-PERM** parameterisation: only `PERMX` is uncertain and updated
(3600 unknowns); `PERMY` is tied to it at 1.0× and `PERMZ` at 0.22×, so the
`PERMYARR`/`PERMZARR` files are derived, not independently estimated.

---

## Part 2 — `clrm_simulation_supplement.tar.gz`

Three path patterns that part 1's selection missed. Per run:

```
simulations/clrm/study/<run>/
├── truth/BASE_SPE10_CLRM_Truth/SPE10_CLRM_201/
│   ├── SPE10_CLRM_201.DATA               the truth deck  (1 file)
│   └── sampled_parameters/*.npy          PERMXARR/PERMYARR/PERMZARR (3 files)
└── stage_<N>/
    ├── BASE_SPE10_CLRM_Prior/SPE10_CLRM_<i>/sampled_parameters/*.npy
    │                                      the PRIOR ensemble's parameter
    │                                      arrays: 50 members × 3 fields ×
    │                                      6 stages = 900 files per run
    └── ensemble/SPE10_CLRM_<i>/SPE10_CLRM_<i>.DATA
                                           the ensemble member decks:
                                           50 members × 5 stages = 250 per run
```

Why each is needed:

- **The truth deck.** `plot_perm_maps.py` reads the truth's permeability by
  parsing it out of the `.DATA` deck, not from an `.INC` file — so without
  this its "truth" panel cannot be drawn.
- **The ensemble member decks.** The same script builds its **prior** panel
  from the decks rather than the posterior arrays, and does so deliberately:
  an earlier version preferred the posterior whenever one existed, which
  made a panel labelled "prior (stage 0)" actually show the stage-0
  *posterior*, and made the constraint scenarios look as though they had
  different priors. They do not — the prior is file-backed and identical.
- **`sampled_parameters/`.** Read by `plot_truth_summary.py` and
  `compare_studies.py` to compute parameter RMSE against the true field.

Note `SPE10_CLRM_201` in those paths: **201 is the truth case number.** The
truth is not the real SPE10 field (case 100) but a held-out draw from the
prior's own generative recipe, so truth and prior come from one family.

---

## Which script reads what

| script | needs |
|---|---|
| `plot_captured_fraction.py` | part 1 (`clrm_result.json` only) |
| `plot_paper_figures.py` | part 1 + the truth `.INC` from the repo's `studies_generated_fields.tar.gz` |
| `plot_fopt.py` | part 1 |
| `plot_v2_production.py` | part 1 |
| `plot_v2_npv_controls.py` | part 1 + the configs (in the repo) |
| `plot_perm_maps.py` | part 1 **and part 2** |
| `plot_truth_summary.py`, `compare_studies.py` | part 1 **and part 2** |
| anything under `examples/voi_toy/` | **neither** — the toy model is pure NumPy and needs no simulation data at all |

---

## Verify, then extract

```bash
sha256sum -c - <<'EOF'
202a542fe6ef4df56b0115922ba8c51a9bfb72309225cf9ca591ae5470762612  clrm_simulation_distillate.tar.gz
113fd75c8339b600282e9c927c930c8f795673cc84eef565b802344d808fc698  clrm_simulation_supplement.tar.gz
EOF

cd /path/to/petlab          # this repo
tar -xzf /path/to/clrm_simulation_distillate.tar.gz
tar -xzf /path/to/clrm_simulation_supplement.tar.gz
tar -xzf archive/bundles/studies_generated_fields.tar.gz   # truth/prior .INC fields

ls simulations/clrm/study        # expect 29 run directories
```

Then, with the venv set up (`python3 -m venv .venv && .venv/bin/pip install -e .`),
every figure rebuilds without a simulator. [`../RECOVERY.md`](../RECOVERY.md) has the
full staged procedure.

**This was verified end to end**, not assumed: a clean clone plus these two
archives regenerates all 83 SPE10 figures and the toy set, and
`plot_captured_fraction.py` reproduces the study's published captured
fractions exactly (47.90 / 65.16 / 37.26 / 80.47).

---

## What is deliberately not here

Restart files, `.UNSMRY`/`.UNRST`/`.EGRID` binaries, and the per-member
simulator working directories — roughly 349 GB. Nothing downstream reads
them. Their only use would be forensic re-inspection of a specific
simulation, and even then a rerun would be the normal route.

Be aware that a rerun is **a new sample, not a replay**: optimizer paths on
this problem are strongly path-dependent (three warm starts on the same
truth landed 23% apart), so a rerun will not reproduce a stored NPV exactly.
That is a property of the problem, documented in the study, not a defect in
this archive.
