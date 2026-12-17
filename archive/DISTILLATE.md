# CLRM simulation archives

An identical copy of this file sits next to the tarballs themselves.

Two tarballs holding the simulation data behind the SPE10 closed-loop
reservoir management (CLRM) study. The code, study configs, documentation,
figures and headline numbers are at **github.com/iffanh/petlab**; these
archives hold the arrays those results are computed from.

| | `clrm_simulation_distillate.tar.gz` | `clrm_simulation_supplement.tar.gz` |
|---|---|---|
| size | 436 MB | 648 MB |
| files | 376,783 | 24,894 |
| sha256 | `202a542fe6ef4df56b0115922ba8c51a9bfb72309225cf9ca591ae5470762612` | `113fd75c8339b600282e9c927c930c8f795673cc84eef565b802344d808fc698` |

---

## 1. Contents

Both archives unpack into `simulations/clrm/study/`, one directory per run,
29 runs in total.

### `clrm_simulation_distillate.tar.gz`

```
simulations/clrm/study/<run>/
├── clrm_result.json                              final NPV, per-stage diagnostics,
│                                                 applied controls, optimizer traces,
│                                                 constraint margins
├── checkpoint.json                               resume bookkeeping
├── final/truth/results/summary/<case>/*.npy      the truth's realised production
└── stage_<N>/
    ├── ensemble/results/summary/<member>/*.npy   each member's predicted production
    ├── truth/results/summary/<case>/*.npy        the truth at that stage
    ├── cvar_probe/results/summary/…              ensemble evaluations behind the
    ├── e0_ensemble/results/summary/…             CVaR margin's Lipschitz constant
    └── posterior/*.npy                           ES-MDA posterior parameter fields
```

### `clrm_simulation_supplement.tar.gz`

```
simulations/clrm/study/<run>/
├── truth/BASE_SPE10_CLRM_Truth/SPE10_CLRM_201/
│   ├── SPE10_CLRM_201.DATA                       the truth deck
│   └── sampled_parameters/*.npy                  truth PERMXARR/PERMYARR/PERMZARR
└── stage_<N>/
    ├── BASE_SPE10_CLRM_Prior/SPE10_CLRM_<i>/sampled_parameters/*.npy
    │                                             prior ensemble parameter arrays
    │                                             (50 members × 3 fields × 6 stages)
    └── ensemble/SPE10_CLRM_<i>/SPE10_CLRM_<i>.DATA
                                                  ensemble member decks
                                                  (50 members × 5 stages)
```

---

## 2. Description

### The runs

Directories are named `<mode>_<scenario>[_s<seed>]`.

**Modes** — the control strategies compared:

| mode | stages | assimilates | |
|---|---|---|---|
| `openloop` | 1 | no | optimise once over the whole horizon, commit everything |
| `noassim` | 5 | no | re-optimise each stage against the same, never-updated prior |
| `closed` | 5 | yes | re-optimise each stage and assimilate first |
| `perfect` | 1 | n/a | optimise directly on the true field: the best-achievable reference |

`noassim − openloop` isolates the value of re-planning structure;
`closed − noassim` isolates the value of the information.

**Scenarios** — the output constraint applied:

| suffix | constraint |
|---|---|
| `v3` | unconstrained |
| `v3c` | per-well capping, `WWCT:PRODn <= 0.90`, 90% chance constraint |
| `v3d` | demanding, `FOPT >= 2.30e6`, enforced with VaR |
| `v3e` | demanding, CVaR with a miscalibrated margin; superseded by `v3f` |
| `v3f` | demanding, CVaR with the corrected margin |

`closed` carries three seeds (`_s1`/`_s2`/`_s3`), differing only in ES-MDA's
observation-perturbation draw. Five scenarios × (1 `openloop` + 1 `noassim`
+ 3 `closed`) = 25, plus `perfect` for `v3`, `v3c`, `v3d` and `v3e` = 29.
`stage_<N>` spans 0–5 for `noassim` and `closed`, and is stage 0 alone for
the single-stage `openloop` and `perfect`.

### The arrays

**Summary vectors** (`*/results/summary/<case>/*.npy`) — one `.npy` per
simulator vector, each a 1-D `float64` series of 43 samples spanning the
8-year horizon, with `YEARS.npy` as the shared time axis:

- field totals: `FOPR`, `FOPT`, `FWPR`, `FWPT`, `FWCT`, `FWIR`, `FLPR`
- per well, for `INJ1` and `PROD1`–`PROD4`: `WBHP`, `WOPR`, `WWPR`,
  `WWCT`, `WWIR`

Every production, ensemble-fan, water-cut and FOPT figure is drawn from
these, and the constraint checks are evaluated against them.

**Posterior fields** (`stage_<N>/posterior/PERMXARR_<i>.npy`) — one array of
3600 `float64` values per ensemble member, the permeability field on the
60×60 grid after that stage's assimilation. The study uses the single-PERM
parameterisation: `PERMX` is the only uncertain, updated field (3600
unknowns), with `PERMY` tied to it at 1.0× and `PERMZ` at 0.22×, so
`PERMYARR`/`PERMZARR` are derived rather than independently estimated.

**Decks** (`*.DATA`) — Eclipse-style input decks carrying the permeability
field inline. `plot_perm_maps.py` parses the truth's permeability from the
truth deck, and builds its prior panel from the ensemble member decks.

**Parameter arrays** (`sampled_parameters/*.npy`) — the prior and truth
parameter fields, read by `plot_truth_summary.py` and `compare_studies.py`
to compute parameter RMSE against the true field.

`SPE10_CLRM_201` identifies the truth: case 201, a held-out draw from the
prior's own generative recipe rather than the real SPE10 field (case 100),
so truth and prior come from one family.

---

## 3. Extracting

```bash
sha256sum -c - <<'EOF'
202a542fe6ef4df56b0115922ba8c51a9bfb72309225cf9ca591ae5470762612  clrm_simulation_distillate.tar.gz
113fd75c8339b600282e9c927c930c8f795673cc84eef565b802344d808fc698  clrm_simulation_supplement.tar.gz
EOF

cd /path/to/petlab          # this repo
tar -xzf /path/to/clrm_simulation_distillate.tar.gz
tar -xzf /path/to/clrm_simulation_supplement.tar.gz
tar -xzf archive/bundles/studies_generated_fields.tar.gz   # truth/prior .INC fields

ls simulations/clrm/study        # 29 run directories
```

Paths inside both archives are relative to the repo root, so extracting
there puts every file where the analysis and plotting scripts expect it.
With the environment installed (`python3 -m venv .venv && .venv/bin/pip
install -e .`), the figures rebuild without a simulator:

```bash
.venv/bin/python examples/optimization/spe10/plot_paper_figures.py
.venv/bin/python examples/optimization/spe10/plot_captured_fraction.py
.venv/bin/python examples/optimization/spe10/plot_fopt.py v3
.venv/bin/python examples/optimization/spe10/plot_v2_production.py
.venv/bin/python examples/optimization/spe10/plot_v2_npv_controls.py
.venv/bin/python examples/optimization/spe10/plot_perm_maps.py
```

[`../RECOVERY.md`](../RECOVERY.md) covers the full staged procedure, including
running new cases.
