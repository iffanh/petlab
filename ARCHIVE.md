# Archive and provenance

Written 2026-12-17, when the machine the CLRM study ran on was about to
become unavailable. This file says **what is input, what is output, and
what can be rebuilt from what**. For the step-by-step "I am on a new
machine, get me back to work" procedure, see [RECOVERY.md](RECOVERY.md).

The study this archives is documented in `docs/CLRM_STUDY.md` (SPE10) and
`docs/CLRM_STUDY_TOY.md` (the Barros toy model).

---

## 1. The three tiers

| tier | what | where | size |
|---|---|---|---|
| **Source** | code, decks, the original SPE10 field, study configs, docs | this repo, tracked normally | ~10 MB |
| **Distilled results** | final NPVs, figures, reference bundles | this repo, `archive/` + `docs/figures/` | ~100 MB |
| **Raw simulation output** | every deck, restart and summary of every run | **NOT in git** — ~350 GB, 13 GB per run x 29 runs | see §4 |

Raw output was never a candidate for GitHub. What replaces it is the
**distillate** (§4): every number and every array the analysis and plotting
scripts actually read, at their original relative paths, so scripts run
unmodified after extraction.

---

## 2. Input data — what the study starts from

### 2.1 True source (cannot be regenerated; losing it loses the study)

- `data/SPE10_CLRM/SPE10_CLRM.DATA` — the deck. 60x60x1 five-spot:
  1 central water injector (`INJ1`), 4 corner producers (`PROD1..PROD4`),
  all BHP-controlled. Initial reservoir pressure 170 bar.
- `data/SPE10_CLRM/realizations/PERM{X,Y,Z}_100.INC` — the original
  SPE10-layer-style permeability field. **Every truth and every prior in
  the study is derived from this one field.**
- `data/SPE10_CLRM/*.json` — base study configs.
- **`data/SPE10_CLRM/studies/configs/*.json` — the ~60 CLRM run configs.**
  These are tracked by an explicit exception in `.gitignore`. They are
  **not** regenerable: `make_study_configs.py` only knows the real-truth
  `_t1` matrix, while every `v2`/`v3` config was hand-derived. This was the
  single largest reproducibility risk in the repo and is why the ignore
  rules were amended.
- `examples/voi_toy/*.py` — the toy model is pure NumPy, so it is both
  source *and* fully re-runnable anywhere, with no simulator (§5).

### 2.2 Deterministically regenerable (kept anyway, for independence)

`data/SPE10_CLRM/studies/truth_*/` — the truth and prior permeability
fields. Every one is a seeded draw, so the generator scripts reproduce them
bit-for-bit. Kept as `archive/bundles/studies_generated_fields.tar.gz`
(23 MB) so you need not trust that claim to get moving.

Regeneration order matters, and all three run **from the repo root**:

```bash
python3 data/SPE10_CLRM/generate_study_priors.py            # truth_1..4: truth (case 100) + 50-member prior
python3 data/SPE10_CLRM/generate_singleperm_prior_t1.py     # truth_1_singleperm: PERMY:=PERMX, PERMZ:=0.22*PERMX
python3 data/SPE10_CLRM/generate_singleperm_synth_truth_t1.py   # adds case 201 -- THE TRUTH v2/v3 ACTUALLY USE
```

**The truth used by every `v2`/`v3` result is case 201**, not the real
field (case 100). It is a held-out draw from the prior's own generative
recipe, so truth and prior come from one family — see `docs/CLRM_STUDY.md`
§17.5 for why the real field could not be used (it sits outside the prior
family on log-PERMX spread, z = +2.73).

---

## 3. Output kept in this repo

| path | contents |
|---|---|
| `archive/results/*.json` | **29 `clrm_result.json`**, one per run, renamed to the run name. Final NPV, per-stage diagnostics, applied controls, optimizer traces. Every headline number in both study docs traces to these. |
| `archive/results_v2_archive/` | the already-distilled `v2`/`v2c` results (the live runs were pruned). |
| `archive/bundles/logs.tar.gz` | 169 MB of driver/run logs, compressed to 12 MB. |
| `archive/bundles/studies_generated_fields.tar.gz` | §2.2. |
| `docs/figures/` | every SPE10 figure, including the paper set (`paper_*.png`) and the conceptual `mpc_illustration.png`. |
| `examples/voi_toy/results/` | every toy figure, plus the toy study's own result JSONs (small, tracked directly). |
| `writeup_export/` | the five hand-off zips built 2026-09-03. **Stale** — they predate the 14 Sep figures (`mpc_illustration.png`, the decline-model pair). Rebuild rather than trust. |

---

## 4. The simulation distillate (downloaded separately, not in git)

**Two files**, neither pushed to GitHub by choice; download both off the old
machine manually. Full manifest and checksums in `archive/DISTILLATE.md`.

| file | size | files | holds |
|---|---|---|---|
| `clrm_simulation_distillate.tar.gz` | 436 MB | 376,783 | `clrm_result.json`, `checkpoint.json`, every `*/results/summary/**/*.npy`, every `*/posterior/*.npy` |
| `clrm_simulation_supplement.tar.gz` | 648 MB | 24,894 | the truth decks, the ensemble member decks, and every `*/sampled_parameters/*.npy` |

The supplement exists because an audit of what each plotting script actually
opens found three paths the first archive missed: `plot_perm_maps.py` reads
the truth permeability out of a **deck**, not an `.INC`, and builds its prior
panel from the **ensemble member decks**; `plot_truth_summary.py` and
`compare_studies.py` read `sampled_parameters/*.npy`.

Both preserve their **original relative paths** under
`simulations/clrm/study/`. Untar both at the repo root and every plotting and
analysis script works unmodified. **Verified end to end**: a clean clone plus
these two archives regenerates all 83 SPE10 figures and the toy set.

What they deliberately omit: restart files and binary simulator output — the
other ~349 GB, which nothing downstream reads.

---

## 5. What can be rebuilt, and what cannot

| | needs | possible after recovery? |
|---|---|---|
| Every number/table in both study docs | `archive/results/` | **yes**, from this repo alone |
| Every toy-model figure and number | nothing but Python | **yes** — pure NumPy, no simulator, ~minutes |
| Every SPE10 figure | the distillate (§4) | **yes**, no simulator needed |
| A *new* SPE10 CLRM run | OPM `flow` + ~13 GB disk/run | yes, but it is a fresh run, not a reproduction: see the caveat below |

**On bit-for-bit reproduction of a run.** The priors and truths are seeded
and reproduce exactly. The *runs* may not: `docs/CLRM_STUDY.md` §15 records
that ensemble sampling was unseeded for scalar parameters (SPE10 is
file-backed so it is unaffected) and that a resume re-creates `E_0`.
Optimizer paths are also sensitive — §6 records three warm starts on the
same truth landing 23% apart. Treat a rerun as a new sample, not a replay.

---

## 6. Known open items, carried forward

- **`perfect_v3f` was never run** — the demanding-CVaR scenario has no
  perfect-information bound, so no captured fraction exists for it. Warm-start
  from `closed_v3f_s1` (NPV 853,013,862) if you ever want it.
- **`docs/CLRM_STUDY_TOY.md` §9.3 is flagged stale** and was not
  regenerated: it is written against `target=4100` while the code now uses
  `DEMAND_TARGET=2850`, and against an infeasibility baseline that no longer
  exists. It needs its own reference-ensemble recomputation.
- **Scope**: all current analysis is the **`v3` generation only**, and
  **`v3e` is excluded** (broken CVaR margin, superseded by `v3f`). `v2`/`v2c`
  survive only as the "before" side of the optimizer-budget comparison in
  `docs/CLRM_STUDY.md` §19.
- **n = 3 seeds** everywhere on SPE10. The toy study has 100 truths.
