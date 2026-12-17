# The simulation distillate — manifest and verification

This file describes the one artifact of the backup that is **not** in git.
Copy it off the old machine by hand before losing access; everything else
is in this repo.

**There are two files.** Copy both; the second closes gaps the first
leaves, found by auditing what every plotting script actually opens.

| | part 1 | part 2 |
|---|---|---|
| file | `clrm_simulation_distillate.tar.gz` | `clrm_simulation_supplement.tar.gz` |
| size | 436 MB | 648 MB |
| files inside | 376,783 | 24,894 |
| sha256 | `202a542fe6ef4df56b0115922ba8c51a9bfb72309225cf9ca591ae5470762612` | `113fd75c8339b600282e9c927c930c8f795673cc84eef565b802344d808fc698` |

Both were at `/home/muhammih/journal/petlab_backup/` on the old machine,
built 2026-12-17.

## What is in them

**Part 1** — for all 29 runs under `simulations/clrm/study/`:

- `clrm_result.json` and `checkpoint.json`
- every `*/results/summary/**/*.npy` — per-stage ensemble and realised-truth
  production vectors (FOPT, WOPR, WWCT, WWIR, YEARS, ...)
- every `*/posterior/*.npy` — the ES-MDA posterior parameter fields

That covers `plot_paper_figures.py`, `plot_captured_fraction.py`,
`plot_fopt.py`, `plot_v2_production.py` and `plot_v2_npv_controls.py`.

**Part 2** — the three things part 1 missed:

- `*/truth/BASE_*_Truth/**/*.DATA` — the truth decks. `plot_perm_maps.py`
  reads the truth permeability out of the deck, not from an `.INC`.
- `*/stage_*/ensemble/*/*.DATA` — the ensemble member decks.
  `plot_perm_maps.py` builds its *prior* panel from these, deliberately
  (see that script's docstring on why the decks, not the posterior arrays).
- `*/sampled_parameters/*.npy` — prior and truth parameter arrays, read by
  `plot_truth_summary.py` and `compare_studies.py`.

Paths in both are preserved **relative to the repo root**, so extracting at
the root puts everything exactly where the scripts expect it.

What is still omitted: restart files and binary simulator output — the other
~349 GB, which nothing downstream reads.

## Verify, then extract

```bash
sha256sum -c - <<'EOF'
202a542fe6ef4df56b0115922ba8c51a9bfb72309225cf9ca591ae5470762612  clrm_simulation_distillate.tar.gz
113fd75c8339b600282e9c927c930c8f795673cc84eef565b802344d808fc698  clrm_simulation_supplement.tar.gz
EOF

cd /path/to/petlab                                     # the repo root
tar -xzf /path/to/clrm_simulation_distillate.tar.gz
tar -xzf /path/to/clrm_simulation_supplement.tar.gz
ls simulations/clrm/study                              # expect 29 run directories
```

Then every SPE10 figure rebuilds without a simulator — see
[../RECOVERY.md](../RECOVERY.md) Stage 3.
