# The simulation distillate — manifest and verification

This file describes the one artifact of the backup that is **not** in git.
Copy it off the old machine by hand before losing access; everything else
is in this repo.

| | |
|---|---|
| file | `clrm_simulation_distillate.tar.gz` |
| location on the old machine | `/home/muhammih/journal/petlab_backup/` |
| size | 436 MB |
| files inside | 376,783 |
| sha256 | `202a542fe6ef4df56b0115922ba8c51a9bfb72309225cf9ca591ae5470762612` |
| built | 2026-12-17 |

## What is in it

For all 29 runs under `simulations/clrm/study/`:

- `clrm_result.json` and `checkpoint.json`
- every `*/results/summary/**/*.npy` — per-stage ensemble and realised-truth
  production vectors (FOPT, WOPR, WWCT, WWIR, YEARS, ...)
- every `*/posterior/*.npy` — the ES-MDA posterior parameter fields

Paths are preserved **relative to the repo root**, so extracting at the root
puts everything exactly where the analysis and plotting scripts expect it.

What it omits: the decks, restart files and binary simulator output — the
other ~349 GB, which nothing downstream reads.

## Verify, then extract

```bash
sha256sum -c - <<'EOF'
202a542fe6ef4df56b0115922ba8c51a9bfb72309225cf9ca591ae5470762612  clrm_simulation_distillate.tar.gz
EOF

tar -tzf clrm_simulation_distillate.tar.gz | wc -l    # expect 376783

cd /path/to/petlab                                     # the repo root
tar -xzf /path/to/clrm_simulation_distillate.tar.gz
ls simulations/clrm/study                              # expect 29 run directories
```

Then every SPE10 figure rebuilds without a simulator — see
[../RECOVERY.md](../RECOVERY.md) Stage 3.
