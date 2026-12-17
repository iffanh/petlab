# Archived CLRM run results

`clrm_result.json` (or `checkpoint.json`, for runs that never finished) from
every SPE10 and SPE1 CLRM run made up to 2026-08-21, kept after the raw
simulation output was deleted.

These are the numbers quoted throughout `docs/CLRM_STUDY.md` §1-16 and
`docs/CLRM_STUDY_SPE1.md`. Each file carries `final_truth_objective`,
`applied_controls`, and per-stage diagnostics (`x_best`,
`parameter_rmse_before`/`_after`, `n_evaluations`, `optimizer_history`,
`termination_status`), so every headline figure stays checkable.

What is **not** recoverable from here: the ensemble decks, posterior
parameter fields and summary vectors. Anything needing those -- the `cos`
diagnostics of §11/§14/§17.3, the spread/clip-saturation tables -- would
need the runs redone.

Note `parameter_rmse_*` is **bias only** (error of the ensemble mean), not
per-member error. See §17.7 before drawing conclusions from it rising.

Configs for the superseded runs were deleted in the same cleanup; the
working v2 configuration is documented in full in §17.2, and the
truth-2/3/4 matrix regenerates with
`python3 examples/optimization/spe10/make_study_configs.py`.
