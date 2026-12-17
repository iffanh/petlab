# Open-loop vs closed-loop study — running instructions

This is a handover document. It describes what the study is trying to
establish, how to run it, and — most importantly — the mistakes already made
and the reasons behind choices that look arbitrary. Read the whole thing
before starting a run; several settings that look tunable are not, and one
that looks obviously wrong is deliberate.

> **Start with §17 if you want a working configuration.** Sections 1-16
> document a study whose assimilation was net *harmful*, and the diagnosis
> of why. §17 is the rebuilt setup (2026-08-21) where closed-loop finally
> beats `noassim` on every seed -- it lists the full config and what each
> setting is for. Where an earlier section contradicts §17, §17 wins; the
> earlier text is kept because the diagnostic path is the evidence for the
> fix, not because its conclusions still hold.
>
> §18 covers output constraints (capping vs demanding, the whole-horizon
> path-constraint trap, and CVaR).
>
> Two corrections that propagate everywhere: `inflation_decay=1.05` makes
> inflation *grow* with stage and was the single biggest cause of the
> damage (§17.3), and `parameter_rmse_*` in `clrm_result.json` reports
> **bias only**, so a rising value does not by itself mean the update is
> harmful (§17.7).
>
> **§19 is the current state of the evidence** (2026-08-27): the `v3`
> generation reruns `v2`/`v2c` with a materially bigger optimizer budget,
> which raises every captured-fraction number and confirms §17.6's caveat
> that the `v2` figures were budget-confounded. It also collects the
> already-complete `v3d`/`v3e`/`v3f` demanding-arm story (§18.6-18.10) under
> that same corrected budget, and states plainly what is still missing
> (`perfect_v3f`).

---

## 1. The question

Does closing the loop — history matching between control decisions — produce
better decisions than optimizing once on the prior and never updating?

Measured as NPV on a held-out "truth" reservoir, and normalized against what
perfect knowledge of that reservoir would be worth, so the answer reads
"closed-loop captured X% of the available prize" rather than an
uninterpretable "+5%".

## 2. The four cases

Each is a `petlab clrm` run; they differ only in what they may know and do.

| case | stages | assimilates | purpose |
|---|---|---|---|
| `perfect` | 1 | n/a (ensemble *is* the truth) | reference: best achievable |
| `openloop` | 1 | no | baseline |
| `noassim` | 5 | **no** | control: receding horizon without learning |
| `closed` | 5 | yes | the full loop |

`noassim` is the one people skip and shouldn't. A closed-loop run does two
things at once — it re-optimizes on a receding horizon *and* it assimilates.
Without `noassim` you cannot say which produced the gain, and on this problem
there is direct evidence the optimization structure alone is worth a lot (see
§6). The decomposition is:

```
noassim − openloop  =  receding-horizon structure alone (no information)
closed  − noassim   =  assimilation alone
```

## 3. Running it

```bash
cd <repo root>

# 1. Build the (truth, prior) pairs.  ~2 min.  Deterministic.
python3 data/SPE10_CLRM/generate_study_priors.py

# 2. Verify the priors before spending compute on them (see §4).

# 3. Emit the config matrix.  Re-run it after each openloop finishes --
#    `perfect` warm-starts from openloop's solution.
python3 examples/optimization/spe10/make_study_configs.py

# 4. Run.  Completes one truth at a time, skips finished runs, and retries
#    failures by resuming from checkpoint.json rather than restarting.
CASES="perfect openloop noassim closed" TRUTHS="1 2 3 4" \
  nohup setsid ./run_study.sh > study_driver.log 2>&1 &

# stop after the run in flight:  touch STOP_STUDY
```

Roughly 13 h per truth with all four cases (2.6 h each for openloop, noassim
and three closed seeds; ~30 min for perfect). About 52 h for four truths.

Runs are checkpointed per stage, so an interruption costs one stage. A killed
run is resumed simply by invoking the same command again.

**After the last `closed` run of each truth**, re-run `perfect` warm-started
from the best control vector *any* case found — not just openloop's. Closed-
loop has repeatedly beaten a bound started from openloop's basin. Procedure
is in §6.

## 4. Verify before you spend compute

This has caught three separate problems. Do not skip it.

After generating priors, check:

- **All truths equally informative.** `generate_study_priors.py` prints
  `R2` per truth; every truth must print the *same* value (0.85 at the
  committed settings). If they differ, the filter is not commuting with the
  shift and some truths are quietly harder than others.
- **Observation-space coverage**, not just parameter-space. A prior can
  bracket the truth cell-by-cell and still fail to reproduce its production.
  Simulate the prior ensemble at fixed controls and check the truth's
  production lies inside the ensemble range (~96% for Ne=50) with mean bias
  near zero. Parameter coverage alone certified a prior that under-predicted
  production by 31%.
- **Under *optimized* controls, not defaults.** The optimizer drives the
  system to extremes where model error amplifies: the same prior measured
  93.6% coverage at default controls and 65.9% under optimized ones.

## 5. Reading the results

```bash
python3 examples/optimization/spe10/plot_truth_summary.py 1
```

Report all of:

- **The distribution, not a mean.** Seed-to-seed spread was ±2.9 pp on an
  early configuration. Any difference smaller than the spread is invisible to
  a single run.
- **The per-stage trajectory.** A run that peaks at stage 1 and gives value
  back looks identical to a steady climb if only the final NPV is reported.
  Both have occurred here.
- **Ensemble health alongside NPV.** Coverage, parameter RMSE and
  spread/error were highly reproducible across seeds while NPV was not, so
  they are the reliable basis for comparing configurations. NPV is the noisy
  one.

## 6. Known results and traps

### The reference is a local optimum

Optimizing directly on the truth from three different starting points gave
**6.15e8, 7.05e8, 7.58e8** — a 23% spread, every one converged
("minimum radius reached"). So:

- Call it **"best achievable found"**, never "the optimum".
- The captured-fraction is an **upper** estimate; a better reference lowers it.
- Always re-run it warm-started from the best control vector found by *any*
  case, after all cases for that truth finish. Closed-loop has beaten a bound
  started from openloop's basin more than once.

Optimizer path matters more than information on this problem. That is itself
a finding worth reporting.

### History matching does not currently improve the model

On truth 1 with the committed configuration, across five assimilations:
parameter RMSE rose 1.07 → 1.16, calibration degraded (spread/error 1.2 →
1.9), and the ensemble's *production* match to the truth got worse
(3.6% → 4.9–6.7% mismatch). Three independent diagnostics agree.

Yet closed-loop still returned **+5.49%** over open-loop (three seeds, sd
0.53 pp), capturing 48% of the available gap. That gain therefore probably
comes from re-optimization, not learning — which is exactly what `noassim`
measures. **Do not report it as CLRM/history-matching value until `noassim`
has been run.**

Diagnosis of *why* HM does nothing (all offline, no simulator):

- Not a sign or mapping error — the update is uncorrelated with the truth
  direction (cos ≈ −0.1), not inverted (which would be ≈ −1).
- Not unidentifiable — the ideal correction would leave a data signature 8×
  the noise floor; only 8% of groups fall below it.
- **It is observations-per-member.** A gain built from *n* observations can
  correct at most *n* directions. Each group sees 2–10 observations against
  ~49 span dimensions, so the update touches a handful of directions in a
  10,800-parameter field.

### `max_observation_times` — do not raise it without raising `Ne`

The controlling ratio is observations-per-cell over ensemble size:

| Nd/Ne | effect |
|---|---|
| ≤ 0.2 | harmless; data fit slightly improves |
| ~0.4 | mild degradation |
| ≥ 0.9 | RMSE +0.38, data fit worsens, ensemble collapses |

At `Ne=50` the committed `max_observation_times=3` gives Nd/Ne ≈ 0.2 and is
close to right. Raising it to 12 (Nd/Ne ≈ 0.9) makes RMSE **worse by 0.38**.
I recommended 12 during this work and was wrong; the check that refuted it
took minutes offline and would have cost a 10-hour run otherwise.

To get real improvement you need *both* ~45 observations per group **and**
`Ne ≈ 225` to keep Nd/Ne ≤ 0.2 — 4–5× the simulation cost. Treat that as a
hypothesis, not a promise: cos stayed ≈ −0.1 at every setting tested,
including the safest, so a larger ensemble is shown to remove the harm but
not yet shown to produce benefit. Test it cheaply first with a single-stage
`Ne=200` assimilation (~1 h) before committing to a full study.

### The prior is deliberately optimistic

`SMOOTH_SIGMA=2.0` gives a trend that already explains **85%** of the truth's
log-permeability variance. That is not defensible as a seismic trend — a 48 m
filter on a 1440 m domain with 814 m well spacing is far finer than seismic
resolves. It was chosen to give closed-loop its best case.

Read any gain measured here as an **upper bound**. The seismic-plausible
setting is `SMOOTH_SIGMA=18`, `BIAS_FACTOR=3.0` (R² 0.44). Note the level
multiplier must change with sigma: a 432 m filter destroys the flow-carrying
channels so the level needs a 3.0 correction, while a 48 m filter leaves them
intact and needs only 1.15. Changing sigma alone produces a badly biased
prior — a mistake made once already.

### Things that bit us

- **`pgrep -f "petlab clrm"` matches its own command line.** A wrapper that
  waits on it waits forever, and status checks report false positives. Use a
  bracketed pattern: `ps -eo args | grep -E "[p]etlab clrm"`.
- **`nohup setsid` did not always survive the parent agent exiting.** Runs
  were lost twice. On a 24/7 machine prefer `tmux`/`systemd`, or just accept
  the checkpoint-resume.
- **The Bash tool caps at 10 min per call** — long runs must be backgrounded.
- **Single-stage configs crash `run_and_plot.py`** (it assumes ≥2 stages), so
  `openloop` and `perfect` can't be plotted with it. Cosmetic; the numbers in
  `clrm_result.json` are fine.
- The "value of closing the loop" printed by `run_and_plot.py` uses stage 0 of
  the closed-loop run as baseline, which had a fifth of the budget. Use the
  dedicated `openloop` run instead. `plot_truth_summary.py` already does.

## 7. State at handover

**The table below (real truth, case 100, prior A R²=0.85) is what a prior
session reported. Its run outputs do not exist in this repo — that session's
machine is gone, and `openloop_t1`/`noassim_t1`/`closed_t1_s*`/`perfect_t1`
have never actually been run here.** Treat the numbers as inherited claims,
not reproducible local results, until the real matrix below is (re-)run.

| case | NPV | vs open-loop | share of gap |
|---|---|---|---|
| openloop | 6.7939e8 | -- | -- |
| noassim | 7.2774e8 | +7.12% | 62% |
| closed seed 1 / 2 / 3 | 7.1442e8 / 7.2081e8 / 7.1475e8 | +5.49% (sd 0.53 pp) | 48% |
| perfect (best found) | 7.5765e8 | +11.52% | 100% |

Truths 2–4 have no runs. Their perfect-information values from an early
attempt (6.4526e8, 7.7952e8, 8.1519e8) were computed cold-start at matched
budget and are **under-converged — discard them** and recompute per §6.

## 8. What has actually run in this repo: the synthetic-truth side study

Between handover and now, no one ran the real-truth matrix above. Instead,
the single-stage Ne=200 check from §6 ("test it cheaply first") was extended
into a full 5-stage open/noassim/closed study using a **synthetic in-family
truth** instead of the real one:

- Truth is case 201, generated by `generate_ne200_synthetic_truth_t1.py` —
  the same trend+noise recipe as the prior itself, one case number beyond the
  200-member pool built by `generate_ne200_prior_t1.py`. Unlike the real
  SPE10 truth, it is a genuine draw from the ensemble's own generative
  family, so it removes real-reservoir model mismatch as a confound. Still
  Ne=50 (only the pool it's drawn from is bigger, `truth_1_ne200/`, 200
  members instead of `truth_1/`'s 50).
- Configs: `*_synth_t1*.json` in `data/SPE10_CLRM/studies/configs/`. Not
  produced by `make_study_configs.py` (which only knows the real-truth `_t1`
  matrix) — hand-derived from the real configs, differing only in
  `truth_case_number` (201 vs 100), the realization-pool path, and
  `n_parallel` (24 vs 14).
- Do not confuse this with the real matrix. Same prior distribution and HM
  settings, different truth. A result here does not confirm or replace the
  corresponding `_t1` (real-truth) result — it's a separate, complementary
  check of whether an HM finding survives the best-case identifiability
  scenario.

### Results so far

| case | NPV | vs open-loop | notes |
|---|---|---|---|
| `openloop_synth_t1` | 6.3112e8 | -- | done 2026-08-17 |
| `noassim_synth_t1` | 6.9750e8 | +10.52% | done 2026-08-17 |
| `closed_synth_t1_s1` | 7.0682e8 | +12.00% | done 2026-08-14 |
| `closed_synth_t1_s2` | 6.8963e8 | +9.27% | done 2026-08-18 |
| `closed_synth_t1_s3` | 6.8343e8 | +8.29% | done 2026-08-18 |
| `perfect_synth_t1` (v1, discarded) | 6.5686e8 | -- | done 2026-08-18, 507/800 evaluations — **invalid, see below** |
| `perfect_synth_t1` (v2) | -- | -- | running (launched 2026-08-18), warm-started from closed s1's applied controls |

Decomposition, all three closed seeds in: receding-horizon structure alone
(noassim − openloop) ≈ **+10.52%**; assimilation on top of that
(closed mean − noassim) ≈ **−0.67 pp** (closed mean 6.9329e8, +9.85%, vs
noassim's +10.52%). This reverses the seed-1-only read above — with the full
seed spread (+8.29% to +12.00%, ~3.7 pp), closed-loop's mean sits *below*
noassim, matching every real-truth closed seed also landing below noassim
(§6). Assimilation net-subtracts value here too, once you don't cherry-pick
a single seed — reinforcing, not contradicting, §6's finding.

**The calibration diagnostic still says HM hurts, even here.** Across all 5
assimilation steps of `closed_synth_t1_s1`, parameter RMSE rose monotonically
for all three fields (PERMX 0.645→0.677, PERMY 0.629→0.662, PERMZ
1.349→1.462) despite the truth being drawn from the prior's own family — the
friendliest identifiability setting there is. This is evidence *for* §6's
"observations-per-member" diagnosis over a truth-mismatch explanation: even
with mismatch removed, HM still degrades the parameters here.

### `perfect_synth_t1` v1 was not usable as a bound

The §6 local-optimum trap ("the reference is a local optimum") reproduced
exactly, despite warm-starting from `openloop_synth_t1`'s solution before
launching (rather than the cold-start defaults the config still had).
Warm-starting from openloop alone was not enough: v1 converged (507/800
evaluations, stopped itself) to **6.5686e8 — below both `noassim_synth_t1`
(6.975e8) and `closed_synth_t1_s1` (7.068e8)**, i.e. a run with full
knowledge of the true field, more budget (800 vs 202), and DFTR searching
directly on it landed *worse* than two runs with strictly less information.
Only possible if the optimizer settled into a worse basin than the one
noassim/closed found by a completely different path. Archived (config and
output renamed `..._from_openloop`) rather than deleted, since it's a real
data point about warm-start sensitivity, not just a mistake to erase.

v2 is now running, warm-started from `closed_synth_t1_s1`'s `applied_controls`
(the actually-realized full-horizon vector, not just its stage-0 `x_best`) —
the run with the best NPV of anything found so far in this side study.

### Outstanding, this side study

- ~~`perfect_synth_t1` v2 — stopped mid-run 2026-08-18~~ **RESOLVED
  2026-08-20: it completed.** Final NPV **787,936,181**, which beats every
  other case in this side study, so it is a valid bound (unlike v1, below).
  The captured-fraction table this bullet asked for is now computed in §13.
- The real-truth matrix (§7) is still entirely unrun locally. Whether to
  reproduce it here, or keep treating §7's numbers as inherited, is an open
  question — it wasn't the priority this round.

## 9. Testing the "stale response between MDA sub-steps" hypothesis

§8's cross-seed comparison found the parameter-mean RMSE degradation is
near-identical across all three (independently-seeded) closed runs — not
noise, since the seed only perturbs the per-member observation draw, which
averages out across `Ne=50` in the ensemble *mean*. That ruled out
observation-perturbation noise and left two candidates for what *is*
deterministic enough to reproduce across seeds: (a) the already-documented
observations-per-member starvation (§6), and (b) a mechanism specific to
`update_local_analysis_schedule`'s multi-`alphas`-step approximation --
it doesn't re-simulate between sub-steps (a documented cost tradeoff), so
from sub-step 2 onward each gain correlates *already-updated* parameters
against the *original, pre-update* simulated response.

**Implemented and tested (b), on `closed_synth_t1_s1`.** Added
`HistoryMatchConfig.resimulate_between_steps` (default `False`, fully
backward compatible) -- when set, `update_local_analysis_schedule` takes a
new `simulate_fn` argument (`historymatch/esmda.py`) and re-simulates the
whole ensemble at the stage's chosen controls after every `alphas` sub-step,
via a new `_make_resim_fn` helper in `clrm.py` that mirrors the existing
next-stage-ensemble construction. Cost: 4 extra `Ne=50` simulation batches
per stage (`len(alphas)`), ~1000 extra simulations across a 5-stage run --
in practice ~8-9 extra minutes of wall time on this machine, negligible
next to the run's total cost. Config:
`data/SPE10_CLRM/studies/configs/closed_synth_t1_s1_resim.json`, output
`simulations/clrm/study/closed_synth_t1_s1_resim/`.

**Result: hypothesis not confirmed.**

| stage | PERMX orig / resim | PERMY orig / resim | PERMZ orig / resim |
|---|---|---|---|
| 0 | 0.6453 / 0.6457 | 0.6302 / 0.6295 | 1.3591 / 1.3574 |
| 1 | 0.6475 / 0.6473 | 0.6325 / 0.6351 | 1.3735 / 1.3715 |
| 2 | 0.6532 / 0.6569 | 0.6497 / 0.6366 | 1.4088 / 1.4072 |
| 3 | 0.6659 / 0.6738 | 0.6520 / 0.6449 | 1.4376 / 1.4393 |
| 4 (final) | 0.6773 / 0.6828 | 0.6622 / 0.6562 | 1.4620 / 1.4742 |

The resim run's own RMSE still rose every single stage, all three fields,
zero exceptions -- the same qualitative monotonic-degradation pattern as
the original, un-fixed by re-simulation. PERMY tracked consistently a
little better than the original throughout; PERMX and PERMZ tracked a
little worse, more so by the end. Final NPV came in slightly *below* the
original seed 1 (702,443,281 vs. 706,819,527, ~-0.6%), not an improvement.

**Conclusion: the stale-response approximation is not the driver.** Fixing
it changed the numbers by a small, mixed-sign amount per field/stage but
left the core finding -- monotonic parameter-mean degradation every stage,
regardless of seed -- completely intact. This strengthens (by elimination)
§6's observations-per-member / local-covariance-sampling-noise diagnosis as
the actual cause: each local group's gain is estimated from only 2-10 real
observations against up to `Ne-1=49` representable directions, and that
starvation, not this particular implementation shortcut, is what's biasing
the correction. The `Ne≈225` / ~45-obs/group experiment §6 proposes (never
run) remains the untested lever that actually targets this cause.

## 10. Testing whether fewer independent uncertain fields helps: single-PERM

Prompted by asking "why doesn't assimilation help at all, consistently" --
one candidate not yet tested: PERMX, PERMY, PERMZ are each independently
sampled/assimilated (§7-9 all update all three), but checking the real
truth field directly shows **PERMY = PERMX exactly** in it (correlation
1.0, ratio std 0.000, computed directly from `PERMX_100.INC`/
`PERMY_100.INC`) -- the current 3-independent-field prior is spending
ES-MDA's already-scarce observations-per-member budget "correcting" PERMY
independently when the truth carries zero independent information there.
PERMZ/PERMX is not constant (mean 0.222, std 0.211) but is a real,
if imperfect, approximation at that ratio.

**Important scope note:** this only holds for the *real* truth (case 100).
The synthetic truth (case 201, §8-9) was generated with independently
seeded noise per field (`generate_study_priors.py`), so PERMY only
correlates 0.81 with PERMX there (ratio range 0.04-25.6x) -- tying them for
that truth would introduce a new, artificial mismatch rather than remove
redundant uncertainty. This experiment therefore runs against the **real
truth**, not the `_synth_` line, and is the first real-truth-matrix run
actually executed in this repo (§7's table has always been inherited, never
reproduced locally).

### Implementation

Added `CLRMConfig.tied_parameters` (`config.py`): `{name: [source, factor]}`
-- after every stage, `name`'s posterior is derived from `source`'s
just-computed posterior as `factor * source` in physical space, instead of
being independently assimilated. `petlab.clrm._with_tied_parameters` does
the derivation (log-space additive shift, matching `build_parameter_matrix`/
`save_parameter_blocks`'s existing PERM log-transform convention) and both
`save_parameter_blocks` and the next stage's `_with_posterior_parameters`
call now use the tied-extended set, so PERMY/PERMZ keep tracking whatever
PERMX's *current* posterior is at every stage, not just their stage-0
value. `updated_parameters: ["$PERMXARR"]` alone means ES-MDA -- and
`_build_local_analysis_groups` -- only ever forms groups/gains for PERMX;
PERMY/PERMZ never enter the local-analysis solve at all. Verified against
the unit tests (60 passed, unchanged) and a standalone check of
`_with_tied_parameters` (PERMY block exactly reproduces PERMX's; PERMZ
block's `exp` ratio to PERMX is exactly 0.22 in every cell).

`data/SPE10_CLRM/generate_singleperm_prior_t1.py` builds
`data/SPE10_CLRM/studies/truth_1_singleperm/`: PERMX realizations 1-50 are
untouched copies of `truth_1`'s; PERMY realizations are exact copies of the
matching PERMX one; PERMZ realizations are `0.22 * PERMX`. The truth
(case 100) and the perfect-information ensemble are copied **unmodified**
from `truth_1` -- the truth keeps its own real, non-constant PERMZ/PERMX
relationship, so any residual PERMZ mismatch is a genuine test of the
approximation, not hidden by also forcing the truth to comply.

Configs: `openloop_t1_singleperm`, `closed_t1_singleperm_s{1,2,3}`,
`perfect_t1_singleperm` in `data/SPE10_CLRM/studies/configs/` -- real truth
(case 100), Ne=50 (matching the committed real-truth matrix, not the
`_synth_` line's Ne=50-from-a-200-pool), `n_parallel=14`.
`resimulate_between_steps` left off (default `False`) so this experiment
doesn't conflate with §9's finding.

### Status

`openloop_t1_singleperm` + `closed_t1_singleperm_s1/2/3` launched together
2026-08-18 (no dependency between them), all four confirmed running clean
(no errors) shortly after launch. `perfect_t1_singleperm` is **not**
launched yet -- queued to run only after all four finish and the actual
best control vector among them is known, warm-started from that (not
blindly from openloop), per the lesson from §8's `perfect_synth_t1` v1
(warm-starting from openloop alone was not enough there; running it early
wasted a run and had to be redone).

**Update 2026-08-18, stage 0/5 (closed seeds only; openloop still running,
no checkpoint yet since it's single-stage):**

`_with_tied_parameters` verified working end-to-end against the real
simulator, not just unit tests: `stage_0/posterior/` on all three closed
seeds contains `PERMXARR_*.npy`, `PERMYARR_*.npy`, *and* `PERMZARR_*.npy`,
even though `updated_parameters` names only `$PERMXARR` -- confirming the
derivation actually ran and wrote all three fields from the one ES-MDA'd
source.

| seed | PERMX RMSE, stage 0 | delta |
|---|---|---|
| s1 | 0.6828 → 0.6840 | +0.0011 |
| s2 | 0.6828 → 0.6841 | +0.0013 |
| s3 | 0.6828 → 0.6838 | +0.0010 |

Same direction (degradation) as every prior experiment (§6, §8, §9), same
tight cross-seed agreement as before. One stage of five is not enough to
call this confirmed or refuted either way -- recorded here as a data point,
not a conclusion.

**Update 2026-08-18, stage 1/5 (closed seeds; openloop still running, no
checkpoint yet):**

| seed | stage 0 → 1 | delta |
|---|---|---|
| s1 | 0.6840 → 0.6857 | +0.0017 |
| s2 | 0.6841 → 0.6861 | +0.0020 |
| s3 | 0.6838 → 0.6856 | +0.0018 |

Degradation continuing, still tightly seed-consistent, still no sign of a
different pattern from every prior experiment. 3 stages left.

### Final results: hypothesis not confirmed, real-truth matrix numbers computed

All four runs completed 2026-08-18, no errors.

**PERMX RMSE, full 5-stage trajectory (the only field ES-MDA touches now):**

| stage | s1 | s2 | s3 |
|---|---|---|---|
| 0 | 0.6828 → 0.6840 | 0.6828 → 0.6841 | 0.6828 → 0.6838 |
| 1 | → 0.6857 | → 0.6861 | → 0.6856 |
| 2 | → 0.6926 | → 0.6937 | → 0.6935 |
| 3 | → 0.6972 | → 0.7000 | → 0.6967 |
| 4 (final) | → 0.7047 | → 0.7112 | → 0.7066 |

Monotonic degradation, every stage, all three seeds, zero exceptions --
identical qualitative pattern to §6 (real truth, 3 independent fields), §8
(synthetic truth, 3 independent fields), and §9 (synthetic truth, resim
fix). **Cutting ES-MDA down to a single truly-uncertain field
does not fix it either.** Three independent fix attempts now agree:
observations-per-member is still standing as the only diagnosis not yet
ruled out by a direct test (§6's un-run `Ne≈225` experiment).

**NPV -- first real-truth-matrix numbers actually computed in this repo**
(§7's table has always been inherited from a lost session, never
reproduced):

| case | NPV | vs. openloop |
|---|---|---|
| `openloop_t1_singleperm` | 672,086,435 | -- |
| `closed_t1_singleperm_s1` | 714,248,587 | +6.27% |
| `closed_t1_singleperm_s2` | **724,482,450** | **+7.80%** |
| `closed_t1_singleperm_s3` | 705,800,401 | +5.02% |

Mean closed +6.36%, roughly the same ballpark as §7's inherited +5.49% (sd
0.53pp) for the original 3-independent-field real-truth study -- despite
the parameter-space degradation being just as present here, closed-loop
still beats openloop by a comparable margin, reinforcing (again) that the
gain is dominated by receding-horizon re-optimization, not assimilation
quality.

`perfect_t1_singleperm` launched 2026-08-18, warm-started from
`closed_t1_singleperm_s2`'s `applied_controls` (the best NPV of the four,
not openloop's) -- confirmed running clean shortly after launch. Once it
lands: captured-fraction table, and a check for the same local-optimum trap
that hit `perfect_synth_t1` v1 (§8) before trusting it as a bound.

### `noassim_t1_singleperm` — completing the decomposition

Launched 2026-08-18 alongside `perfect_t1_singleperm` (no dependency
between them), confirmed running clean. Same single-PERM tying
(`updated_parameters: ["$PERMXARR"]`, `tied_parameters` for PERMY/PERMZ),
5 stages, `assimilate: False`. Needed to decompose the single-PERM closed
result the same way §2 decomposes the original study:

```
noassim − openloop  =  receding-horizon structure alone
closed  − noassim   =  assimilation alone
```

Without it, the single-PERM closed-loop gain (+6.36% mean, see above)
can't be attributed between re-optimization and assimilation, same
caveat as §6's original "do not report it as CLRM/history-matching value
until noassim has been run."

## 11. What ES-MDA actually does to the ensemble

> **Framing corrected 2026-08-20.** This section was originally titled
> "Why does noassim beat closed-loop?", which assumed a premise the NPV
> numbers do not support -- see §13: closed's mean sits 2.68 pp below
> noassim with a standard error of 4.46 pp, i.e. indistinguishable from
> zero, and `closed_synth_t1_s1` actually *beats* noassim. What follows --
> the measurements of what the update does to the ensemble as an object --
> is measured and stands. The causal claim built on top of it did not, and
> has been removed.

§8/§10 established that the aggregate parameter-RMSE-to-truth metric
degrades monotonically under ES-MDA. That says the update is not helping
the model, but the optimizer never sees "RMSE" -- it sees `-mean(NPV)`
over the ensemble's realizations (`petlab/objective.py:156`), so what
matters mechanistically is what ES-MDA does to the ensemble as an object,
not just a scalar summary of it.

Two things checked directly, offline, on already-completed data
(`closed_synth_t1_s{1,2,3}`, using the known synthetic-truth PERMX array):

**1. Ensemble spread grows every stage, doesn't collapse.** Cellwise std
across all 50 members, before ES-MDA (prior, from the ensemble realizations
actually simulated) vs after (posterior, `PERMXARR_*.npy`), same number
identically for all 3 seeds:

| stage | prior std | posterior std | ratio |
|---|---|---|---|
| 0 | 119.4 | 134.5 | 1.13x |
| 1 | 134.5 | 163.5 | 1.22x |
| 2 | 163.5 | 194.0 | 1.18x |
| 3 | 194.0 | 215.0 | 1.11x |
| 4 | 215.0 | 224.3 | 1.04x |

Compounding across the 5 stages, spread roughly **doubles** end to end.
This rules out "over-confident collapse" as the mechanism (the usual
EnKF failure mode) -- if anything the opposite is happening.

**2. Every individual member gets further from the known truth, every
stage, unanimously.** Per-member RMSE-to-truth-array (mean over all 50
members), prior vs posterior, `closed_synth_t1_s1` (s2/s3 identical
pattern):

| stage | member RMSE prior | member RMSE post |
|---|---|---|
| 0 | 226.1 | 237.8 |
| 1 | 237.8 | 263.8 |
| 2 | 263.8 | 295.7 |
| 3 | 295.7 | 322.2 |
| 4 | 322.2 | 335.8 |

Not one stage, one seed, or one member improves. Member-mean error grows
~48% over the 5-stage horizon (226 → 336).

**Put together, this is the mechanism:** the local-analysis gain
(per-cell independent regression, previously LOO-diagnosed at mean
R² ≈ -0.06, i.e. statistically indistinguishable from fitting noise) is
not making a biased-but-shrinking correction -- it's injecting
uncorrelated, amplifying noise into essentially every cell, every member,
every stage. Because `E_i` is built by assimilating `E_{i-1}` (not `E_0`
-- SPE10 never adopted SPE1's `reassimilate_from_prior`), this noise
compounds: each stage's already-corrupted ensemble becomes the input to
the next stage's update, both its mean *and* its spread drifting further
from anything physical with each pass. `noassim` never touches this
loop -- it re-optimizes every stage against the same honest, unmolested
prior ensemble -- so it simply never accumulates the damage.

**What this does and does not establish.** It establishes that the update
degrades the ensemble as an object: monotonically, unanimously, in both
mean and spread. It does *not* establish that this costs NPV, and the
NPV numbers (§13) do not show a detectable cost. Two facts sit alongside
each other and both are real: the parameter update is measurably harmful
to the model, and closed-loop's realised NPV is statistically
indistinguishable from noassim's. §13's decomposition and the standing
RMSE-vs-NPV decoupling (see `CLRM_STUDY_SPE1.md`) are the reason those
are not a contradiction -- decision quality here is largely insensitive
to parameter quality in either direction.

This also now explains §10's single-PERM result differently than
originally framed: tying to one scalar field didn't fix the degradation
(RMSE still rose monotonically there too), but it likely bounded how much
noise a single scalar update per stage could inject compared to a
per-cell (~3600-parameter) local-analysis update -- consistent with
"fewer effective free parameters in the update = less room for a
noise-dominated gain to do damage," even though it wasn't enough to flip
the update net-positive in RMSE terms.

## 12. Removing ensemble inbreeding on SPE10 (single seed)

Same fix already validated on SPE1: `reassimilate_from_prior=True` +
`inflation=1.0`, so `E_i = ESMDA(E_0, data<=stage_i)` while the optimizer
still decides against the chained `E_{i-1}` (see `config.py`'s
`HistoryMatchConfig.reassimilate_from_prior` docstring). Config:
`closed_synth_t1_s1_e0.json`, single seed (seed 1), 5 stages, else
identical to `closed_synth_t1_s1.json`. `openloop_synth_t1` and
`noassim_synth_t1` don't touch ES-MDA at all, so they're unaffected by
the fix and were reused as-is rather than rerun.

Completed 2026-08-20, no errors.

| case | NPV | vs openloop | vs noassim |
|---|---|---|---|
| `openloop_synth_t1` | 631,120,000 | -- | -9.55% |
| `noassim_synth_t1` | 697,500,000 | +10.52% | -- |
| `closed_synth_t1_s1` (original, chained/inbred) | 706,820,000 | +12.00% | +1.33% |
| `closed_synth_t1_s1_e0` (inbreeding-fixed) | **695,645,272** | **+10.22%** | **-0.27%** |

**With inbreeding removed, closed-loop essentially ties noassim** (within
noise) rather than beating it -- matching what the 3-seed chained *mean*
already implied (693.29e6, also below noassim) once you don't read off a
single lucky seed. This one clean seed confirms that reading directly.

**RMSE still degrades monotonically even with the fix** (sum over
PERMX/PERMY/PERMZ: 2.622 -> 2.690 across all 5 stages, every stage
worse; `parameter_rmse_before` correctly flat at 2.6224 throughout,
confirming the fix is measuring against the constant `E_0` baseline as
intended). This confirms §11's mechanism is not an inbreeding artifact --
the within-stage local-analysis update degrades the ensemble on its own,
independent of cross-stage chaining. Cross-stage inbreeding is a second,
compounding layer on top of that within-stage noise injection, not the
root cause of it. Only one seed run so far; more seeds would be needed to
confirm the -0.27%-vs-noassim result isn't itself seed-lucky, the same
caveat §8's 3-seed-vs-1-seed reversal already taught for the chained
case.

### `perfect_t1_singleperm` — valid bound, captured-fraction table

Completed 2026-08-19, no errors. Unlike `perfect_synth_t1` v1 (§8), this
one **beats every case already found** -- warm-starting from the actual
best-found control vector (`closed_t1_singleperm_s2`, not openloop) worked
this time.

| case | NPV | vs. openloop | share of gap |
|---|---|---|---|
| `openloop_t1_singleperm` | 672,086,435 | -- | -- |
| `closed_t1_singleperm_s1` | 714,248,587 | +6.27% | 44.49% |
| `closed_t1_singleperm_s2` | 724,482,450 | +7.80% | 55.29% |
| `closed_t1_singleperm_s3` | 705,800,401 | +5.02% | 35.57% |
| `perfect_t1_singleperm` (best found) | **766,857,041** | +14.11% | 100% |

Closed-loop mean captures **45.12%** of the available gap -- in the same
ballpark as §7's inherited real-truth figure (48%) for the original
3-independent-field study, despite the parameter-space RMSE degrading
monotonically here too (previous section). Consistent with the running
theme: the NPV gain tracks re-optimization structure, not assimilation
quality, regardless of how many fields are tied together.

`noassim_t1_singleperm` still running (stage 0/5 as of this update, RMSE
flat at 0.6828 as expected since it never assimilates) -- once it lands,
the receding-horizon-alone vs. assimilation-alone decomposition described
above becomes computable.

## 13. Captured-fraction decomposition, and why the headline result is a *null*

`perfect_synth_t1` completed 2026-08-20 at **787,936,181** -- it beats
every other case in this side study, so unlike v1 (§8) it is usable as a
bound. That makes the captured-fraction table computable for the first
time.

openloop = 631,115,424, perfect = 787,936,181, **gap = 156,820,758**.

| case | NPV | vs openloop | captured |
|---|---|---|---|
| `openloop_synth_t1` | 631,115,424 | -- | -- |
| `closed_synth_t1_s3` | 683,434,856 | +8.29% | 33.36% |
| `closed_synth_t1_s2` | 689,627,617 | +9.27% | 37.31% |
| `closed_synth_t1_s1_e0` | 695,645,272 | +10.22% | 41.15% |
| **`noassim_synth_t1`** | 697,502,136 | +10.52% | **42.33%** |
| `closed_synth_t1_s1_resim` | 702,443,281 | +11.30% | 45.48% |
| `closed_synth_t1_s1` | 706,819,527 | +12.00% | 48.27% |
| `perfect_synth_t1` | 787,936,181 | +24.85% | 100% |

### The comparison is underpowered, not negative

closed (chained) mean captured = **39.65%**, **sd = 7.73 pp** across the
three seeds. noassim = 42.33%, and noassim is deterministic here (SPE10's
prior is file-backed and therefore identical across runs -- verified: stage-0
`prior_std` = 119.37 for all three seeds, to 5 significant figures -- and
there is no ES-MDA randomness in a noassim run), so it is a fixed point,
not a sample.

    difference = 39.65 - 42.33 = -2.68 pp
    standard error at n=3 = 7.73 / sqrt(3) = 4.46 pp

**-2.68 ± 4.46 pp is indistinguishable from zero.** `closed_synth_t1_s1`
(48.27%) beats noassim outright. Every statement of the form "noassim
beats closed-loop on SPE10" in earlier sections of this document, and in
§6's inherited notes, rests on three samples with a scatter nearly three
times the effect being claimed.

Power, at the observed sd of 7.73 pp:

| effect to detect | seeds needed (80% power) |
|---|---|
| 2.68 pp (the observed difference) | ~65 |
| 5 pp | ~19 |
| 7.7 pp (1 sd) | ~8 |

n=3 cannot resolve anything below roughly 11 pp. **Do not report the
SPE10 closed-vs-noassim comparison as a result until n is at least 8-10**
(see §16).

### There is substantial unclaimed headroom

noassim captures 42.33%, so **57.67% of the gap -- 90,434,046 NPV --
is left on the table**. This matters for study direction: this is *not* a
case where the prior is already good enough that history matching has
nothing left to win. A working assimilation has a lot of room. The
diagnostics in §14 say the current mechanism cannot reach it, but the
room is real.

## 14. How much information is actually in the observations?

All of §14 is offline analysis of already-saved output from
`closed_synth_t1_s1_e0` (no new simulations). Scripts were written to the
session scratchpad, not the repo. The metric throughout is **leave-one-out
R²** of the local-analysis gain: fit the gain on Ne-1 members, predict the
held-out member's parameters from its response. LOO R² > 0 means the
update generalises; ≤ 0 means it is worse than using the prior mean, i.e.
`noassim` is the R² = 0 baseline by construction.

### 14.1 A units bug silently discards every water-cut observation

`_drop_degenerate_response_columns` (`historymatch/esmda.py`) keeps
columns where `variance > 1e-8 * variance.max()`. `variance.max()` is
`WWIR:INJ1` in m³/day -- 9.543e7 at stage 4 -- so the threshold is **0.954
in absolute variance units**. Water cut is a dimensionless fraction in
[0,1], so its variance can never exceed 0.25. **It is mathematically
impossible for any WWCT column to survive whenever a rate observation is
present.**

These are not degenerate columns: `WWCT:PROD2@t1` has std 0.223 on a mean
of 0.154.

| stage | Nd raw | Nd kept | what survives |
|---|---|---|---|
| 0 | 27 | **3** | `WWIR:INJ1` only -- one well, three times |
| 1 | 27 | 5 | 3 WOPR + 2 WWIR |
| 2 | 27 | 10 | 8 WOPR + 2 WWIR |
| 3 | 27 | 9 | 7 WOPR + 2 WWIR |
| 4 | 27 | 11 | 8 WOPR + 3 WWIR |

**Stage 0 is degenerate on its own terms**: effective rank **1.09** --
essentially one independent number -- updating 1361 cells.

### 14.2 WWCT is also broken at the error-model level

Restoring WWCT does not help; it is actively catastrophic. LOO R² using
WWCT alone at stage 4: **-621.4** (vs -0.033 for WOPR alone).

`observation_error_variance` uses `cd = (0.05*|obs|)² + 1e-6*ens_var` -- a
*relative* error model. Water cut is a bounded fraction that legitimately
passes through zero, so when the truth has not broken through, 5% of ~0
is ~0:

| column | truth obs | ens std | implied meas. sd | sd / ens_sd |
|---|---|---|---|---|
| `WOPR:PROD1@t1` | 204.7 | 108.8 | 10.2 | 0.094 |
| `WWIR:INJ1@t0` | 3.50e4 | 9769 | 1750 | 0.179 |
| `WWCT:PROD1@t1` | 5.1e-13 | 0.046 | 4.6e-05 | **0.0010** |
| `WWCT:PROD2@t1` | -0.0 | 0.223 | 2.2e-04 | **0.0010** |

Rates get a sensible 9-36% of ensemble spread; several water-cut columns
get **one-thousandth** of it. ES-MDA is then told to believe a zero water
cut to a tolerance of 0.00005 and contorts the permeability field to
force it. The `1e-6*ens_var` floor is far too small to rescue this. Same
class as the old `cd = 1/ensemble_variance` pathology that function's own
docstring warns about. **The units bug in 14.1 has been accidentally
protecting the study from the error-model bug in 14.2.**

If WWCT is ever wanted back, `observation_error_variance` needs an
absolute floor for bounded fractions (e.g. `max(0.05*|obs|, 0.02)` for a
saturation), not a purely relative model.

### 14.3 The gain is built mostly from sampling noise

At Ne=50 the null-hypothesis noise floor for a sample correlation is
1/sqrt(49) = **0.143**. Measured over 4,083 cell-observation pairs:

- median |rho| = **0.121** -- *below* the noise floor
- observed variance / pure-noise variance = **1.97x** -- roughly half of
  what the gain sees is sampling noise
- 14.0% of pairs exceed 2 sd (vs 4.6% under pure noise), 4.2% exceed
  3 sd (vs 0.3%) -- so real signal exists, concentrated in ~10-15% of pairs

The update applies the gain to all 1361-3600 cells indiscriminately, so
the ~85% with no real correlation receive pure noise.

### 14.4 The information ceiling: effective rank saturates at ~7

Adding observations does not add information. Stage 4:

| observation set | Nd | effective rank |
|---|---|---|
| 3 times (current) | 11 | 5.77 |
| 5 times | 20 | 7.54 |
| 10 times | 37 | 7.20 |
| 20 times | 75 | 7.42 |
| rates + BHP | 17 | 7.09 |

**Seven-fold more data buys zero additional independent information** --
production curves are smooth and autocorrelated, so extra samples are
redundant, while every added column adds sampling noise. This explains
§6's "do not raise `max_observation_times`" warning mechanistically: it is
not that Ne cannot keep up, it is that there is no signal there to get.

Against those ~7 constraints, the prior log-PERMX ensemble has a
**participation ratio of 32.9 effective PCs**: first PC 6.24%, 7 PCs
33.59%, 20 PCs 68.96%. Roughly 7 constraints against a ~33-dimensional
uncertainty.

### 14.5 Every lever tested, and what it bought

Stage 4, LOO R², WWCT excluded unless stated:

| lever | result | verdict |
|---|---|---|
| current | -0.0696 | baseline |
| units-aware filter (WWCT restored) | -0.0696 | no change |
| drop `WWIR:INJ1` too (WOPR only) | **-0.0331** | best found, still negative |
| adaptive (sampling-error) localization | -0.0539 | consistent ~20-25% gain, insufficient |
| coarsen update 330 -> 6 DOF/group | -0.0575 | barely moves |
| more observation times (3 -> 20) | **-0.2978** | strictly worse |
| add BHP | -0.0734 | worse than rates alone |

**Ensemble size** (subsampled from the existing 50):

| Ne | noise floor | mean LOO R² |
|---|---|---|
| 15 | 0.267 | -0.6407 |
| 20 | 0.229 | -0.3693 |
| 25 | 0.204 | -0.2301 |
| 30 | 0.186 | -0.1484 |
| 40 | 0.160 | -0.0970 |
| 50 | 0.143 | -0.0683 |

Fits **-R² ∝ Ne^-1.86**. Extrapolated: Ne=200 → ~-0.005, Ne=400 →
~-0.0014. It approaches zero **from below** and does not cross. So raising
Ne alone is not a route to a net-positive update, and the Ne=200
experiment §6 has long listed as the outstanding test would most likely
cost 4x compute to confirm a null.

**Adaptive localization**, the one lever that helped everywhere, shrinks
each cross-covariance entry by how confidently its sample correlation
beats the noise floor: `alpha = rho²/(rho² + (1-rho²)²/(Ne-1))`
(Anderson-style sampling-error correction). ~10 lines in
`update_local_analysis_schedule`, no simulation cost. Worth having; not a
fix on its own.

### 14.6 Conclusion of the information analysis

With 4 producers + 1 injector and rate/water-cut data, the observations
carry ~7 independent numbers about a ~33-dimensional parameter
uncertainty, estimated at a noise floor (0.143) above the median real
signal (0.121). **No configuration tested reaches LOO R² > 0.** Since
`noassim` *is* the R² = 0 baseline, no amount of tuning the current
mechanism can make closed-loop reliably beat it. Two structural options
remain: raise the number of *independent* measurements (more wells or
genuinely different physics -- more sampling of the same wells is proven
not to work), or reduce the prior's effective dimension to match the ~7
available constraints (zone multipliers or a truncated KL/PC expansion,
i.e. §10's single-PERM direction taken much further). Note that 14.5's
coarsening test only coarsened the *update* while the ensemble retained
full 3600-cell variation, which is why it barely helped; coarsening the
*prior itself* leaves no fine-scale residual for the update to fail on,
and is a different (untested) experiment.

## 15. Two reproducibility bugs found 2026-08-20

Neither affects SPE10's numbers, both affect SPE1's -- recorded here
because the code is shared.

**15.1 Ensemble sampling is unseeded.** `deck.py`'s
`replace_single_value` calls `scipy.stats.truncnorm.rvs(a, b)` with no
`random_state` (lines 42 and 47), so **every call to `ensemble.create`
draws a fresh prior**. The `seed` field in `HistoryMatchConfig` feeds only
`_stage_rng` (ES-MDA's observation perturbations), not the ensemble.

- SPE10 is **unaffected**: its parameters are file-backed
  (`IncrementalArray`/`IncrementalValue`), hence deterministic. Verified by
  identical stage-0 `prior_std` (119.37) across seeds.
- SPE1 **is** affected -- see `CLRM_STUDY_SPE1.md`; no SPE1 closed-vs-noassim
  comparison run so far is properly controlled.

**15.2 A resume silently replaces E_0.** `clrm.py:463` re-creates
`initial_prior_study` into `stage_0` unconditionally, including on resume.
Combined with 15.1 this writes a *different* E_0 than the original run
used. Confirmed on `noassim_t1_e0` via mtimes -- `stage_0`'s decks and
`stage_2`'s decks share the timestamp 12:54:23, long after stage 0
completed at 11:56, and `posterior_2 != decks_2` as a result.

Fix direction: thread a seed through `ensemble.create` so prior draw and
assimilation noise vary independently, and skip the `initial_prior_study`
re-creation when `reassimilate_from_prior` is not set.

## 16. Abandoned: 8 seeds of the inbreeding-fixed configuration

**Killed 2026-08-20 before completing** (only `s1_e0` finished; `s2..s8`
were stopped mid-stage-0). Superseded by §17, which rebuilt the study from
scratch on the single-PERM parameterization. Retained only because the
power analysis below still describes what the *old* configuration would
have needed.

### Original note

Launched 2026-08-20 ~19:25: `closed_synth_t1_s{2..8}_e0`, seven seeds,
`n_parallel: 10` (7 x 10 = 70 workers against 72 cores, deliberately sized
to avoid oversubscription -- 7 x 24 would have been 2.3x oversubscribed and
~4.5 h instead of ~3 h). With the existing `s1_e0` this gives **n=8** of
the `reassimilate_from_prior` configuration.

Reference: one run alone takes **1h 48min** (234 ensemble evaluations
across 5 stages, ~20 s per evaluation at `n_parallel: 24`).

Purpose: §13 showed the closed-vs-noassim comparison is underpowered at
n=3. At sd 7.73 pp, n=8 gives SE ~2.7 pp, which resolves a ~7-8 pp
difference. It will **not** resolve the currently-observed 2.68 pp (that
needs n~65). The three defensible outcomes are: closed's mean clearly
below noassim's 42.33% (a real negative result), clearly above (the
interesting one), or within ~±5 pp (no detectable difference -- still far
stronger than the present n=1/n=3 position).

## 17. The v2 study: the first configuration where assimilation demonstrably works

Run 2026-08-20/21. **This is the section to read if you want a working
setup.** Everything before it documents a study whose assimilation was net
harmful; this one captures 59.76% of the available gap against `noassim`'s
51.03%, with all three seeds beating `noassim` and a seed spread five times
tighter than anything previously measured.

### 17.1 Results

`openloop` = 699,404,075, `perfect` = 815,831,800, **gap = 116,427,725
(16.65% of NPV)**. `perfect_v2` converged ("Minimum radius reached", 562 of
800 evaluations) and beats every other case, so unlike §8's v1 it is a
valid bound.

| case | NPV | vs openloop | captured |
|---|---|---|---|
| `openloop_v2` | 699,404,075 | -- | 0.00% |
| `noassim_v2` | 758,819,395 | +8.50% | 51.03% |
| `closed_v2_s3` | 767,058,320 | +9.67% | 58.11% |
| `closed_v2_s2` | 769,401,581 | +10.01% | 60.12% |
| `closed_v2_s1` | 770,496,846 | +10.16% | 61.06% |
| **closed mean** | **768,985,582** | **+9.95%** | **59.76%** |
| `perfect_v2` | 815,831,800 | +16.65% | 100% |

```
receding horizon      +59,415,320   51.03% of gap
assimilation on top   +10,166,187    8.73% of gap
still unclaimed       +46,846,218   40.24% of gap
```

Of the 57,012,405 left after `noassim`, assimilation captured **17.8%**.
The gain is **+10,166,187 +/- 1,014,176 (SE), t = 10.0** at n=3 -- where the
old configuration needed n~65 to resolve its (null) difference.

| | old study | v2 |
|---|---|---|
| seeds beating `noassim` | 1/8 | **3/3** |
| captured sd across seeds | 7.73 pp | **1.51 pp** |
| `cos(Kd, -e)` | -0.11 to -0.45 | **+0.24 to +0.34** (all 15 updates) |
| ensemble spread | inflating | **contracting** 0.630 -> 0.536 |

### 17.2 Configuration -- how to reproduce

Configs: `data/SPE10_CLRM/studies/configs/{openloop,noassim,perfect}_v2.json`
and `closed_v2_s{1,2,3}.json`. Built from `closed_t1_singleperm_s1.json`.

| setting | value | why |
|---|---|---|
| `updated_parameters` | `["$PERMXARR"]` | **3600 unknowns**, not 10,800 |
| `tied_parameters` | PERMY = 1.0x, PERMZ = 0.22x PERMX | PERMY is *exactly* PERMX in the data; PERMZ tied by the pool's own ratio |
| `inflation` | **1.0** | see 17.3 -- this is the single most important change |
| `inflation_decay` | **1.0** | **mandatory**; 1.05 silently regrows inflation stage by stage |
| `localization_radius` | **absent** | routes to `update_plsr_schedule` |
| `ncomponent` | **20** | measured; 20 ~= 49, both ~2x local analysis's `cos` |
| `reassimilate_from_prior` | **true** | `E_i = ESMDA(E_0)`, no cross-stage chaining |
| `scale_free_degenerate_filter` | **true** | otherwise every water-cut column is deleted (§14.1) |
| `min_error_fraction_of_spread` | **0.25** | floors the error bar; without it near-zero water cuts get 0.1% error bars (§14.2) |
| `max_observation_times` | **3** | 3 -> 20 measured *strictly worse* (§14.5) |
| `assimilate_from_stage` | **0** | not needed once the field produces from t=0 |
| producer BHP default | **150** | below the 170 bar initial pressure -- see 17.4 |
| injector BHP default | **300** | |
| `optimization.parameters.options.budget` | **102** | `(2n+1)*2` for n=25. NB the key is nested under `parameters`, not at the top of `optimization` |
| `truth_case_number` | **201** | in-family synthetic truth -- see 17.5 |
| `Ne` / `n_parallel` | 50 / 12 | 5 runs x 12 = 60 of 72 cores |

Run order: `openloop_v2`, then `noassim_v2` + `closed_v2_s{1,2,3}`
concurrently (~6 h wall), then `perfect_v2` **warm-started from the best
control vector any case found** (here `closed_v2_s1`, 770,496,846) -- per
§6's trap, starting it from openloop's basin has produced an invalid bound
twice.

### 17.3 What actually fixed it: `inflation_decay`

`stage_inflation = inflation * (inflation_decay ** stage_idx)`, and
`update_local_analysis_schedule` applies it **once per MDA sub-step**, i.e.
four times per stage. So `inflation_decay=1.05` makes inflation *grow* with
stage despite its name.

This exactly explains §12's `e0` run, which had `inflation=1.0` but
`inflation_decay=1.05`:

| stage | stage_inflation | applied^4 | measured `cos` |
|---|---|---|---|
| 0 | 1.000 | 1.000 | **+0.044** |
| 1 | 1.050 | 1.216 | -0.421 |
| 2 | 1.103 | 1.477 | -0.410 |
| 3 | 1.158 | 1.796 | -0.390 |
| 4 | 1.216 | 2.183 | -0.319 |

Stage 0 gets no inflation and is the one beneficial update in that whole
run; every later stage inflates and goes negative. A/B on the single-PERM
run with everything else held fixed:

| stage | `inflation` | `cos` | error |
|---|---|---|---|
| 2 | 1.05 | -0.113 | 67.9 -> 70.9 worse |
| 2 | **1.00** | **+0.205** | 67.9 -> **66.3** better |
| 3 | 1.05 | -0.029 | 78.1 -> 79.7 worse |
| 3 | **1.00** | **+0.276** | 78.1 -> **75.3** better |

**Setting `inflation=1.0` alone is not enough** -- `inflation_decay` must be
1.0 too.

Ranked by measured effect: (1) `inflation`/`inflation_decay` = 1.0,
(2) PLSR instead of localization (`cos` roughly doubles: +0.21 -> +0.39 at
stage 2), (3) the two data fixes.

### 17.4 Why producer BHP 150

Controls are **bottom-hole pressures**, and the initial reservoir pressure
is **170 bar** (`EQUIL`, datum 1700 m). Every earlier case set stage-0
producers to 211-220 bar, i.e. *above* reservoir pressure: no drawdown, no
flow. The field produced **no oil until ~2.0 years and no water until
~2.6**, while stage 0's checkpoint is at 1.60 y -- so stage 0 updated the
field against injection rate alone (effective rank **1.09**).

With producers at 150:

| | old | v2 |
|---|---|---|
| FOPR at 0.4 y | **0.0** | **2,486** |
| first water | 2.6 y | **0.80 y** (PROD3) |
| producers watering by stage 0 | 0 | 1 |
| by stage 1 | ~0 | 3 |

Note this works partly *because* the optimizer is weak: at 25 free
variables with budget 102 it moves only a few bar from `x0` at stage 0
(§17.6), so the default effectively sets the operating point.

### 17.5 The truth had to be regenerated

`truth_1_singleperm`'s truth (case 100) is **outside the prior family** on
two counts: `PERMZ/PERMX = 0.30` against the prior's tied 0.22, and
log-PERMX spread at **z = +2.73** relative to the pool. That is deliberate
-- `generate_singleperm_prior_t1.py` documents it as "an honest test of the
approximation" -- but it means the prior could not represent the truth
whatever it learned, a structural bias under every single-PERM result
before this one.

`data/SPE10_CLRM/generate_singleperm_synth_truth_t1.py` (new) writes an
in-family case 201: same `build_prior` recipe (its seed is per-case, so
rows 1-50 are untouched and 201 is a genuine held-out draw), same tie
applied. Verified **z(mean) +0.13, z(sd) +0.45, PERMZ/PERMX exactly
0.2200**.

```bash
PYTHONPATH=data/SPE10_CLRM .venv/bin/python \
    data/SPE10_CLRM/generate_singleperm_synth_truth_t1.py
```

### 17.6 Caveats -- do not drop these when quoting the numbers

**The +8.50% receding-horizon term is confounded by optimizer budget.**
`openloop` gets 102 evaluations for a 25-variable problem; the staged runs
get ~102 per stage, ~5x as many in total. `perfect` needed 562 evaluations
to converge, so 102 is genuinely tight at n=25. Stage 0 still terminates
"Budget exceeded" while stages 1-4 reach "Maximum iterations". Some of that
51.03% is optimizer budget, not control structure. `max_points` is also
still 26, i.e. a purely *linear* trust-region model at n=25; `2n+1 = 51`
would give a diagonal-quadratic one and has not been tried.

**40.24% of the gap (46,846,218) is still unclaimed.** The §14 diagnosis
stands: 3600 unknowns against ~7 effective independent observations is far
from the 2:1 ratio at which the toy VOI study (`examples/voi_toy`) works.

**n = 3.** The seed spread is small (1.51 pp) and t = 10.0, so this is not
the underpowered situation §13 describes -- but it is still three seeds.

### 17.7 `parameter_rmse_*` reports bias only -- read it with care

`clrm_result.json` shows RMSE *rising* in 13 of 15 v2 updates, which looks
like the same degradation as every earlier section. It is not.
`_parameter_rmse` (`clrm.py`) measures the error of the **ensemble mean**
-- pure bias. The `cos` diagnostic tracks **per-member** error, which is
bias *and* spread:

```
member_err^2 = bias^2 + spread^2
stage 4:  0.8556^2 = 0.6667^2 + 0.5362^2  ->  0.7320 = 0.7320
```

| stage | bias (reported) | spread | member error |
|---|---|---|---|
| prior | 0.6452 | 0.6303 | 0.9019 |
| 0 | 0.6549 up | **0.5739** down | **0.8708** better |
| 2 | 0.6738 up | **0.5458** down | **0.8671** better |
| 4 | 0.6667 up | **0.5362** down | **0.8556** better |

Spread contracts monotonically while bias wobbles slightly up -- textbook
Bayesian conditioning, since the posterior mean is not obliged to move
toward the truth on any single draw. **Per-member error improves at every
stage of every seed.** For the pre-v2 configurations the pessimistic
reading happened to be correct (`cos` was negative and member error rose
too), but the metric could never distinguish "the update is harmful" from
"the update is tightening the ensemble". Worth reporting spread alongside
bias.

## 18. Output constraints: capping vs demanding, and a path-constraint trap

Framework: Barros-style CLRM under the shrinking-horizon analysis (see the
attached SMPC note). Two facts from it drive the design.

**The classification (its Fig. 10).** Ask of every constraint: *does the
minimum-throughput action satisfy it?*

- **Capping** (handling capacity, pressure, max contaminant fraction) --
  yes. A backup policy exists, Assumption A4 holds, and recursive
  feasibility is restored unconditionally (its Theorem 25) at zero cost.
- **Demanding** (minimum recovery, contractual delivery) -- no. The
  conservative action is precisely what violates them. Requires Repair 2:
  CVaR tightening with a margin schedule.

**A backup exists inside the existing input box, verified.** All wells at
250 bar -- producers at their `ub`, injector at its `lb` -- gives zero
pressure gradient and therefore `FOPR = FWPR = FWPT = 0` exactly (checked
by direct simulation). Per well it is cheaper still: choke that one
producer.

### 18.1 The trap: a whole-horizon `max` has no backup

`timestep: "all"` takes the max over the **entire** horizon, re-evaluated at
every stage. But the controls covering the elapsed part are frozen, so a
member whose *predicted* history breaches the limit makes the stage
infeasible with no action available to fix it. **A4 fails and Theorem 25
does not apply**, despite the constraint looking like a capping one.

This fired in the study. `closed_v2c_s1` stage 3 terminated "Infeasible
stationary point (restoration failed)" -- the only such event in the arm.
Measured at that stage, for `WWCT:PROD2 <= 0.90` with controls frozen for
`t <= 4.80 y`:

| | value |
|---|---|
| truth's **realised** max over the frozen window | **0.243** |
| ensemble members predicting `> 0.90` for that same measured period | **6 / 50 (12%)** |
| chance constraint's allowance | 10% |

So the feasible set was genuinely empty (Proposition 24), **not** an
optimizer weakness -- but it was emptied by six members mis-predicting a
period that had already been *measured*, and mis-predicting it by a factor
of nearly four. That is not uncertainty to guard against; it is error the
assimilation should be correcting.

The same reasoning applies to cumulative constraints (`FWPT`, `FOPT`): once
breached, no future action lowers a cumulative either.

| constraint form | can a future action fix a breach? |
|---|---|
| instantaneous, `t >= T_p` | yes |
| max over the **remaining** horizon | yes |
| max over the **whole** horizon | **no** |
| cumulative | **no** |

### 18.2 The fix: `timestep: "remaining"`

Added to `_pick_timestep`. Evaluates `max` over `t >= from_year` only, with
`from_year` written per stage by `petlab.clrm` (never by hand). This
restores a genuine backup for the forward part, so Theorem 25 applies
again.

The elapsed half is not discarded: `clrm` records
`StageDiagnostics.realised_constraint_violation`, measured against the
**truth's own data** rather than the ensemble's guess at it. A real breach
in the realised past is a fact to report -- you cannot optimise the past --
and it is now visible instead of being folded into a constraint the
optimizer then cannot satisfy.

### 18.3 Results with per-well capping (whole-horizon form)

`WWCT:PRODn <= 0.90` per producer, 90% chance constraint, `timestep: all`.

| | unconstrained | per-well capped | cost of caps |
|---|---|---|---|
| `openloop` | 699,404,075 | 689,197,593 | -10,206,482 |
| `noassim` | 758,819,395 | 704,891,340 | **-53,928,055** |
| closed mean | 768,985,582 | 747,840,007 | -21,145,575 |

| | receding horizon | **assimilation** |
|---|---|---|
| unconstrained | +59,415,320 (+8.50%) | +10,166,187 (**+1.34%**), t=10.0 |
| **capped** | +15,693,747 (+2.28%) | **+42,948,667 (+6.09%)**, t=202 |

**Assimilation is worth 4.2x more under constraints**, 3/3 seeds, seed sd
367,388. The mechanism is in the cost column: the caps cost `noassim`
**53.9M** but closed-loop only **21.1M**. `noassim` must defend against its
unchanged prior's belief about which wells are wet and chokes
conservatively and permanently; closed-loop learns which wells are actually
wet and stops paying for the ones that are not.

This is the regime where information has value: **the constraint makes the
decision depend on the parameter.** Unconstrained, the optimal plan is
similar whatever the reservoir turns out to be -- which is exactly why the
toy VOI study (`examples/voi_toy`) measured a near-zero prize there.

Illustrative of the same point: capped `openloop` shut **PROD2 completely**
(250 bar, the backup) taking its water cut 0.674 -> 0.000. PROD2 is the
well the ensemble wrongly believes is wet (P90 max water cut 0.952 against
a truth of 0.557), so the constraint forced a real sacrifice on a
well that was actually fine.

**Caveat: these runs used the whole-horizon form**, i.e. the constraint
that can become unsatisfiable for reasons unrelated to the decision. The
comparison between arms is internally fair -- `noassim` faced the same
constraint -- but it is not a clean capping case and should be re-run under
`timestep: "remaining"` before being quoted as one.

### 18.4 CVaR (Repair 2), implemented

For the demanding arm, where no backup exists. `robustness: {"type":
"cvar", "value": 90}` implements Definition 26 exactly (the inner
minimisation is piecewise linear with kinks only at sample values, so a scan
over them is exact; verified against direct tail means to 4 dp, and
`CVaR >= VaR` throughout).

`CLRMConfig.cvar_sigma_bar` switches on Theorem 28's margin schedule
`gamma_p = (L_c/eps)(P-p) sigma_bar`, decaying to exactly zero at the final
stage. `L_c` is **measured**, not assumed -- `estimate_constraint_lipschitz`
takes `max_ij |c_i - c_j| / ||w_i - w_j||` over the ensemble (recovers a
known Lipschitz constant to 0.07% on a synthetic check). On SPE10 the
constraints are very flat in the parameter (`L_c` = 0.004-0.020), so the
margin costs only 0.008-0.040 of water cut.

Two limitations, both recorded rather than hidden: the jump cap is
*assumed*, not enforced (Definition 13's damping is unimplemented), so the
observed `sigma_p` is stored per stage as
`StageDiagnostics.assimilation_displacement` -- if it exceeds
`cvar_sigma_bar`, Theorem 28's conclusion does not apply to that stage. And
the margin costs one ensemble evaluation per stage, since `L_c` needs the
constraint's ensemble outputs before the optimizer sees the constraint.

#### Why CVaR rather than VaR -- the plain argument

**VaR asks a counting question; CVaR asks a severity question.**
`percentile 10` asks "is the 10th-worst member above target?" and looks at
nothing beyond the cutoff. CVaR asks "is the *average of the worst 10%*
above target?" On the real stage-0 ensemble (50 members, end-of-horizon
FOPT): VaR = 2,174,021 against CVaR = 2,108,383, so CVaR is 65,638 more
pessimistic -- it counts how bad the tail is, not just how many are in it.

**That extra conservatism is not the reason to switch.** This is. Take one
member and make it steadily worse:

| member moved to | VaR | CVaR | VaR moved | CVaR moved |
|---|---|---|---|---|
| 2,170,523 | 2,174,021 | 2,108,383 | -- | -- |
| 2,120,523 | 2,172,570 | 2,098,383 | -1,450 | -10,000 |
| 2,070,523 | 2,172,570 | 2,088,383 | **0** | -10,000 |
| 1,970,523 | 2,172,570 | 2,068,383 | **0** | -20,000 |
| 1,770,523 | 2,172,570 | 2,028,383 | **0** | -40,000 |

**VaR stops responding entirely.** That member deteriorates by 400,000 and
VaR does not move a unit, because it is already past the cutoff and VaR only
records which side of the line a member is on. Then, when the ordering
flips, it jumps in one step. CVaR moves proportionally every time.

**We hit that cliff.** In the capping arm at stage 3: seed 1 had 6/50
members breaching (INFEASIBLE), seeds 2 and 3 had 2/50 (fine), against an
allowance of 5/50. One member decided whether the problem had a solution
(§18.5).

For a *capping* constraint that is survivable -- a backup exists, choke the
well. For a **demanding** constraint there is no backup, so an emptied
feasible set leaves nothing to fall back on.

**And the decisive point: you can insure against CVaR, you cannot insure
against VaR.** Because CVaR moves proportionally, a bounded ensemble
movement produces a bounded change in it -- Lemma 27's
`|CVaR^mu - CVaR^nu| <= (L_c/eps) W1(mu, nu)`. That bound is exactly what
lets Theorem 28 set aside a margin today covering all the learning still to
come. No such bound exists for VaR: it can jump by an arbitrary amount from
an arbitrarily small movement, which is precisely how Proposition 24's
counterexample is built (members placed infinitesimally close to the
threshold). **There is no margin that protects against a statistic which
jumps discontinuously**, so Repair 2 does not work on VaR at all.

CVaR is therefore not preferred for being more conservative. It is
preferred for being the only one that can be pre-paid for.

### 18.5 Figures, and what the seed comparison shows

All in `docs/figures/`, generated by
`examples/optimization/spe10/plot_v2_production.py` (production, per-well
fans; takes an arm argument, `""` or `"c"`),
`plot_v2_npv_controls.py` (NPV and controls) and `plot_perm_maps.py`.
Constraint lines are **read from the arm's own config**, never retyped, so
they always show the constraint that actually ran.

| figure | content |
|---|---|
| `{v2,v2c}_realised_production.png` | field rates/cuts/cumulatives, all 6 cases |
| `{v2,v2c}_per_well.png` | per-well water cut + oil rate, all cases |
| `{v2,v2c}_ensemble_fan_s{1,2,3}.png` | field-level ensemble spread per stage |
| `{v2,v2c}_wellfan_{WWPR,WWCT,WOPR}_s{1,2,3}.png` | per-well spread, 4 wells x 5 stages |
| `{v2,v2c}_npv_vs_time.png` | cumulative discounted NPV on the truth + accrual rate |
| `{v2,v2c}_npv_vs_iteration.png` | optimizer trace, evaluations concatenated across stages |
| `{v2,v2c}_controls.png` | applied BHP per well, stepped over the horizon |
| `v2_perm_maps.png` | truth / prior mean / posterior mean / improvement map |

**The infeasibility is one seed, one stage, and one ensemble member wide.**
Members already breaching 0.90 in the frozen window (`t <= 4.80 y`) at
stage 3, against a 10% allowance (= 5 of 50):

| run | PROD1 | PROD2 | PROD3 | PROD4 | outcome |
|---|---|---|---|---|---|
| `closed_v2c_s1` | 0/50 | **6/50** | 0/50 | 0/50 | **infeasible** |
| `closed_v2c_s2` | 0/50 | 2/50 | 0/50 | 0/50 | converged |
| `closed_v2c_s3` | 0/50 | 2/50 | 1/50 | 0/50 | converged |

Seed 1 crossed the threshold by **a single member**. Seeds differ only in
ES-MDA's observation-perturbation draw, so which side of the knife-edge a
run lands on is essentially the RNG -- and s2/s3 did not converge *safely*,
they converged at 2 of an allowed 5. Under the whole-horizon form the whole
arm sat in the hazard zone. All three *unconstrained* seeds converged
cleanly, consistent with Lemma 16: with input constraints only, recursive
feasibility is unconditional.

**Reading the control plot (`v2c_controls.png`).** The 170 bar initial
reservoir pressure is marked: a producer above that line is shut in by
pressure, not by choice. Every case parks **PROD2 at its 250 bar upper
bound** for the first stage and again from ~4.8 y -- that is the backup
policy being used, and PROD2 is the well the ensemble wrongly believes is
wet (P90 max water cut 0.952 against a truth of 0.557). `perfect` (green)
does the opposite, dropping PROD2 to its **50 bar lower bound** between 1.6
and 4.8 y, because it knows the well never floods. That single well is
most of the difference between the arms.

**Reading the optimizer trace (`v2c_npv_vs_iteration.png`).** Note the
counts are *accepted* trust-region records, not simulator calls -- 21-75
here against `n_evaluations` of 36-97 per stage, exactly the discrepancy
`StageDiagnostics.termination_status` warns about. `closed_v2c_s1`'s trace
stops at 62 while the others reach 74-75: that is the stage-3 infeasibility
ending its search early, visible directly in the trace.

**Reading the NPV trajectory (`v2c_npv_vs_time.png`).** The accrual-rate
panel shows all cases are *negative* for the first ~1.4 y -- injection is
being paid for before any production starts -- then spike together at 1.8 y.
`noassim` (blue) is visibly the lowest earner from 2 y onward and only
catches up with a late bump at 6.5 y, which is the conservative
choke-and-recover strategy that costs it 53.9M under the caps.

### 18.6 The demanding arm: a constraint that *improved* NPV by 5.3%

`FOPT >= 2.30e6`, 90% chance constraint (`percentile 90` on a
`minimum: True` spec, i.e. the pessimistic P10 of FOPT), no CVaR, no
margin. Run to reproduce the Proposition 24 failure deliberately.

**It did not fail. It did something more interesting.**

| case | unconstrained | capped | **demanding** |
|---|---|---|---|
| `openloop` | 699,404,075 | 689,197,593 | **625,583,269** |
| `noassim` | 758,819,395 | 704,891,340 | **800,329,774** |
| closed s1 | 770,496,846 | 747,549,490 | **810,751,057** |
| closed s2 | 769,401,581 | 747,717,546 | **810,634,672** |
| closed s3 | 767,058,320 | 748,252,985 | **808,525,867** |
| `perfect` | 815,831,800 | 816,645,948 | -- |

Adding a constraint raised closed-loop NPV by **+5.33%** (769.0M -> 810.0M)
and `noassim` by **+5.47%**, to within 0.7% of the `perfect` bound. **A
constraint cannot improve a true optimum** -- it can only shrink the
feasible set. So the unconstrained runs were substantially sub-optimal, and
the demanding constraint pulled the optimizer out of a poor local basin by
forcing it toward high-oil solutions.

Zero infeasibility events across all five runs.

**This is the third independent sign that the optimizer, not the
assimilation, is the binding constraint on this study:**

1. every stage-0 solve terminates `"Budget exceeded"` at ~57 evaluations
   and moves only 3.5-4 bar from `x0` (§17.6);
2. `perfect_v2c` (816.6M) beat `perfect_v2` (815.8M) from a *worse* warm
   start (§17.1 caveat);
3. a demanding constraint buys 5.3% by accident.

Add §6's own record -- optimising directly on the truth from three starts
gave 6.15 / 7.05 / 7.58e8, a 23% spread -- and the picture is a solver that
is path-dependent rather than converged. `max_points = 26` for `n = 25`
controls means the trust-region model is **linear only**; a
diagonal-quadratic model needs `2n+1 = 51` and a full quadratic `351`.

**Consequences that propagate backwards.** Every captured fraction in §17
divides by `perfect_v2 - openloop_v2`. Both ends are now suspect: the bound
has already been beaten once, and three ordinary closed runs reach 810M. So
**those captured fractions are over-estimates** and should be re-derived
once the optimizer is settled.

**Proposition 31 in the wild.** The constraint is satisfied *on the
ensemble* but missed *on the truth* by all three closed seeds:

| case | realised FOPT | vs target |
|---|---|---|
| `openloop_v2d` | 2,453,627 | +6.7% MET |
| `noassim_v2d` | 2,388,567 | +3.9% MET |
| `closed_v2d_s1` | 2,296,218 | **-0.2% missed** |
| `closed_v2d_s2` | 2,264,151 | **-1.6% missed** |
| `closed_v2d_s3` | 2,260,067 | **-1.7% missed** |

A 90% chance constraint over the ensemble does not deliver 90% on the true
system; it delivers `c(truth) <= L_c * rho_p^eps`. The arms that move the
ensemble (closed) land just under; the ones that do not (openloop,
noassim) overshoot and clear it.

Assimilation is worth **+1.20%** here (3/3 seeds) -- close to the
unconstrained +1.34%, far below the capped +6.09%.

### 18.7 VaR measured on the v3 demanding arm: the tail degrades while VaR reports nothing

Status: **VaR only.** The v3 demanding arm (`v3d`) runs
`robustness: {"type": "percentile", "value": 90}` on `FOPT >= 2.30e6`.
No CVaR-constrained run has been executed yet; everything below is either a
measurement of the VaR runs or an *offline* re-reading of their saved
ensembles through `conditional_value_at_risk`.

#### The outcome

| run | NPV | realised FOPT | target 2.30e6 |
|---|---|---|---|
| `openloop_v3d` | 649,518,900 | 2,436,257 | met, +136,257 |
| `noassim_v3d` | 792,876,954 | 2,381,016 | met, +81,016 |
| `closed_v3d_s1` | **811,975,196** | 2,261,727 | **missed, -38,273** |

The arm with the best NPV is the one that went infeasible on the truth. That
is the mechanism, not bad luck: the optimiser converts constraint slack into
NPV, and VaR is the measure that tells it how much slack it may take.

#### The within-run diagnostic (does not depend on n=1)

Per stage of `closed_v3d_s1`, with CVaR computed offline on the same saved
ensembles:

| stage | P10 (VaR) | slack vs target | CVaR shortfall | worst member |
|---|---|---|---|---|
| 0 | 2,300,008 | **8** | 60,825 | 2,197,035 |
| 1 | 2,322,384 | 22,384 | 69,493 | 2,149,559 |
| 2 | 2,300,000 | **0** | 109,113 | 2,145,675 |
| 3 | 2,300,746 | **746** | 125,051 | 2,091,481 |
| 4 | 2,300,000 | **0** | 61,469 | 2,167,292 |

Read stages 0 -> 3: VaR slack stays pinned at ~0 while the CVaR shortfall
**doubles** (60,825 -> 125,051) and the worst member falls by 106k. VaR
registers no change across a window in which the tail gets materially worse.
That is the blindness, measured inside a single run, and it is the honest
form of the argument -- it needs no appeal to the realised truth.

Where the truth landed in each run's final ensemble:

| run | truth's percentile |
|---|---|
| `openloop_v3d` | P28 |
| `noassim_v3d` | P26 |
| `closed_v3d_s1` | **P6** |

#### Caveat -- state this whenever the result is quoted

VaR did what it promises. It guarantees 90%; this truth realised inside the
10%. **At n=1 that cannot be called a failure of VaR's stated contract**, and
it must not be written up as one. The defensible claim is the narrower one
above: VaR fixes where the quantile sits and says nothing about the mass
beyond it, so the optimiser is free to deepen the tail at no cost in the
reported constraint value. The missed truth is an illustration of that
freedom being exercised, not evidence that the 90% guarantee was violated.

#### What a CVaR run would need

- `sigma_p` is now recorded per stage: [26.13, 26.97, 26.26, 31.40, 26.43],
  so `sigma_bar = 31.40` for the Theorem-28 margin schedule.
- Realised shortfall 38,273 (1.66% of target); the VaR->CVaR gap at the final
  stage is 61,469 (2.67%).
- So CVaR at the *same* nominal 2.3e6 target already demands ~1.6x the
  observed miss, before any explicit margin. There is headroom -- but this is
  an indication, not a proof: a CVaR-constrained optimiser re-optimises and
  will park on the CVaR boundary, producing a different ensemble than the one
  measured here.

Reproduce with `scripts/` or inline: read `stage_*/ensemble/results/summary/*/FOPT.npy`,
take the last entry per member, and compare `np.percentile(f, 10)` against
`-conditional_value_at_risk(-f, 90)`.

### 18.8 CVaR demanding arm launched (v3e) -- results pending

Status: **launched, not yet complete.** Three configs
`closed_v3e_s{1,2,3}.json`, built from `closed_v3d_s{1,2,3}.json` with the
FOPT constraint's `robustness` changed from `{"type": "percentile", "value":
90}` to `{"type": "cvar", "value": 90}`, plus `cvar_sigma_bar` set at the
top level of the config.

`sigma_bar = 31.40`: the maximum `assimilation_displacement` observed across
`closed_v3d_s1` and `closed_v3d_s2` (the two seeds finished at the time of
writing). Chosen as a conservative empirical anchor -- the largest per-stage
ensemble jump actually seen on this exact arm -- rather than a theoretical
bound, since no such bound has been derived for this problem. `perfect_v3e`
uses the same target and `sigma_bar`, seeded from the best feasible run
across all four demanding-adjacent candidates once the CVaR seeds finish
(`seed_perfect.py`, `ARMS["e"] = "demanding (CVaR)"`).

Everything else -- `maxIter=200`, `budget=450`, `max_points=51`, x0, prior,
truth (case 201) -- is identical to `v3d`, so the comparison isolates the
robustness measure.

Expected result, per Sec. 18.4's argument: CVaR should demand more of the
optimizer for the same nominal target (§18.7 measured the VaR->CVaR gap at
61,469, about 1.6x the shortfall `v3d_s1` actually missed by), so NPV should
be lower than `v3d`'s but the realised truth should clear the constraint on
every seed, not just the ones that happened to land inside VaR's unmodelled
tail.

### 18.9 v3e finished: `sigma_bar=31.4` broke the optimizer, not just the objective

Status: **complete, and the margin was too large to be searchable, not just
expensive.**

| run | NPV | realised FOPT | vs 2.3e6 target |
|---|---|---|---|
| `openloop_v3e` | 635,825,934 | 2,498,674 (met) | +198,674 |
| `noassim_v3e` | 629,704,588 | met | -- |
| `closed_v3e_s1` | 629,477,834 | met | -- |
| `closed_v3e_s2` | 629,817,740 | met | -- |
| `closed_v3e_s3` | 629,167,825 | met | -- |

All five cluster within 1M of each other -- `closed` shows **no advantage**
over `noassim`, which itself shows almost none over `openloop`. Checked
directly why: at `sigma_bar=31.4` (the single largest `assimilation_displacement`
ever observed, used as a worst-case anchor -- see 18.8), the stage-0 margin
came out to ~13.97M barrels against a 2.3M target and a ~3M physically
achievable ceiling. That's not merely expensive, it's **unreachable by any
policy**. `closed_v3e_s1`'s optimizer reported `"Infeasible stationary point
(restoration failed)"` on 4 of 5 stages, using under 20% of its evaluation
budget each time before giving up -- it wasn't searching for the best NPV,
it was failing to find *any* feasible point and quitting early.

**`noassim_v3e` had it worse, and for a different reason.** Its recorded
`assimilation_displacement` is **0.0 at every stage** (it never assimilates,
by definition) -- yet its recorded margin matches `closed`'s almost exactly
(`13,965,164` at stage 0 for both). The margin formula only counts how many
stages are left, not whether those stages will actually assimilate, so
`noassim` was charged the same multi-million-barrel cushion as `closed` for
a risk that could never materialize. This is the same bug independently
found and diagnosed at full statistical power (n=100 truths, not n=1-3) on
the toy-model study -- see `docs/CLRM_STUDY_TOY.md` §5.3, which measured it
directly: the non-assimilating baseline failed 61.5% of its stages before a
fix, dropping to 11% (matching its true structural baseline) after.

Two separate fixes follow from this, addressed independently in §18.10.

### 18.10 v3f: both fixes applied, clean separation recovered

Status: **complete.** Two changes, addressing the two distinct problems in
§18.9:

1. **`cvar_sigma_bar`: 31.4 -> 0.5.** Back-calculated to keep the resulting
   margin inside the ensemble's achievable range rather than measured as a
   literal worst-case displacement (the same pragmatic calibration used on
   the toy model's `SIGMA_BAR`). Verified on `closed_v3f_s1` alone before
   committing further compute: stage-0 margin dropped to `222,375`
   (`L_c=1.112e4`, `remaining=4`, `eps=0.10`), and every one of its 5 stages
   converged legitimately (`"Minimum radius reached"` / `"Budget exceeded"`)
   -- no more restoration failures.

2. **Margin gated on `historymatching.assimilate`.** Ported directly from
   the toy-model fix (`docs/CLRM_STUDY_TOY.md` §5.3):
   `src/petlab/clrm.py`'s `_apply_cvar_margins` call now additionally
   requires `prior_config.historymatching.assimilate`, so a `noassim` run
   gets `margin={}` at every stage regardless of `cvar_sigma_bar`. Verified
   directly on the finished `noassim_v3f`: `margin={}` and
   `assimilation_displacement=0.0` at all 5 stages, every stage converging
   legitimately. Checked against the test suite before running further
   compute: 60/61 pass, the one failure (`test_run.py::SimulationTest::test_run`)
   confirmed pre-existing and unrelated (it doesn't import `clrm.py`).

**Full result, all five runs now meeting the target:**

| run | NPV | realised FOPT | vs 2.3e6 target |
|---|---|---|---|
| `openloop_v3f` | 635,825,934 | 2,498,674 | met, +198,674 |
| `noassim_v3f` | **788,033,941** | 2,485,210 | met, +185,210 |
| `closed_v3f_s1` | 853,013,862 | 2,437,608 | met, +137,608 |
| `closed_v3f_s2` | 842,239,790 | 2,507,227 | met, +207,227 |
| `closed_v3f_s3` | 851,282,415 | 2,423,948 | met, +123,948 |

**The `noassim` jump is the fix working, not noise: 629.7M (`v3e`, bug) ->
788.0M (`v3f`, fixed).** Under `v3e` it was crushed to nearly `openloop`'s
level by a margin it should never have paid; with the gate in place it
separates cleanly below `closed` and well above `openloop` -- the correct
structure/assimilation decomposition, restored. All three `closed` seeds
now cluster consistently around 842-853M, a real signal rather than the
noisy pile-up `v3e` produced. All five `v3f` runs clear the target with real
margin -- including, by construction, the CVaR counterpart of
`closed_v3d_s1`, the VaR run that actually missed FOPT by -38,273 (§18.7);
CVaR's whole purpose is to make that kind of unmodelled-tail miss the
exception.

`openloop_v3f`'s NPV is unchanged from `openloop_v3e` (635,825,934 both),
exactly as expected: `openloop` always has `n_stages=1`, so `remaining=0`
and margin is structurally zero regardless of `sigma_bar` -- neither fix
could have changed it, and it didn't.

## 19. The v3 generation: removing the optimizer-budget confound, and where the study now stands

§17.6 flagged that `v2`'s headline numbers were confounded: `openloop` gets
102 evaluations for 25 controls, the staged runs get ~5x that in total, and
`max_points=26` means every trust-region model is linear-only at n=25. `v3`
is `v2` with that confound removed and nothing else changed
(`maxIter` 15→200, `budget` 102→450, `max_points` 26→51 -- a
diagonal-quadratic model). `v3c`/`v3d`/`v3e`/`v3f` are all built on `v3`,
not `v2` -- confirmed by diffing configs -- so the entire demanding-arm
story in §18.6-18.10 already carries the corrected budget; only the
unconstrained/capped comparison below is new analysis.

`v3c` also carries §18.2's `timestep: "remaining"` fix, so unlike `v2c` it
never hits the *genuine empty-feasible-set* failure mode of §18.1.

**Correction (2026-08-27, found while building paper figures):** that is not
the same as saying `v3c` has no caveats. `closed_v3c_s1`/`s2` both terminate
stage 3 with `"Infeasible stationary point (restoration failed)"`, and `s3`
terminates it with `"Maximum iterations"` -- the trust-region solver
genuinely struggles at that stage on every seed. Checking
`StageDiagnostics.realised_constraint_violation` directly (not just the
termination string) shows it is exactly `0.0` for every well, every stage,
every seed -- the point each run actually lands on and applies never
breaches the cap on the realised truth. So `timestep: "remaining"` did fix
the *provably-empty-feasible-set* failure (§18.1's mechanism, confirmed by
counting ensemble breaches against the allowance), but the chance
constraint is still tight enough at stage 3 that the solver has trouble
converging cleanly even when a feasible point exists. Same check applied to
`closed_v3f_s3`: it hits the identical `"Infeasible stationary point"`
status at stage 2, which §18.10 did not catch (that section verified
`s1` only) -- the NPV/realised-FOPT numbers already reported for `v3f` are
still correct (computed from the truth trajectory directly, not from this
field), but "every stage converged legitimately" was only ever demonstrated
for one of its three seeds.

### 19.1 Numbers, read directly from `clrm_result.json`

**Unconstrained.** `openloop_v3` = 721,679,414, `perfect_v3` = 822,210,005,
gap = 100,530,591.

| case | NPV | vs openloop | captured |
|---|---|---|---|
| `openloop_v3` | 721,679,414 | -- | -- |
| `noassim_v3` | 769,835,431 | +6.67% | 47.90% |
| `closed_v3_s1` | 785,163,801 | +8.79% | 63.15% |
| `closed_v3_s2` | 790,948,278 | +9.60% | 68.90% |
| `closed_v3_s3` | 785,429,400 | +8.83% | 63.41% |
| **closed mean** | **787,180,493** | **+9.07%** | **65.15%** (sd 3.25 pp) |
| `perfect_v3` | 822,210,005 | +13.93% | 100% |

**Per-well capped (`WWCT:PRODn <= 0.90`, `timestep: remaining`).**
`openloop_v3c` = 738,429,368, `perfect_v3c` = 823,021,690, gap = 84,592,322.

| case | NPV | vs openloop | captured |
|---|---|---|---|
| `openloop_v3c` | 738,429,368 | -- | -- |
| `noassim_v3c` | 769,944,899 | +4.27% | 37.26% |
| `closed_v3c_s1` | 812,401,142 | +10.02% | 87.45% |
| `closed_v3c_s2` | 803,518,844 | +8.82% | 76.94% |
| `closed_v3c_s3` | 803,575,905 | +8.83% | 77.01% |
| **closed mean** | **806,498,630** | **+9.22%** | **80.47%** (sd 6.05 pp) |
| `perfect_v3c` | 823,021,690 | +11.46% | 100% |

Both generations' captured-fraction split (noassim share vs. the additional
share assimilation adds) are in `docs/figures/captured_fraction_v2_vs_v3.png`
(generated by `examples/optimization/spe10/plot_captured_fraction.py`,
reading `final_truth_objective` directly rather than retyping the tables
above):

```
                    noassim   closed   assimilation adds
v2  unconstrained    51.03%   59.76%    +8.73 pp
v3  unconstrained    47.90%   65.15%   +17.25 pp
v2c capped           12.31%   46.01%   +33.70 pp
v3c capped           37.26%   80.47%   +43.21 pp
```

(This is a different cut than §18.3's cost-accounting table -- that one
holds the *unconstrained* gap fixed and reports absolute-NPV deltas; this
one normalises each arm by its *own* perfect-vs-openloop gap, so `v2c` and
`v3c`'s "100%" is a smaller, cap-shrunk prize, not the unconstrained one.
Both are legitimate; neither replaces the other.)

### 19.2 What the bigger budget changed, and what it didn't

**The bigger budget raises every number, structure and assimilation alike.**
Closed-loop's captured fraction rises in both regimes (unconstrained 59.76%
→ 65.15%; capped 46.01% → 80.47%), confirming §17.6's caveat was real: part
of `v2`'s headline gain was the optimizer running out of budget, not a
property of the control or information structure. `noassim`'s capture
*drops* slightly unconstrained (51.03% → 47.90%) but rises sharply capped
(12.31% → 37.26%) -- the extra budget helps `noassim` find a better
conservative choke policy under the constraint specifically, where `v2c`'s
tight budget left more on the table for everyone.

**Capping still makes assimilation worth several times more, now on a clean
config.** The assimilation increment (closed mean − noassim, as a share of
gap) is 2.5x larger capped than unconstrained in the `v3` generation
(43.21 vs 17.25 pp) -- smaller than `v2`'s crude 3.86x, because `v3`'s
better-optimized `noassim` closes some of the gap that assimilation used to
fill by default, but the direction and the mechanism (§18.3: `noassim` must
defend against its unchanged prior's belief about which wells are wet;
closed-loop learns which ones actually are, and stops paying to choke the
rest) are unchanged and now free of the whole-horizon-trap caveat that
qualified every `v2c` number.

**The demanding arm's fix (§18.9-18.10) already lives in this generation.**
`v3d`→`v3e`→`v3f` is the margin-formula bug hunt and fix, all run at `v3`'s
budget. `v3f` is the current best evidence for the full pipeline working as
designed: closed beats noassim beats openloop (853.0M / 842.2M / 851.3M vs
788.0M vs 635.8M), and all three closed seeds meet the FOPT target on the
*realised truth*, not just the ensemble -- the failure mode §18.7 measured
directly (VaR meeting its ensemble contract while the tail, and the truth,
degrade underneath it) does not recur under CVaR at the recalibrated
`sigma_bar=0.5`. See `docs/figures/v3_fopt_endpoint_s1.png` (new, this
section) for the box-and-whisker view across all four `v3`-generation
regimes side by side: unconstrained and capped straddle the target with the
realised truth sitting inside the ensemble box; VaR's ensemble box also
straddles the target while its realised truth sits *below* it; CVaR's whole
box sits clear above the target by construction.

### 19.3 Outstanding

- **`perfect_v3f` has never been run.** There is no perfect-information
  bound for the CVaR-fixed demanding arm, so §19.1's captured-fraction
  treatment cannot be extended to it -- only the raw NPVs in §18.10 are
  available. Same warm-start discipline as everywhere else in this doc
  applies: start it from the best control vector found so far
  (`closed_v3f_s1`, 853,013,862), not from `openloop_v3f`.
- **n=3 throughout §19.1.** The `v3`/`v3c` seed spreads (3.25 pp / 6.05 pp)
  are tighter than the old pre-§17 configuration's 7.73 pp but wider than
  `v2`'s own 1.51 pp -- plausibly because the bigger budget lets seeds
  diverge into different local optima rather than all stalling at a similar
  budget-limited point. Not enough seeds yet to say whether that's a real
  effect or n=3 noise.
- **The §14 information ceiling (effective rank ≈ 7 against ~33 uncertain
  PCA directions) has not been revisited under `v3`.** Nothing in this
  section changes the observation-side diagnosis; the optimizer-budget fix
  and the information-content fix are independent levers, and only the
  first has been pulled here.

## 20. Paper figures

`v3` generation only, `v3e` excluded (superseded by `v3f`) -- the scope this
document now uses throughout. All in `docs/figures/`.

| file | what it shows | script |
|---|---|---|
| `paper_npv.png` | NPV of all 5 cases (openloop/noassim/closed s1-3), one panel per scenario; hatched red bars flag a run whose *realised* outcome breaches its constraint (`realised_constraint_violation > 0` for capping, realised final FOPT below target for the demanding arms) | `plot_paper_figures.py` |
| `paper_structure_vs_assimilation.png` | decomposition per scenario: structure = noassim − openloop (one number, both deterministic); assimilation = closed − noassim (one dot per seed, bar at the mean) | `plot_paper_figures.py` |
| `paper_controls.png` | applied BHP schedule, 5 wells × 4 scenarios, openloop/noassim/closed s1 overlaid per panel; 170 bar reservoir-pressure line marked | `plot_paper_figures.py` |
| `paper_hm_rmse.png` | PERMX RMSE (ensemble-mean, bias only -- §17.7's caveat applies) per stage, one panel per scenario, closed s1-3 vs noassim's flat never-updates line | `plot_paper_figures.py` |
| `v3_perm_maps.png` | truth / prior mean / posterior mean / improvement map, one row per scenario (closed s1) | `plot_perm_maps.py v3` (now includes the `f` scenario and larger fonts) |
| `v3_realised_production.png`, `v3_per_well.png`, `v3_ensemble_fan_s{1,2,3}.png`, `v3_wellfan_{WWPR,WWCT,WOPR}_s{1,2,3}.png` (and the `c`/`d`/`f` counterparts) | the full prior-vs-posterior production picture -- field and per-well, ensemble P10-P90 band at each stage vs. the realised truth | `plot_v2_production.py v3` (fonts enlarged) |

**Feasibility flagging (Fig. `paper_npv`), verified directly rather than
from `termination_status` strings** (see §19.3's correction -- that field
alone over- and under-states infeasibility in different cases): under `v3d`
(demanding, VaR), **`closed_v3d_s1` and `s3` miss the 2.30e6 FOPT target on
the realised truth, but `s2` meets it** (2,344,624) -- a different, more
seed-fragile split than `v2d`'s all-three-miss result quoted in §18.6, and
consistent with VaR's defining property (§18.4): it protects a quantile of
the ensemble, not the tail, so which seed's ensemble happens to place the
truth outside that quantile is close to a coin flip. `v3f` (CVaR-fixed)
meets the target on all 5 runs; `v3`/`v3c` have no constraint to breach or
never do (§19.3).

Reproduce: `python3 examples/optimization/spe10/plot_paper_figures.py`,
`python3 examples/optimization/spe10/plot_perm_maps.py v3`,
`python3 examples/optimization/spe10/plot_v2_production.py v3`.
