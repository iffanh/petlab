# Open-loop vs closed-loop study — running instructions

This is a handover document. It describes what the study is trying to
establish, how to run it, and — most importantly — the mistakes already made
and the reasons behind choices that look arbitrary. Read the whole thing
before starting a run; several settings that look tunable are not, and one
that looks obviously wrong is deliberate.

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

Complete, on truth 1 (prior A, R²=0.85):

| case | NPV | vs open-loop | share of gap |
|---|---|---|---|
| openloop | 6.7939e8 | -- | -- |
| noassim | 7.2774e8 | +7.12% | 62% |
| closed seed 1 / 2 / 3 | 7.1442e8 / 7.2081e8 / 7.1475e8 | +5.49% (sd 0.53 pp) | 48% |
| perfect (best found) | 7.5765e8 | +11.52% | 100% |

`noassim_t1` was still running at handover and is the missing piece — it
determines whether that 48% is attributable to history matching or to
re-optimization. Run it first.

Truths 2–4 have no runs yet. Their perfect-information values from an early
attempt (6.4526e8, 7.7952e8, 8.1519e8) were computed cold-start at matched
budget and are **under-converged — discard them** and recompute per §6.
