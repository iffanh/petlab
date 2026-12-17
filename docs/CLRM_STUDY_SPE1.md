# SPE1 open-loop vs closed-loop study

Mirrors `docs/CLRM_STUDY.md` (the SPE10 study) but for SPE1 -- read that
doc first for the general design rationale (the four-case decomposition,
why `noassim` matters, why `perfect` needs warm-starting from the best
control vector found, not blindly from openloop). This doc only covers
what's different for SPE1 and the results specific to it.

## What's different from the SPE10 study

- **Scalar parameters, not spatial fields.** SPE1's uncertain parameters
  are `$POROSITY`, `$PERMX1`, `$PERMX2`, `$PERMX3` -- one value per
  layer/property, no per-cell fields. There is no spatial location to
  localize by, so `localization_radius` is unset and ES-MDA runs the
  PLSR-reduced path (`update_plsr_schedule`), not local analysis. The
  `tied_parameters` mechanism built for SPE10's single-PERM experiment
  doesn't apply here in the same way -- there's no PERMY/PERMZ to tie to
  PERMX, since SPE1 only ever had PERMX (per layer).
- **Deterministic truth, not a held-out realization.** The truth (case
  100) is the exact Odeh (1981) textbook values (porosity 0.3, PERMX1/2/3
  = 500/50/200 mD), `Constant`-type, not a spatial field independently
  generated the way SPE10's truth is. The question here reads as "does
  closing the loop recover known values from a deliberately biased
  prior?" rather than "...from a truth the prior can only approximate."
- **One truth only.** SPE10's study spans 4 truths (`t1`-`t4`); SPE1 only
  ever had the one, so this study is `_t1` throughout with no expansion
  planned unless asked for.
- **Much cheaper.** ~2s/simulation vs. SPE10's much heavier cost, so the
  full matrix (perfect/openloop/noassim/closed x 3 seeds) runs in
  minutes, not the ~13h/truth SPE10's study needs. No need for the
  checkpoint-skip/retry driver script (`run_study.sh`) SPE10 uses --
  launched directly.
- **Ensemble/optimizer scale**: `Ne=16` (not 50), 6 controls (not 25),
  `ncomponent=4` (matches the parameter count exactly, no PLSR
  bottleneck expected the way SPE10's local-analysis groups are
  starved -- worth checking directly once results are in, not assuming).

## Setup

`examples/optimization/spe1/make_study_configs.py` (mirrors SPE10's
script) emits the matrix to `data/SPE1_Ensemble/studies/configs/`:
`perfect_t1`, `openloop_t1`, `noassim_t1`, `closed_t1_s{1,2,3}`. Matched
optimizer budget: closed spends up to 150 evals x 3 stages = 450 total;
openloop gets that same 450 in one shot; perfect gets 900 (bigger, but
Ne=1 makes each evaluation cheap regardless).

Logs: `data/SPE1_Ensemble/studies/logs/`. Output:
`simulations/clrm/spe1_study/`.

## First attempt: the WGOR:PROD<=40 constraint broke the study

The shipped demo's `WGOR:PROD <= 40.0` robust inequality constraint (worst
case over the Ne=16 ensemble) turned out to be badly destabilizing for the
receding-horizon structure specifically:

- `noassim_t1` and `closed_t1_s3` **crashed outright** entering stage 2
  (the final ~3.3y of the 10-year horizon, where GOR climbs toward
  breakthrough -- expected Odeh/SPE1 behavior). `AttributeError: 'NoneType'
  object has no attribute 'x'` in `src/petlab/optimization/dftr.py:64` --
  `dftr.best` stayed `None` because no evaluated point satisfied the
  constraint anywhere in that stage's search.
- `closed_t1_s1` didn't crash but was crippled: stage 0 converged normally
  (104 evaluations, "Minimum radius reached"), but stages 1 and 2 hit
  "Infeasible stationary point (restoration failed)" after only 23 and 6
  evaluations respectively -- against a budget of 150, DFTR essentially
  gave up almost immediately on two-thirds of the horizon.
- `closed_t1_s2` and `openloop_t1` completed cleanly, but the comparison
  was already compromised by the other three, and `openloop_t1`
  (3,218,874,123) beat *both* surviving closed runs (`closed_t1_s1`
  3,128,433,887, `closed_t1_s2` 3,090,412,891) -- the opposite of every
  finding in the SPE10 study. Only partially explained by `closed_t1_s1`'s
  crippled stages; `closed_t1_s2` converged cleanly at every stage and
  still lost, which (without a clean `noassim` to decompose against)
  couldn't yet be separated from a possible genuine receding-horizon
  disadvantage on a problem this small (6 controls, 3 stages) versus a
  full joint 6-variable optimization.

**Two fixes applied before re-running:**

1. **`src/petlab/optimization/dftr.py`** -- defensive fallback for
   `dftr.best is None`: falls back to the least-infeasible evaluated point
   (by `vartheta`, DFTR's own feasibility measure) with a clear
   `termination_status` note, instead of crashing. General fix, not
   SPE1-specific.
2. **Upgraded `py_trsqp`** (the external DFTR library) from the installed
   `0.2.0` to a fresh clone of upstream `main`
   (`https://github.com/iffanh/py-trsqp`, commit `f71a8eb`, "fix
   restoration step", 2026-07-30) -- installed editable at
   `/home/muhammih/py-trsqp`, `petlab/.venv` now points there instead of
   the previously-pinned copy. That commit's `_update_best` now sets
   `self.best` unconditionally on the first record with a real objective
   value, so the crash should now only be reachable if literally *every*
   evaluated point in a stage fails to produce a usable objective at all
   -- a much narrower, more legitimate case than what was actually
   happening (constraint infeasibility, not evaluation failure). Full
   `petlab` test suite (60 tests) passes against the upgrade.
3. **Constraint removed for this study** (not from the shipped demo
   itself): `examples/optimization/spe1/make_study_configs.py` now clears
   `prior.optimization.parameters.constraints` for every generated config,
   so `SPE1_CLRM.json` stays the original constrained demo for anyone
   using it standalone, but the study runs without `WGOR:PROD<=40` as a
   cleaner baseline -- decided given how much it destabilized the
   receding-horizon cases specifically, not just made them slower.

## Status

Old (constrained) run outputs discarded. Reran `make_study_configs.py`
(now emitting constraint-free configs) and relaunched `openloop_t1`,
`noassim_t1`, `closed_t1_s{1,2,3}` together 2026-08-19, confirmed running
clean shortly after launch. `perfect_t1` is queued to run only after all
five finish, warm-started from whichever has the best control vector (not
blindly openloop's), per the SPE10 study's own lesson (§8 of that doc:
warm-starting from openloop alone was not always enough there). Whether
`openloop` beating `closed` was purely a constraint artifact, or partly a
real small-problem receding-horizon effect, should become clear once this
run's `noassim` and `closed` results are in without that confound.

**Update 2026-08-19 09:41**: `openloop_t1` complete, clean convergence (88
evaluations, "Minimum radius reached" -- no restoration issues this time):
**3,227,585,679** (vs. the constrained version's 3,218,874,123 -- close,
constraint likely wasn't binding for openloop's single joint search
anyway). `noassim_t1`/`closed_t1_s{1,2,3}` have all cleared stage 0
cleanly (83-93 evaluations each, all "Minimum radius reached") -- no sign
of the "restoration failed" instability that crippled `closed_t1_s1` and
crashed `noassim_t1`/`closed_t1_s3` in the constrained version. Two stages
left on each; `perfect_t1` still held back pending all five.

**Update 2026-08-19 09:57**: `closed_t1_s1/s2/s3` all completed cleanly --
every stage "Minimum radius reached" now, zero restoration failures. The
constraint was indeed the cause of the earlier gap:

| case | NPV | vs. openloop |
|---|---|---|
| `openloop_t1` | 3,227,585,679.36 | -- |
| `closed_t1_s1` | 3,224,959,290.03 | -0.08% |
| `closed_t1_s2` | 3,227,545,521.11 | -0.001% |
| `closed_t1_s3` | 3,227,570,755.80 | -0.0005% |

Essentially tied (within 0.08%) -- the dramatic constrained-version gap
(openloop +3-4% over closed) is gone. Reading: on a problem this small (6
controls, 3 stages, Ne=16) there just isn't much room for receding-horizon
re-optimization *or* assimilation to add value over a single well-resourced
joint search -- consistent with, not contradicting, the SPE10 finding that
closing the loop's gains there were dominated by re-optimization structure
on a *much* bigger control space (25 controls, 5 stages). Small problem,
small (here: ~zero) structural gain.

`noassim_t1` hit a new, different failure entering stage 2: **16 of 16**
evaluations at that stage's starting point failed simulation outright
(`RuntimeError: DFTR finished with no incumbent and no evaluated point
produced a usable objective value` -- the new defensive fallback fired
correctly this time, clear error instead of a crash). Likely resource
contention, not a real infeasibility: 4 other `petlab clrm` processes were
simultaneously deep in their own stage-2 batches at that moment (echoes
`closed_t1_s2`'s transient OpenMPI/PMIx crash from the constrained run,
just total instead of partial this time). Resumed from its stage-1
checkpoint with the other runs now finished (removing the contention);
running clean.

`perfect_t1` launched, warm-started from `openloop_t1`'s applied controls
(marginally the best of the four, though by a razor-thin margin now).

## Testing ensemble inbreeding: `reassimilate_from_prior`

Added `HistoryMatchConfig.reassimilate_from_prior` (`config.py`) and
restructured `clrm.py`'s stage loop: when set, every stage's ES-MDA source
is the untouched original prior `E_0` (re-simulated at that stage's
controls into `stage_N/e0_ensemble/`), not the chained previous-stage
posterior -- `E_i = ESMDA(E_0, data<=stage_i)` instead of `E_i =
ESMDA(E_{i-1}, data<=stage_i)`. The optimizer still decides each stage's
controls from the latest posterior (unchanged) -- only the assimilation
*source* changes. `E_0` is held fixed across the whole run, including on
checkpoint-resume (reconstructed deterministically from `config.prior` +
`stage_0`'s original decks). Verified against the mock test harness before
spending real compute: `rmse_before` stays exactly constant across stages
under the flag (E_0 reused fresh) vs. changing under default chained
behavior -- confirmed identically in the real run. Full test suite (60
tests) unaffected.

`inflation=1.0` for this experiment (per instruction) -- inflation exists
to re-inject spread lost to repeated *chained* collapse, which this scheme
avoids by construction, so leaving it on would have reintroduced the
distortion the experiment is meant to remove.

Configs: `closed_t1_s{1,2,3}_e0.json`.

### Result: real, striking difference

| case | NPV | captured fraction (gap = 66,728.59) |
|---|---|---|
| `closed_t1_s1` (chained) | 3,224,959,290.03 | -3935.9% |
| `closed_t1_s2` (chained) | 3,227,545,521.11 | -60.2% |
| `closed_t1_s3` (chained) | 3,227,570,755.80 | -22.4% |
| `closed_t1_s1_e0` | 3,227,642,829.92 | **+85.6%** |
| `closed_t1_s2_e0` | 3,227,605,489.28 | **+29.7%** |

Every chained seed captured *negative* value (worse than openloop); both
completed e0 seeds capture solidly *positive* value, closing most of the
gap to perfect. A sign flip, not just a smaller loss -- real evidence that
cross-stage ensemble reuse (inbreeding) was a major driver of the
degradation pattern documented throughout this whole study, at least on
this problem. `parameter_rmse_before` confirmed exactly constant across
stages in both completed runs (proof the mechanism works as intended);
`parameter_rmse_after` is no longer uniformly monotonic-degrading (mixed
per field -- POROSITY still worsens consistently, others improve in some
seeds), unlike the clean universal monotonic pattern seen everywhere else.
`closed_t1_s3_e0` still running.

### `noassim_t1` -- crash traced further, root cause still open

Crashed a third time, identical error, after resuming cleanly (ruling out
transient resource contention as the explanation -- nothing else was
competing for resources on this attempt). Traced past the DFTR-level
symptom this time: the last attempted control point's simulation actually
**succeeded** (PRT shows a clean 120/120-report-step run, no errors) and
every extracted summary array for all 16 realizations is finite and valid
-- yet `py_trsqp` reports all 16 of its own attempted points as having
failed to produce a usable objective. This is now a real, unexplained
mismatch between "what's on disk" and "what DFTR's internal records claim"
-- needs instrumentation inside the DFTR call (logging each record's
`f`/`vartheta` as they're produced) to actually diagnose, not another
blind retry. Left stopped rather than guess further.

### Root cause found: DFTR loops forever when x0 is already a critical point

Added debug logging to `dftr.py` (prints each record's `x`/`f`/`vartheta`/
`it_type` right before the failure path) and reproduced. All 16 "failed"
records were **the same point**, exactly: `x=[15141.065140069313,
150000.0]`, `f=None`, `it_type='criticality'` -- `INJRATE3=150000.0` sits
exactly on its upper bound. DFTR wasn't exploring 16 different candidates;
it was stuck re-checking whether this single (warm-started) point is
already a critical/stationary point, never producing a usable objective
value for it. Root cause: a `py_trsqp` bug (as installed, commit
`f71a8eb`) where the criticality step can loop indefinitely when x0 sits
exactly on a bound, rather than terminating with "yes, critical, done."
Seed/ensemble-dependent because it only triggers when a stage's true
optimum happens to land exactly on a rate bound (plausible for an
NPV-maximizing problem -- "inject as much as allowed" is often literally
optimal).

**Fix** (`dftr.py`, temporary pending an upstream `py_trsqp` fix): detect
"every record is identical to x0, all with `f=None`" specifically, and
return `x0` directly as `x_best` instead of raising. This does not skip
evaluating it against the real objective -- `petlab.clrm` re-simulates
whatever `x_best` comes back against the *current* ensemble regardless of
how it was obtained, immediately after the optimizer call returns, so x0
still gets a real, fresh objective value. Confirmed working: both
`closed_t1_s3_e0` and `noassim_t1_e0`, resumed right at their stuck
stage-2 checkpoint, completed cleanly with `termination_status` explicitly
showing the fallback fired ("py_trsqp stuck re-evaluating x0 as a critical
point ... returned x0 directly"). Full test suite (60 tests) unaffected.

### Complete 3-seed e0 vs. chained comparison -- a real wrinkle, not a clean fix

| seed | chained NPV | chained captured | e0 NPV | e0 captured |
|---|---|---|---|---|
| s1 | 3,224,959,290.03 | -3935.9% | 3,227,642,829.92 | **+85.6%** |
| s2 | 3,227,545,521.11 | -60.2% | 3,227,605,489.28 | **+29.7%** |
| s3 | 3,227,570,755.80 | -22.4% | 3,227,393,658.61 | **-287.8%** |

Seed 3 flips the story: chained was only mildly negative for it (-22.4%),
but e0 makes it *more* negative (-287.8%) -- the opposite direction from
seeds 1 and 2. Not a universal fix. Looking at absolute NPV deviation from
openloop (less distorted by SPE1's tiny denominator than the % figures):
mean deviation is -893,823.71 for chained vs. -38,353.42 for e0 -- about
23x smaller average loss under e0, and the *median* seed swings from
-60.2% (chained) to +29.7% (e0). So the typical/aggregate effect of
removing cross-stage inbreeding is a real, substantial improvement here,
but it is seed-dependent, not uniform -- one seed got worse. Any claim
about "inbreeding explains the degradation" needs that caveat attached,
and probably more seeds (only 3 here, same caution the SPE10 study itself
raises about needing enough seeds to trust a sign).

### 10-seed update: the 3-seed read above does not hold up

That "probably more seeds" caution was warranted. Ran `closed_t1_s4..s10_e0`
(7 more seeds). All completed cleanly (no errors; `s7`-`s9` hit the
x0-critical-point fallback and it fired correctly each time; `s4`-`s6`
converged normally without needing it).

| seed | NPV | deviation from openloop | captured |
|---|---|---|---|
| s1 | 3,227,642,829.92 | +57,150.56 | +85.6% |
| s2 | 3,227,605,489.28 | +19,809.92 | +29.7% |
| s3 | 3,227,393,658.61 | -192,020.75 | -287.8% |
| s4 | 3,147,067,078.79 | -80,518,600.57 | -120,665.8% |
| s5 | 3,162,616,930.05 | -64,968,749.31 | -97,362.7% |
| s6 | 3,172,755,553.30 | -54,830,126.06 | -82,168.9% |
| s7 | 3,216,983,433.66 | -10,602,245.70 | -15,888.6% |
| s8 | 3,226,261,356.54 | -1,324,322.82 | -1,984.6% |
| s9 | 3,226,754,644.84 | -831,034.52 | -1,245.4% |
| s10 | 3,227,652,087.86 | +66,408.50 | +99.5% |
| `noassim_t1_e0` | 3,227,651,062.42 | +65,383.06 | +98.0% |

**Only 3 of 10 seeds beat openloop at all (s1, s2, s10); only 1 of 10
(s10) beats `noassim`.** `s4`-`s6` are not small misses -- 55-80M NPV
loss, 1.7-2.5% of the total, a real practical loss, not noise. Median
captured fraction across the 10 closed seeds: **-1615.0%** (mean is
-31,938.9%, but heavily distorted by the tiny-gap denominator on the
worst outliers -- median absolute deviation, -1,077,678.67 NPV, is the
more trustworthy summary). The earlier 3-seed read (median swinging from
-60.2% chained to +29.7% e0, "a real, substantial improvement") does not
survive more seeds -- it was drawn from an unrepresentative, favorable
sample.

**What still holds:** `noassim_t1_e0` at +98.0% remains dramatically
better than all but one individual closed seed, and better than the
median closed seed by a wide margin. The core finding stands, now on
firmer ground: receding-horizon structure alone (no assimilation) gets
almost all the way to `perfect`; adding assimilation on top typically
makes things worse, sometimes drastically. Fixing cross-stage inbreeding
did not fix that -- it only affected how the *cross-stage-chaining*
pathway behaved, and the remaining problem is squarely in the *within-
stage* ES-MDA/PLSR update. This strengthens the motivation for the
`max_observation_times` experiment (SPE1's `Nd/Ne` ratio was found to be
5.4-15.4, 6-17x past SPE10's own documented `Nd/Ne >= 0.9` collapse
threshold, and uncapped as of this config -- see chat) as the more
promising next lever, once resumed.

## Offline PLSR diagnostic: `ncomponent` is the real culprit, not `Nd`

Before spending compute on `max_observation_times`, ran a cheap offline
check (no new simulations -- reused already-saved `stage_0/e0_ensemble/`
and `truth/` summary data from the 10 completed `closed_t1_s*_e0` runs):
reconstructed each seed's exact `m_prior`/`sim_array`/`hist_vector`, refit
PLSR, and computed **leave-one-out R²** per component (proper
generalization check -- in-sample R² is uninformative here, always ~0.9
regardless of outcome, since a 4-component fit to 16 samples always looks
good on its own training data).

**`Nd/Ne` was not the right lens** (per the correction above) -- confirmed
directly: `Nd` after dropping degenerate columns (26-43) showed no
relationship to fit quality. **`ncomponent` is**:

| `ncomponent` | mean LOO R² (10 seeds) | median | positive in |
|---|---|---|---|
| 1 | **+0.536** | +0.598 | **9/10** |
| 2 | -0.208 | -0.133 | 4/10 |
| 3 | -0.770 | -0.586 | 0/10 |
| 4 (current default) | **-0.999** | -1.014 | **0/10** |

`ncomponent=4` (chosen because it matches the 4 physical parameters, never
actually validated against what `Ne=16` can support) is fitting almost
pure noise in every seed -- negative LOO R² means the fit predicts a
held-out member *worse than guessing the mean*. `ncomponent=1` is the only
setting that generalizes. Also confirmed directly: PLSR fit quality
(LOO R²) does not correlate with NPV outcome (`s1`, the best-performing
closed seed, had a *worse*-generalizing fit than `s4`, the worst) --
consistent with the correction being dominated by noise, whichever way
that noise happens to point being close to arbitrary.

**Launched**: `closed_t1_s{1..10}_e0_nc1.json` -- same as the `_e0` runs
(`reassimilate_from_prior=True`, `inflation=1.0`, no constraint, same 10
seeds) with `ncomponent=1` instead of 4. All 10 confirmed running clean.

### `ncomponent=1` results: the offline diagnostic's promise did not hold up

All 10 completed cleanly (no crashes; `s2`/`s4`/`s5`/`s6`/`s7` hit the
x0-critical fallback and it fired correctly each time; `s4` had one
transient OpenMPI blip, absorbed fine).

| seed | `ncomponent=4` captured | `ncomponent=1` captured | flip? |
|---|---|---|---|
| s1 | +85.6% | -634.1% | yes -- was good, now bad |
| s2 | +29.7% | -249.9% | yes -- was good, now bad |
| s3 | -287.8% | -24,013.2% | worse both ways |
| s4 | -120,665.8% | **+53.7%** | yes -- was catastrophic, now good |
| s5 | -97,362.7% | **+98.0%** | yes -- was catastrophic, now matches noassim |
| s6 | -82,168.9% | **+99.5%** | yes -- was catastrophic, now matches perfect |
| s7 | -15,888.6% | -3,874.3% | still bad |
| s8 | -1,984.6% | -70,923.2% | worse |
| s9 | -1,245.4% | -31,790.2% | worse |
| s10 | **+99.5%** | -78,773.1% | yes -- was excellent, now one of the worst |

**Aggregate stats barely move, and where they do, they don't agree:**
mean absolute deviation improves modestly (-21.3M → -14.0M) but *median*
absolute deviation gets slightly *worse* (-1.08M → -1.50M). Seeds beating
openloop: 3/10 both times. Seeds beating `noassim`: 1/10 both times.

**What actually happened: `ncomponent=1` didn't make the outcome more
reliable -- it reshuffled which seeds get lucky.** Half the seeds that
were strongly negative under `ncomponent=4` (`s4`, `s5`, `s6`) became
strongly positive under `ncomponent=1` -- but the seeds that were
*good* under `ncomponent=4` (`s1`, `s2`, `s10`) became strongly negative.
The offline leave-one-out diagnostic showed `ncomponent=1` clearly
generalizes better *statistically* (mean LOO R² +0.536 vs -0.999) --
that was real and reproducible. But better statistical generalization of
the *parameter fit* did not translate into more *reliable NPV outcomes*.
Two candidate explanations, neither tested yet: (1) the LOO check was only
run at stage 0 -- fit quality may not hold up the same way at stages 1-2
with `reassimilate_from_prior`'s fresh-from-E_0 re-fit each time; (2) NPV
is a highly nonlinear, threshold-sensitive function of these parameters
(e.g. water-breakthrough timing) -- even a "positive R²" correction can
land on the wrong side of a threshold and swing NPV by a lot, so parameter-
estimation quality and decision-quality may just not be tightly coupled
here regardless of `ncomponent`.

**Honest bottom line so far:** across every variant tried (`ncomponent=4`
chained, `ncomponent=4` e0, `ncomponent=1` e0), SPE1's closed-loop outcome
remains dominated by seed-to-seed noise, with `noassim_t1_e0` (+98.0%)
still the most reliably good result of anything tested. Neither the
inbreeding fix nor the `ncomponent` fix reliably closes that gap.

### Combined NPV + RMSE table, all 10 seeds, both `ncomponent` settings

Reference points: openloop = 3,227,585,679.36, perfect = 3,227,652,407.95,
gap = 66,728.59. RMSE = sum across POROSITY/PERMX1/PERMX2/PERMX3, final
(stage-2) posterior; ΔRMSE = change from the E_0 prior baseline (negative
= improved fit).

| seed | NPV captured (nc=4) | RMSE (nc=4) | ΔRMSE (nc=4) | NPV captured (nc=1) | RMSE (nc=1) | ΔRMSE (nc=1) |
|---|---|---|---|---|---|---|
| s1 | **+85.6%** | 0.638 | +0.222 (worse) | -634.1% | 0.224 | +0.003 |
| s2 | +29.7% | 0.624 | +0.032 (worse) | -249.9% | 0.658 | +0.072 (worse) |
| s3 | -287.8% | 0.615 | -0.053 (better) | -24013.2% | 0.415 | -0.050 (better) |
| s4 | -120665.8% | 0.891 | -0.063 (better) | +53.7% | 0.640 | -0.016 (better) |
| s5 | -97362.7% | 0.787 | +0.272 (worse) | **+98.0%** | 0.699 | +0.125 (worse) |
| s6 | -82168.9% | 0.529 | +0.086 (worse) | **+99.5%** | 0.619 | +0.022 (worse) |
| s7 | -15888.6% | 0.604 | -0.102 (better) | -3874.3% | 0.633 | -0.005 |
| s8 | -1984.6% | 0.280 | -0.089 (better) | -70923.2% | 0.674 | -0.008 |
| s9 | -1245.4% | 0.575 | +0.138 (worse) | -31790.2% | 0.672 | +0.004 |
| s10 | **+99.5%** | 0.726 | +0.132 (worse) | -78773.1% | 0.589 | -0.032 (better) |

**No visible RMSE-NPV correlation, and where there is a pattern it's
perverse:** nc=4's three best NPV seeds (s1, s10, s2) all have *worse*
final RMSE than the E_0 baseline; nc=4's best-*fitting* seeds by ΔRMSE
(s8: -0.089, s4: -0.063, s7: -0.102) are among the worst NPV outcomes
(s4 is catastrophic at -120,665%). Same pattern in nc=1: the two best NPV
seeds (s5, s6) both have worse ΔRMSE, and the best-fitting seed by ΔRMSE
(s10: -0.032) has a badly negative NPV (-78,773%). This is the concrete,
side-by-side confirmation of the standing hypothesis: a model that fits
the truth better after assimilation is not producing better decisions
here, most likely because NPV is dominated by a few threshold-sensitive
events (e.g. well breakthrough timing) that an aggregate parameter RMSE
doesn't track.

## SPE1 was history-matching on `FOPR` alone (silent data loss)

Found 2026-08-20. Two independent defects, both invisible from the config:

**1. `FOPT` is silently dropped.** `clrm.py:223` computes
`match_keys = sorted(available & set(objectives))` -- it intersects the
configured objectives with what was actually extracted. `FOPT.npy` is
never extracted for SPE1 (check
`stage_0/truth/results/summary/*/`: the vectors present are FGOR, FOPR,
WBHP:INJ, WBHP:PROD, WGOR:PROD, WGPR:INJ, WGPR:PROD, WOPR:INJ, WOPR:PROD,
WWCT:INJ, WWCT:PROD, WWPR:INJ, WWPR:PROD -- no FOPT). So the config's
`["FOPR", "FOPT"]` silently collapses to `["FOPR"]`. No warning.

Also worth noting `FOPT` would have added nothing anyway: it is the time
integral of `FOPR`, i.e. the same information.

**2. `max_observation_times` was never set**, so all 43 truth report
steps were used, giving Nd=36 against Ne=16.

Together: **one smooth production curve, sampled 43 times, against 4
uncertain parameters.** Both over- and under-determined at once --

| | measured | verdict |
|---|---|---|
| columns vs ensemble | Nd=36, Ne=16 (Nd/Ne = 2.3) | **over**-determined; rank-deficient covariance, update explodes |
| information vs unknowns | effective rank **1.3-1.6** vs 4 parameters | **under**-determined; cannot separate porosity from 3 perms |

Offline LOO R² at stage 0 with all timesteps (the setting actually used
by every SPE1 run in this document up to that date):

| ncomponent | LOO R² |
|---|---|
| 1 | -45,581 |
| 4 | -5.9e12 |

## Observation enrichment: predicted to work, did not

**Design.** Move both directions at once -- cap the time redundancy and add
independent *physics*: `max_observation_times: 3`, objectives
`FOPR + WBHP:PROD + WBHP:INJ + WGOR:PROD`, `ncomponent: 4`, keeping
`reassimilate_from_prior: true` and `inflation: 1.0`. Configs
`closed_t1_s{1..10}_e0_rich.json`.

**Offline prediction (stage 0, validated across 5 seeds):**

| observation set | eff. rank | nc=1 | nc=2 | nc=3 | nc=4 |
|---|---|---|---|---|---|
| FOPR only (as-was), median | 1.46 | -0.151 | -0.454 | -0.454 | **-0.454** |
| enriched, median | 2.69 | -0.133 | +0.404 | +0.679 | **+0.856** |

Per-seed at nc=4: +0.856, +0.904, -1.123, +0.565, +0.856 -- 4 of 5
strongly positive. **The first robustly positive LOO R² anywhere in this
investigation.** Note it is `ncomponent=4` that wins here, inverting the
earlier nc=1 finding -- as it should, since nc=1 was only ever best
*because* the data could not support more.

Verified before launch that the enriched set survives the degenerate
filter cleanly: 8 of 12 columns kept, the 4 dropped all genuinely
zero-variance (pre-divergence steps; `WBHP:PROD@t2` pinned at its 1000
limit for every member). The units bug documented in `CLRM_STUDY.md` §14.1
does not bite here.

**Result: the prediction failed.**

RMSE, all 10 seeds:

| stage | improved |
|---|---|
| 0 | 5/10 |
| 1 | **0/10** |
| 2 | 1/10 |
| pooled | **6/30, median +0.103** |

Stage 0's coin-flip was the high point; stages 1-2 degrade essentially
uniformly. For reference the old `_e0` (FOPR only) runs improved 2/10 at
stage 0 with median +0.0727, so the enrichment *did* move stage 0 -- from
clearly-harmful to a coin flip -- and nothing after.

NPV:

| seed | captured (enriched) | old nc=4 | beats noassim? |
|---|---|---|---|
| s1 | -1158.5% | 85.6% | no |
| s2 | 49.9% | 29.7% | no |
| s3 | -3165.5% | -287.8% | no |
| s4 | -1004.4% | -120665.8% | no |
| s5 | 52.1% | -97362.7% | no |
| s6 | 55.7% | -82168.9% | no |
| s7 | -3737.8% | -15888.6% | no |
| s8 | **99.5%** | -1984.6% | **YES** |
| s9 | 56.7% | -1245.4% | no |
| s10 | -67740.2% | 99.5% | no |

Median captured improved from -1615.0% to **-477.2%**, and seeds beating
*openloop* went 3/10 to 5/10. But **seeds beating noassim: 1/10 -- exactly
as before.** The goal is untouched.

**Why the offline prediction overpromised.** The LOO diagnostic scores
stage 0's *prior* ensemble against a *fixed* observation set. In the live
run the optimizer moves the controls before assimilation, so the ensemble
and responses actually being updated are not the ones the diagnostic
scored. This is a systematic optimism in the offline harness, and it was
flagged as a caveat before launch -- it turned out to be decisive. Treat
offline LOO as necessary-but-not-sufficient evidence in future.

## The SPE1 prior is redrawn on every run -- no comparison here is controlled

Found 2026-08-20, and it undercuts more of this document than anything
else in it.

`deck.py`'s `replace_single_value` calls
`scipy.stats.truncnorm.rvs(a, b)` with **no `random_state`** (lines 42 and
47). Every `ensemble.create` call therefore draws a fresh prior. Stage-1
ensemble means:

| run | POROSITY | PERMX1 | PERMX2 | PERMX3 |
|---|---|---|---|---|
| `noassim_t1_e0` | 0.2676 | 412.57 | 44.48 | 187.02 |
| `closed_t1_s1_e0` | 0.2821 | 399.39 | 52.42 | 167.62 |
| `closed_t1_s2_e0` | 0.2754 | 380.75 | 42.76 | 182.29 |
| `closed_t1_s1_e0_rich` | 0.2492 | 349.59 | 35.90 | 184.93 |

**No two runs share a prior.** Consequences:

1. Every closed-vs-noassim comparison in this document confounds the
   effect of assimilation with the effect of a different random prior.
2. **`noassim_t1_e0`'s +98.0% is n=1, with no error bar.** Given the closed
   spread runs from +99.5% to -120,665%, a single draw landing at +98.0% is
   entirely consistent with luck. Every "noassim is the most reliable
   result" statement above rests on one sample.
3. The config `seed` field does **not** control this -- it feeds only
   `_stage_rng` for ES-MDA's observation perturbations. "10 seeds" varies
   assimilation noise while the prior varies uncontrolled on top.

A resume makes it worse: `clrm.py:463` re-creates `initial_prior_study`
into `stage_0` unconditionally, so a resumed run silently swaps E_0.
Confirmed on `noassim_t1_e0` by mtimes -- `stage_0` and `stage_2` decks
share the timestamp 12:54:23, long after stage 0 finished at 11:56, and
`posterior_2 != decks_2` as a result.

SPE10 is **not** affected (file-backed parameters, deterministic --
verified by identical stage-0 `prior_std` = 119.37 across seeds).

**Before trusting any further SPE1 result:** seed the sampling so the prior
draw and the assimilation noise can be varied independently, and run
`noassim` ~10 times to get the distribution of the benchmark rather than a
single point.

## Standing summary (2026-08-20)

Mechanically distinct fixes tested end-to-end on SPE1: inbreeding removal
(`reassimilate_from_prior`), `ncomponent=1`, and observation enrichment.
**All three reshuffle which seeds win without making closed-loop
consistently beat noassim.** The parameter-fit quality and the decision
quality remain decoupled (see the combined NPV+RMSE table above: the best
NPV seeds have *worse* final RMSE).

The caveat that now sits over all of it: the SPE1 prior is uncontrolled
across runs, so the effect sizes reported in this document are contaminated
by prior-draw variance of unknown magnitude. SPE10 (`CLRM_STUDY.md`) does
not have this problem and is the better basis for conclusions.
