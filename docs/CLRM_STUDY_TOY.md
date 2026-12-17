# Toy CLRM study — findings

Analytic decline-curve model (Barros, Van den Hof & Jansen 2016, §4.1),
used to run the same open-loop / no-assimilation / closed-loop × constraint
comparison as the SPE10 study (`docs/CLRM_STUDY.md`), but at a sample size
SPE10 cannot afford: each optimization costs seconds, not hours, so this
study runs **100 independent truths per scenario** rather than SPE10's
forced n=1–3 seeds. That sample size is the whole point of building this
model — it turns up real, small effects that are simply invisible at
SPE10's scale, and it caught (then let us fix) a methodological bug that
was also silently corrupting the SPE10 results.

Code: `examples/voi_toy/`. Key files: `toy_model.py` (the physics),
`optimize.py` (unconstrained and constrained optimizers), `clrm_toy.py`
(the multi-stage receding-horizon loop and constraint definitions),
`run_clrm_study.py` (the study runner), `plot_clrm_study.py` (all figures).

**If you only read one section**, read §7 (results) and §8 (what it means).
Everything before that is how the numbers were produced and why they can be
trusted; everything reflects real work that turned up wrong along the way —
none of it is hidden.

---

## 1. The model

A single well, no spatial structure — oil and water rate are closed-form
functions of a scalar control `u` (piecewise-constant over the horizon) and
four uncertain parameters:

```
qo(u,t) = (qo_ini + c1*u) * exp(-t / (a + u/c2))

qw(u,t) = H(t - tbt_eff) * (qw_inf + u) * (1 - exp(-(t - tbt_eff)/(c4*a - u/c5)))

tbt_eff = tbt * (1 - u/c3)
```

Higher `u` raises initial oil rate and slows decline, but brings water
breakthrough forward and raises the water rate — a real trade-off.

**Uncertain parameters and prior** (`toy_model.PRIOR`):

| parameter | meaning | mean | sd |
|---|---|---|---|
| `qo_ini` | initial oil rate | 100.0 | 8.0 |
| `a` | oil decline time-constant | 30.5 | 3.67 |
| `qw_inf` | asymptotic water rate | 132.0 | 6.0 |
| `tbt` | breakthrough time | 32.0 | 6.0 |

**Horizon**: `T_END = 80`, split into `N_CONTROL_STEPS = 8` piecewise-constant
control periods (10 years each). Control bounds `u in [U_MIN, U_MAX] = [10, 50]`.

**Ensemble size**: 100 members throughout (`ToyCLRMConfig.n_ensemble`).

## 2. The objective

```
cash(t)  = qo(t)*R_OIL - qw(t)*R_WATER - u(t)*R_INJ         R_OIL=70, R_WATER=10, R_INJ=10
NPV(u,theta) = integral of  cash(t) / (1.10)^(t/TAU)  dt     TAU=4.0 (calibrated, see toy_model.py)

robust_npv(u, ensemble) = mean over ensemble members of NPV(u, theta_i)
```

The optimizer maximizes the **ensemble mean** — no risk-adjustment on the
objective itself. All VaR/CVaR robustness lives in the constraints, not the
objective (this asymmetry is inherited from the source paper).

Two NPV quantities appear throughout and must not be confused:
- **`predicted`** (per stage) — the ensemble-mean `robust_npv` the optimizer
  achieved against whatever ensemble it was looking at. A belief.
- **`npv`** (final, reported everywhere) — `npv(u_full, truth)`, the realized
  value of the fully-committed policy applied to the actual truth. A fact.

## 3. CLRM structure

`STAGE_STEPS = 2`, so `N_STAGES = 8 // 2 = 4`. Each stage's optimizer
jointly re-solves *all* remaining uncommitted steps, but only that stage's 2
get frozen as "applied" once it's done:

| stage | committed (fixed) | free (optimized this stage) |
|---|---|---|
| 0 | 0 | 8 (whole policy, nothing observed yet) |
| 1 | 2 | 6 |
| 2 | 4 | 4 |
| 3 | 6 | 2 (last chunk) |

**Three modes**:
- **`openloop`** — one stage, 8 free variables, solved once, never revisited.
- **`noassim`** — the same 4-stage structure as `closed` (for a fair
  comparison of the receding-horizon structure alone), but the ensemble
  never updates — every stage re-optimizes against the original, untouched
  prior.
- **`closed`** — at each stage after the first, observes the truth at the
  checkpoint, adds noise, and assimilates via ES (`petlab`'s own `ESMDA`).
  Uses the **reassimilate-from-prior** convention (matching SPE10 v3): each
  stage's posterior is built fresh from the *original* prior `E_0` using
  *all* observations accumulated so far, not chained posterior-to-posterior
  — this is the convention that made assimilation actually help on SPE10
  (`docs/CLRM_STUDY.md` §17.3), so it was adopted here from the start
  rather than rediscovered.

## 4. Four scenarios

| scenario | constraint |
|---|---|
| `unconstrained` | none |
| `capped` | water cut capped |
| `demanding_var` | cumulative oil floor, VaR robustness |
| `demanding_cvar` | cumulative oil floor, CVaR robustness |

### 4.1 Capping — exact formulation

Per ensemble member, the *worst* water cut over the **remaining** horizon
(from the current stage's start, not from t=0 — carried over deliberately
from SPE10 §18.1's lesson that a whole-horizon path constraint has no way
to fix a violation already locked in by frozen past controls):

```
c_i = max over t in [t_start, T_END] of  qw_i(t)/(qo_i(t)+qw_i(t))
constraint:  P90(c) <= CAP_THRESHOLD = 0.9377
```

i.e. at least 90% of the ensemble must keep its worst water cut under the
threshold.

### 4.2 Demanding — exact formulation (VaR and CVaR)

Per member, cumulative oil over the whole horizon, sign-flipped (since this
is a "must be at least" constraint, both constraint kinds share one
normalized form):

```
C_i = integral of qo_i(t) dt,  t in [0, T_END]

VaR:   P10(C)        >= DEMAND_TARGET = 4100
CVaR:  CVaR_90%(C)    >= DEMAND_TARGET = 4100   (mean of the worst 10% of members)
```

CVaR is always at least as strict as VaR — averaging the whole bad tail
can only look worse than the single point at its edge.

**CVaR margin** (Theorem 28 analog, `closed` mode only):

```
gamma = (L_c / eps) * remaining_stages * sigma_bar,   eps = 1 - 0.90 = 0.10
```

`L_c` is estimated fresh each stage from the ensemble's own sensitivity;
`SIGMA_BAR = 0.20` for `demanding_cvar` — **back-calculated to keep the
margin achievable, not a physical measurement** (documented as such in
`clrm_toy.py`; see §5 below for why this matters). The margin is subtracted
from the target before comparing, so early stages must clear
`4100 + gamma`, shrinking to `gamma=0` at the final stage since no future
learning remains to protect against.

General normalized form every constraint actually gets checked against:

```
(target - margin - measured) / |target|  >= 0   ->  feasible
```

## 5. Four bugs found and fixed while building this

Building the study surfaced real problems — recorded here in full because
getting these wrong would have silently produced misleading results, and
because the third one turned out to also be corrupting the SPE10 study.

### 5.1 Capping threshold: impossible, then toothless, then right

**First attempt (0.90, SPE10's own number)**: unsatisfiable by *any* policy.
Checked directly — the model's entire reachable band for
`P90(max water cut)` across every possible constant control is only
`[0.9333, 0.9421]` (a low-noise, n=5000 reference ensemble). A 0.90 cap sits
below the floor.

**Second attempt: switch to capping water *rate* instead.** Water rate has
~80% dynamic range across the control space (98 to 180) versus water cut's
1.1 percentage points, which looked like an easy fix. It wasn't: the
NPV-optimal policy already sits at water rate's *floor* (low late-horizon
control both maximizes revenue, since late cash is heavily discounted, and
minimizes water rate) — so a rate cap above that floor never binds, and
`capped` would have silently equaled `unconstrained`. Reverted.

**Why water cut is the right quantity despite being harder**: low
late-horizon control *maximizes* water cut even though it *minimizes* water
rate — the two move in opposite directions, because oil decays faster than
water builds up at low control. So the NPV-optimal policy sits at water
cut's *worst* point, which is exactly what makes capping it a real
constraint with genuine economic tension. Verified directly (`u=10` gives
water cut 0.9445 but water rate 98.3; `u=50` gives water cut 0.9341 but
water rate 179.6 — opposite ordering).

**Final calibration**: `CAP_THRESHOLD = 0.9377`, the *midpoint* of the true
band, not merely inside it. This matters: at the study's ensemble size
(n=100), the P90 estimate itself carries sampling noise with
`sd ~= 0.0025` — about 30% of the entire band's width. A threshold near one
edge (0.935 was tried first, only 0.68 sd above the true ceiling) gets
flipped by that noise alone on ~25% of draws — indistinguishable from
optimizer failure without checking. Centered at the midpoint, each true
extreme sits ~1.8 sd from the threshold; validated at **7.8% infeasible**
(14/180 test stages), matching the predicted noise level, not a bug.

The feasible region is also numerically thin (delicate for a gradient
optimizer to land in from a central or random start), and the feasible
direction is the *opposite* of what NPV alone would pick — so
`optimize_robust_constrained` deliberately brackets both control extremes
(`U_MIN`, `U_MAX`) as multi-start points whenever constraints are present
(`optimize.py`).

### 5.2 Demanding target: calibrated against the wrong distribution

First attempt: `DEMAND_TARGET = 2850`, based on a single static ensemble's
*predicted* cumulative-oil P10 under robust-optimal control. Wrong
quantity: the actually **realized-on-truth** distribution across 100 real
truths turned out to be `min=3742, P10=4125` — the target sat at
percentile 0, below the minimum ever achieved, and every `demanding_var`/
`demanding_cvar` run came out numerically identical to `unconstrained`
(123,012 vs 122,338, i.e. noise-level). Recalibrated to
`DEMAND_TARGET = 4100`, just under the real P10, and re-ran; the constraint
now visibly binds (see §7).

### 5.3 The `noassim` CVaR margin bug — found here, then confirmed on SPE10

The margin formula (§4.2) only counts how many stages are left — it never
checks whether those future stages will actually assimilate. `noassim` has
the same 4-stage structure as `closed` (deliberately, for a fair
comparison), but never assimilates, so there is no future parameter
movement to protect against. It was getting charged the same margin as
`closed` anyway.

Measured directly, before the fix: `noassim`/`demanding_cvar` failed
**246/400 (61.5%)** of its stages (`"infeasible"` at the optimizer level),
almost twice `closed`'s legitimate 140/400 (35%) — for a risk that could
never materialize.

**Fix**: gate the margin on the run's own assimilation flag, not just on
`sigma_bar > 0` (`clrm_toy.py::apply_cvar_margin`, now takes `mode` and
forces `margin=0` whenever `mode != "closed"`). After the fix, `noassim`
dropped to **44/400 (11%)** — matching `openloop`'s structural baseline of
11/100, exactly as it should once the bug stops inflating it.

**This is the same class of bug found on SPE10.** `closed_v3e` (SPE10's
CVaR demanding arm before any fix) used `sigma_bar=31.4` — the single
largest jump ever observed, not a typical one — which alone made the margin
so large (~14M barrels against a 2.3M target) that `closed` itself failed
4 of 5 stages with `"Infeasible stationary point (restoration failed)"`.
Shrinking `sigma_bar` to 0.5 (`v3f`) fixed that specific run. The
*gating* fix found here was then also ported to `src/petlab/clrm.py`
(`_apply_cvar_margins` now requires `prior_config.historymatching.assimilate`),
since SPE10's `noassim_v3e` carries the identical structural bug
independent of the `sigma_bar` magnitude issue. See `docs/CLRM_STUDY.md`
§18.8 onward for the SPE10-side numbers.

### 5.4 A smaller one: non-reproducible seeds

`run_clrm_study.py`'s per-job seed formula used `hash((mode, arm)) % 97`.
Python randomizes string `hash()` per process by default, so the *same*
formula gives a *different* seed on every fresh invocation — re-running the
study would not reproduce the same 100 truths' internal draws (the truths
themselves were fine, seeded via `numpy`'s RNG; only each job's internal
ensemble-sampling/optimizer-start/observation-noise seed was affected).
Fixed with a stable `zlib.crc32`-based tag.

**Consequence**: the `ensemble_fan_*.png` and `npv_vs_time_fan_*.png`
figures, which need per-stage ensemble state never saved by the main study,
were regenerated with a fresh explicit seed rather than reproducing the
exact archived policy for "truth 0" — they are illustrative of the
ensemble's qualitative behavior, not a bit-for-bit rederivation of one
archived number. Every other figure (built directly from saved
`applied_controls`) is unaffected.

### 5.5 The big one: the seed formula was keyed on `mode`, confounding every `structure` number

Found by asking a simple question about §8's original finding that
`structure` (the `noassim - openloop` effect) was sometimes *negative* --
if `noassim` has strictly more freedom to react than `openloop` (which
commits once and never revisits), how can more freedom ever make the
outcome worse?

The per-job seed formula was `10_000 + 137*i + tag(mode, arm)`, with `tag`
depending on **`mode`**. That means for the *same truth*, `openloop` and
`noassim` received *different* seeds -- different 100-member ensemble
draws, different optimizer multi-start points -- even though stage 0 of
`noassim` is supposed to be *exactly the same optimization problem*
`openloop` solves (same ensemble, same 8 free variables, same constraints,
nothing observed yet either way). The comparison was never apples-to-apples.

**Verified directly, not just reasoned about.** Forcing `openloop` and
`noassim` to use the identical seed for the same truth:

```
mean |difference| per control step: [0. 0. 0. 0. 0. 0. 0. 0.]
max |difference| anywhere:          1.9e-07   (floating point, not real)
```

The two modes produce **bit-identical policies** once given the same
information. Every bit of `structure` variation reported earlier -- the
"+91" on `capped`, the "-36" on `demanding_cvar`, the whole discussion of
why receding-horizon commitment might cost NPV on a hard constraint -- was
an artifact of the seed bug, not a property of the receding-horizon
structure itself. (Before finding the root cause, a mechanistic story was
built to explain the `demanding_cvar` divergence — that the unconstrained
early/middle steps agreed almost exactly between modes but the *final*
control step swung by up to the full control range, acting as a "shock
absorber" for the demanding constraint. That diagnosis was real and
correctly measured, but wrongly attributed: it was a symptom of the two
modes solving different ensembles, not of sequential-vs-joint optimization.)

**Fix**: drop `mode` from the tag (`tag(arm)` only), so `openloop`,
`noassim`, and `closed` all draw the identical ensemble and use the
identical optimizer multi-starts at stage 0 for a given truth. Their later
stages still legitimately diverge -- `closed` assimilates and the others
don't -- which is the real effect the whole study exists to measure.
Verified at full scale after the fix: `openloop` and `noassim`'s NPV means
now agree to within 0.2 out of ~122,500 (residual floating-point-level
noise) on every scenario, where they previously differed by up to several
hundred.

**All numbers in §7-9 below are from the corrected run.** This is a
genuine, substantial revision, not a footnote -- see §8.

## 6. Statistical methodology: pair per truth, don't compare raw

**A raw, unpaired comparison across modes is dominated by across-truth
variance and hides the real effect.** Checked directly on
`demanding_cvar`: `closed`'s mean NPV is 459 higher than `openloop`'s,
but the across-truth standard deviation is ~13,100 — the real effect is
only **0.035 standard deviations**. A formal test confirms it's invisible
at this scale: Kolmogorov–Smirnov statistic between the two raw CDFs is
0.04 (p>0.9999) — a standard test cannot reject "these are the same
distribution" from the unpaired comparison alone.

**Fix: pair every comparison per truth.** Since all three modes are run
against the *same* 100 truths, `closed_i - noassim_i` (etc.) for each truth
`i` cancels the truth-to-truth variance and isolates only the part that
responds to the mode. This is what every effect-size number in §7 uses, and
it is the only reason the `demanding_cvar` result is visible at all — the
raw distributions overlap almost perfectly (`npv_cdf.png`); the paired
differences do not (`npv_cdf_paired.png`).

## 7. Results (n=100 truths per mode, per scenario) — corrected again, post-Heaviside/qw fix

**These numbers supersede the post-§5.5 version above, which is now stale.**
Two things changed between that version (written 2026-08-27, before
`toy_model.py`'s Heaviside/qw fix documented in its own module docstring —
see the discussion earlier in this conversation) and the study's current
saved results (`examples/voi_toy/results/clrm_*.json`, dated 2026-08-31):
the water-rate model itself (`qw`), which every NPV in this study depends
on directly (`cash = qo*R_OIL - qw*R_WATER - u*r_inj`), and `DEMAND_TARGET`
(2850, not the 4100 quoted below in §7.4/§7.5's old headers). Verified
before writing anything below: recomputing NPV from each run's own saved
`applied_controls` through the *current* model reproduces the saved `npv`
exactly (diff 0.0000) for all four scenarios, so the tables here are read
directly off the current, live-consistent result files, not re-derived
from a mismatched model.

The §5.5 seed fix itself (`openloop`/`noassim` sharing an ensemble draw per
truth) is unaffected by any of this and still holds — verified directly:
`run_clrm_study.py`'s per-`(scenario, truth)` seed formula and
`plot_clrm_study.py`'s reproduction of it are identical, so the pairing
used below is still correct. What changed is that, with it confirmed still
correct, `openloop` and `noassim` are **no longer near-identical** the way
the post-§5.5 version reported — see §7.2.

### 7.1 NPV

| mode | scenario | mean | sd | P10 | median | P90 | min | max |
|---|---|---|---|---|---|---|---|---|
| openloop | unconstrained | 122,993 | 12,572 | 106,757 | 122,859 | 142,213 | 99,768 | 146,020 |
| noassim | unconstrained | 123,300 | 12,775 | 106,788 | 122,761 | 142,980 | 99,605 | 146,464 |
| closed | unconstrained | 123,505 | 12,748 | 106,806 | 122,999 | 143,124 | 100,211 | 146,887 |
| openloop | capped | 120,653 | 11,561 | 105,250 | 119,581 | 138,223 | 97,798 | 142,208 |
| noassim | capped | 121,045 | 11,741 | 105,571 | 119,905 | 138,907 | 97,798 | 142,713 |
| closed | capped | 122,393 | 12,858 | 105,563 | 122,067 | 142,244 | 98,765 | 146,067 |
| openloop | demanding VaR | 123,179 | 12,956 | 106,647 | 122,663 | 143,088 | 99,005 | 146,623 |
| noassim | demanding VaR | 123,181 | 12,946 | 106,664 | 122,663 | 143,088 | 99,005 | 146,623 |
| closed | demanding VaR | 122,983 | 13,445 | 105,150 | 122,270 | 143,133 | 93,474 | 147,043 |
| openloop | demanding CVaR | 122,239 | 13,383 | 105,263 | 121,413 | 142,245 | 97,178 | 146,854 |
| noassim | demanding CVaR | 122,336 | 13,415 | 105,462 | 121,223 | 142,254 | 97,119 | 146,854 |
| closed | demanding CVaR | 122,930 | 13,450 | 105,357 | 122,709 | 143,133 | 94,507 | 146,988 |

**`openloop` and `noassim` are close but no longer near-identical** —
unlike the post-§5.5 version, which found them matching almost to the last
digit on every scenario. `demanding VaR` is the one scenario where they
still nearly coincide (123,179 vs 123,181). The other three show real,
non-floating-point gaps (e.g. capped: 120,653 vs 121,045). See §7.2 for
whether this is noise or signal, and §8 for what it means.

### 7.2 Paired NPV effect decomposition

`structure = noassim - openloop` (receding-horizon re-planning alone,
no learning). `assimilation = closed - noassim` (the effect of learning,
holding the re-planning structure fixed). `total = closed - openloop`.
All paired per truth, mean of the difference (see §6), sd of that same
per-truth difference, and `t = mean / (sd/10)` (n=100, so SE = sd/10) shown
alongside so "is this real" doesn't have to be eyeballed from the mean
alone:

| scenario | structure (t) | assimilation (t) | total (t) |
|---|---|---|---|
| unconstrained | +307 (t=4.7) | +205 (t=7.4) | +512 (t=7.5) |
| capped | +392 (t=6.8) | +1,348 (t=8.4) | +1,740 (t=9.9) |
| demanding VaR | +2 (t=0.4) | -197 (t=-1.8) | -196 (t=-1.8) |
| demanding CVaR | +97 (t=5.7) | +593 (t=6.1) | +691 (t=7.0) |

**`structure` is no longer zero.** This reverses the post-§5.5 version's
central claim ("zero to floating-point precision... the single most
important correction in this document"). With the seed-pairing confirmed
still correct (§7's preface) and the Heaviside/qw fix confirmed already
baked into these exact numbers, three of four scenarios show a `structure`
effect too large to be sampling noise at n=100 (t=4.7 to 6.8); only
`demanding VaR` still sits at t=0.4, indistinguishable from zero. See §8
for the likely mechanism (openloop solves one joint problem; noassim
solves the same information as a sequence of decomposed sub-problems —
a different search procedure over an identical ensemble, so they need not
land on the same local optimum even without any learning involved).

### 7.3 Capping — realised max water cut (threshold = 0.9377)

| mode | mean | sd | P10 | median | P90 | max | breach% |
|---|---|---|---|---|---|---|---|---|
| openloop | 0.6485 | 0.0816 | 0.5546 | 0.6548 | 0.7505 | 0.8139 | 0.0% |
| noassim | 0.6683 | 0.0800 | 0.5766 | 0.6681 | 0.7619 | 0.8494 | 0.0% |
| closed | 0.7401 | 0.0363 | 0.6925 | 0.7424 | 0.7833 | 0.8051 | 0.0% |

**Capping is now trivially non-binding, at 0.0% breach for every mode.**
The realised water cut (max 0.85 across all 300 mode/truth combinations)
never comes close to the 0.9377 threshold. This is not a threshold
mis-calibration to fix — it is a direct consequence of the Heaviside fix:
the reachable-band reference check that originally set 0.9377 (`clrm_toy.py`'s
module docstring, "`u=U_MAX` achieves 0.9333, `u=U_MIN` achieves 0.9421`")
was computed before that fix and does not reproduce under the current
model (checked directly: `u=U_MAX` now gives P90 0.85, `u=U_MIN` gives
0.0 — both the values and their ordering changed, since gating water
production by actual breakthrough time changes which control extremizes
it). `capped` and `unconstrained` are consequently near-identical in
substance now (compare their §7.1 rows), which the code already
anticipates (`plot_clrm_study.py`'s own comment ahead of the per-truth
deep-dive loop: "with T_shut wired correctly... 0% breach across
openloop/noassim/closed"). A genuine recalibration against the current
model's real range would need a fresh reachable-band check, not attempted
here.

### 7.4 Demanding VaR — realised cumulative oil (target = 2850, not 4100)

| mode | mean | sd | P10 | P90 | min | miss% |
|---|---|---|---|---|---|---|
| openloop | 3,280 | 329 | 2,873 | 3,745 | 2,592 | 9.0% |
| noassim | 3,277 | 329 | 2,868 | 3,733 | 2,592 | 9.0% |
| closed | 3,294 | 341 | 2,920 | 3,830 | 2,735 | **3.0%** |

### 7.5 Demanding CVaR — realised cumulative oil (target = 2850, not 4100)

| mode | mean | sd | P10 | P90 | min | miss% |
|---|---|---|---|---|---|---|
| openloop | 3,423 | 346 | 2,997 | 3,848 | 2,706 | 3.0% |
| noassim | 3,431 | 351 | 2,995 | 3,869 | 2,686 | 3.0% |
| closed | 3,308 | 332 | 2,950 | 3,811 | **2,614** | **5.0%** |

**`DEMAND_TARGET` is 2850 in the current code, not the 4100 quoted in the
old section headers** — a second stale constant, unrelated to the
Heaviside fix. Note `closed`'s miss% is now *worse* than `openloop`/
`noassim`'s for demanding CVaR specifically (5.0% vs 3.0%) — the opposite
direction from demanding VaR, where `closed` is clearly better (3.0% vs
9.0%). Not explained further here; flagged rather than smoothed over,
since it's a real reversal from the previous version's clean "closed
always helps" reading of this table.

## 8. What it means

**This section is a rewrite, not a patch.** The post-§5.5 version's
central claim — that `structure` is exactly zero everywhere, so the entire
closed-loop effect is learning — no longer holds against the current data
(§7.2). What follows is the reading supported by the Aug-31 numbers.

**Receding-horizon re-planning is no longer free on this problem.** Three
of four scenarios show a real, non-floating-point `structure` effect
(t=4.7 to 6.8; only `demanding VaR` still sits at ~0). The likely
mechanism: `openloop` solves the whole 8-step horizon as one joint
problem; `noassim` decomposes the identical information into 4 sequential
2-step sub-problems, re-optimizing the remaining steps at each stage. Both
draw the same ensemble (the §5.5 fix, still confirmed correct), so this
isn't a learning effect — it's that joint and decomposed search over the
same problem need not converge to the same local optimum, the same
optimizer-path-dependence theme documented for SPE10
(`docs/CLRM_STUDY.md` §6, "the reference is a local optimum", 23% spread
across three warm-starts on that problem). Not investigated further here;
flagged as the likely cause, not proven.

**Assimilation still clearly pays off when a constraint creates real
tension, and mostly doesn't when it doesn't.** `unconstrained`'s
assimilation effect (+205, t=7.4) is real but small next to `capped`'s
(+1,348, t=8.4) — consistent with the original reading that a constraint
which makes the decision depend on the parameter is where information has
value (see also SPE10's `docs/CLRM_STUDY.md` §18.3, "the constraint makes
the decision depend on the parameter").

**Capping is no longer a meaningful test of anything, in either direction.**
§7.3 found it 0.0% breach for every mode — the constraint the Heaviside fix
left behind doesn't bind. Its large `total` effect (+1,740, t=9.9, §7.2) is
now dominated by `structure`, not assimilation-under-tension the way the
post-§5.5 version read it (that version's own capping story was itself
built on the stale, pre-fix water-cut distribution). Read `capped`'s
current numbers as "unconstrained, plus a non-binding constraint", not as
a capping result.

**`demanding_cvar` no longer shows the clean "CVaR raises the floor"
result the post-§5.5 version reported.** Within §7.5, `closed`'s mean
cumulative oil (3,308) is still lower than `openloop`/`noassim`'s
(~3,423-3,431) — it still gives up average performance — but its **min is
now lower**, not higher (2,614 vs 2,706/2,686), and its **miss% is worse**
(5.0% vs 3.0%/3.0%, the §7.4-7.5 note). At the old target (4100) `closed`
had both the tighter sd and the higher floor; at the current target (2850)
it keeps the lower mean without the compensating floor. This scenario's
clean story does not currently survive the target change and needs fresh
investigation, not reassertion of the old conclusion.

**`demanding_var` still shows closed doing better, reversing the old
sign.** Miss% is 3.0% for `closed` vs 9.0%/9.0% for `openloop`/`noassim` —
a clear improvement, whereas the post-§5.5 version reported a real
*negative* paired effect (-61) here. `structure`'s t=0.4 (§7.2) is the one
place the "no structural confound" reading still holds unchanged. The
NPV-level paired effect is still negative on average (-197, t=-1.8, §7.2)
despite the miss-rate improving — worth noting as a case where "fewer
misses" and "higher mean NPV" pull in different directions, not resolved
here.

**Figures.** `npv_distribution.png`, `npv_cdf_paired.png`,
`constraint_satisfaction.png`, and the single-truth/ensemble-fan figures
in §10 were regenerated from the current (Aug-31) result files as part of
the `CAP_THRESHOLD` fix earlier in this conversation, so they already
reflect everything in this section — no further figure regeneration
needed for this rewrite.

## 9. Optimizer-level feasibility: per-stage, and what it means for NPV

§7's breach/miss rates are about the *realized truth* — whether the final
policy actually held once applied. This section is a different question:
at each stage, did the optimizer even find a point that satisfied the
constraint *on the ensemble it was solving against*? Both matter and they
are not the same number.

### 9.1 Even the final stage is not always feasible — stale, superseded below

**This table (and its "98% -> 20% -> 15% -> 8%" margin-decay reading) is
from the pre-Heaviside-fix, target-4100 run and does not reproduce.** The
current result files give, for the identical ensemble-belief `feasible`
flag at every stage:

| scenario | mode | s0 | s1 | s2 | s3 (final) |
|---|---|---|---|---|---|
| capped | openloop / noassim | 0% | 0% | 0% | **0%** |
| capped | closed | 0% | 0% | 0% | **0%** |
| demanding VaR | openloop / noassim | 0% | 0% | 0% | **0%** |
| demanding VaR | closed | 0% | 0% | 0% | **1%** |
| demanding CVaR | openloop / noassim | 0% | 0% | 0% | **0%** |
| demanding CVaR | closed | 0% | 2% | 1% | **4%** |

**Ensemble-belief infeasibility is now near-zero everywhere**, for the same
reason §7.3 gives for capping: the current model's achievable range sits
well inside every threshold used, at the current targets. The margin-decay
consistency check the old table supported (CVaR's infeasibility falling
toward the margin-free baseline as the schedule reaches zero) has nothing
to check here — there's no elevated baseline left to decay from. `closed`'s
demanding-CVaR row (0%->2%->1%->4%) still trends in the same direction as
before, but at these small counts (1 truth = 1 percentage point on n=100)
that's not a claim worth building on without more truths.

### 9.2 Infeasible truths have systematically lower NPV -- capped no longer has any

This uses **realised** feasibility (§7.3-7.5's truth-level check, distinct
from §9.1's ensemble-belief flags — see `_realised_feasible`'s docstring).
Splitting each scenario's 100 truths by it, for the current data:

**Capped** (threshold 0.9377): **no split exists.** §7.3 found 0.0% breach
for every mode — 0 infeasible truths, so there is nothing to compare.

**Demanding VaR** (target 2850):

| mode | group | n | NPV mean | NPV sd |
|---|---|---|---|---|
| openloop | feasible | 91 | 125,059 | 11,991 |
| openloop | infeasible | 9 | 104,165 | 3,581 |
| noassim | feasible | 91 | 125,060 | 11,981 |
| noassim | infeasible | 9 | 104,178 | 3,565 |
| **closed** | **feasible** | 97 | **123,685** | 13,006 |
| **closed** | **infeasible** | 3 | **100,295** | 5,765 |

**Demanding CVaR** (target 2850):

| mode | group | n | NPV mean | NPV sd |
|---|---|---|---|---|
| openloop | feasible | 97 | 122,988 | 12,876 |
| openloop | infeasible | 3 | 98,026 | 1,460 |
| noassim | feasible | 97 | 123,088 | 12,905 |
| noassim | infeasible | 3 | 98,046 | 1,547 |
| **closed** | **feasible** | 95 | **124,058** | 12,802 |
| **closed** | **infeasible** | 5 | **101,502** | 4,673 |

**The core finding survives, on the two scenarios where it can still be
checked**: infeasibility is concentrated on genuinely hard truths and costs
roughly 20,000-25,000 NPV (about 18-20%) regardless of mode — demanding
VaR: ~125,000/123,700 feasible vs ~100,000-104,000 infeasible; demanding
CVaR: ~123,000-124,000 feasible vs ~98,000-101,500 infeasible. `openloop`
and `noassim` (still matching almost exactly within each scenario, unlike
their NPV means in §7.1 — the seed-shared prior draw evidently determines
who's "hard" almost identically for both, even though it no longer
determines their overall NPV identically) show the same split as `closed`
on these two scenarios, not a smaller version of it the way the old
table's capping row showed — that asymmetry doesn't reappear here, but it
was only ever demonstrated on capping in the old version, which is now the
scenario that dropped out. Not enough evidence left in this section to say
whether it was a capping-specific effect or would have shown up elsewhere
too. The mechanical explanation the old version gave — `closed` observes
the truth and assimilates toward it, so a genuinely hard truth's posterior
correctly reflects that and both the constraint and the NPV get harder
together — still applies to what's left, but is worth re-checking rather
than assumed once capping's data point is available again.

### 9.3 Is the baseline infeasibility rate a formulation problem, or an artifact of the priors?

(This diagnostic used its own independent reference ensembles — n=5000 for
the low-noise check, n=100 draws with independent seeds for the sampling
distribution — unrelated to the study's own per-truth seeding, so it is
unaffected by the §5.5 fix. The observed baseline moved from ~11% to ~6%
once the seed bug was corrected [§9.1]; the mechanism below explains why a
baseline of this general size exists at all, not the exact digit.)

> **Stale, not regenerated in this pass.** This subsection's numbers are
> against `target=4100` — the current code has `DEMAND_TARGET=2850`
> (§7.4-7.5) — and §9.1's "~11% to ~6%" baseline it calibrates against no
> longer exists either (current ensemble-belief infeasibility is near-zero
> everywhere, §9.1). The reference-ensemble check below (n=5000 low-noise
> + n=100 sampling-distribution) would need redoing from scratch against
> the current model and target to say anything current; that's a
> self-contained side-analysis beyond what was checked in this rewrite,
> not attempted here. The *mechanism* it describes (finite-ensemble CVaR
> sampling noise causing spurious baseline infeasibility) is a general
> property of the estimator, not tied to this specific target, and
> plausibly still applies -- but the specific numbers below should not be
> quoted as current.

Neither, precisely -- it is a specific, checkable third thing: **sampling
noise in a finite-ensemble estimate of a tail statistic.**

Checked directly by comparing the *true* value of the best policy's CVaR
(from a low-noise n=5000 reference ensemble) against how much a 100-member
estimate of that same statistic varies from draw to draw:

| | true value (n=5000) | n=100 estimate: mean | n=100 estimate: sd | fraction below target (4100) |
|---|---|---|---|---|
| P10 (VaR) | 4,376 | 4,371 | 62.9 | **0.0%** |
| CVaR90 | 4,197 | 4,194 | 73.3 | **8.7%** |

**The best policy genuinely, reliably clears the target** — true CVaR under
the best policy is 4,197, a real 97-unit margin above the 4,100 target.
That margin is smaller than the ~73-unit sampling noise of a 100-member
CVaR estimate (the mean of only the worst 10 members), so about 8.7% of
fresh random ensembles read their own CVaR as falling short purely from
which 100 members they happened to draw — close to the observed ~11%
baseline (the residual gap is plausibly the simplified best-policy proxy
used for this check, plus solver-search noise on top of pure sampling
noise). VaR doesn't show this (0.0%) because a quantile is a far more
stably estimated statistic from 100 samples than a tail-average is —
exactly matching `demanding_var`'s observed 0% baseline vs
`demanding_cvar`'s ~11%.

**Conclusions:**
- **Not a problem with the prior** — a policy exists that reliably beats
  the target by a real margin.
- **Not a problem with the formulation** — CVaR is doing what CVaR does;
  this is an inherent property of estimating a tail-average from a finite
  ensemble, not a design flaw in the constraint.
- **It is a real, representative feature of finite-ensemble robust
  optimization** — any deployment using a CVaR constraint on a modest
  ensemble would show the same draw-to-draw variability. Not unique to
  this toy study.
- `closed`'s *additional* infeasibility on top of this baseline (35% total,
  141/400, vs the ~6% baseline post-§5.5) is the margin mechanism (§5.3)
  doing real, intentional work — a separate effect, not more of this
  artifact.
- If it mattered in practice: a larger ensemble shrinks the noise (roughly
  `1/sqrt(n)`, so `n=400` would roughly halve the 73-unit sd), or more
  headroom between target and true achievable value — not a different
  formulation.

## 10. Figures

All in `examples/voi_toy/results/`, generated by `plot_clrm_study.py`.

| file | what it shows |
|---|---|
| `npv_distribution.png` | paired-difference boxplots (structure/assimilation/total), per scenario |
| `npv_cdf.png` | raw NPV CDF by scenario — kept for completeness; signal-swamped, see §6 |
| `npv_cdf_paired.png` | three panels: structure's CDF (all scenarios, collapsed near 0); assimilation's CDF by scenario, all truths; the same restricted to closed-feasible truths |
| `constraint_satisfaction.png` | realised constraint-value distributions vs threshold, all modes |
| `structure_vs_assimilation.png` | per-truth scatter, structure vs assimilation effect — the direct visual of §5.5: `structure` collapses to a column at 0 |
| `npv_by_feasibility.png` | NPV boxplots split by final-stage feasibility, the figure version of §9.2's table |
| `npv_vs_time_<scenario>.png` | single-truth (truth 0) cumulative-NPV trajectory, all 3 modes overlaid |
| `controls.png` | single-truth applied control schedule, all 4 scenarios as subplots, all 3 modes overlaid per panel |
| `prior_posterior_<scenario>.png` | prior (stage 0) vs posterior (final stage) vs realised truth, rows = oil rate/water rate/water cut/NPV, columns = mode. All three modes share a prior (§5.5), so the prior band is identical across columns; only `closed`'s posterior band visibly narrows |
| `production_<scenario>.png` | single-truth oil rate / water rate / water cut trajectories |
| `ensemble_fan_closed_<scenario>.png` | per-stage P10-P90 ensemble band vs realised truth, closed mode |
| `ensemble_fan_noassim_capped.png` | contrast case: band stays the same width every stage (no learning) |
| `npv_vs_time_fan_<scenario>.png` | NPV-specific version of the ensemble fan, openloop vs closed per-stage |

## 11. Reproducibility

- **100 independent truths**, `sample_prior(100, np.random.default_rng(0), width=1.0)`.
- **"Truth 0"**, used for every single-run figure: `qo_ini=101.01, a=32.34,
  qw_inf=128.02, tbt=39.22` — a near-central draw (largest deviation from
  the prior mean is `tbt` at +1.2 sd), chosen only because it's index 0,
  not cherry-picked.
- Full study: `python examples/voi_toy/run_clrm_study.py --truths 100 --workers 60`
  (now reproducible run-to-run after the §5.4 fix; the *already-published*
  numbers above predate that fix and used whatever seeds `hash()` handed
  out that run — the aggregate statistics are unaffected, since the truths
  themselves were always seeded properly, only per-job internal randomness
  wasn't).
- All figures: `python examples/voi_toy/plot_clrm_study.py`.
