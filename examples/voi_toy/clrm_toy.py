"""Multi-stage receding-horizon CLRM loop for the Barros toy model --
openloop / noassim / closed, crossed with four constraint arms
(unconstrained, capped, demanding-VaR, demanding-CVaR). The SPE10 analog of
this file is ``src/petlab/clrm.py``; this one is small enough to read start
to finish.

Structure: the toy model's 8 piecewise control steps are split into 4 stages
of 2 steps each. Stage 0 optimizes the whole horizon against the untouched
prior (nothing has been observed yet -- matches SPE10's stage 0). Stages 1-3
each optionally observe the truth and assimilate (``closed``) or skip that
and just re-optimize the same prior (``noassim``) before re-solving the
remaining free steps; only that stage's 2 steps are then frozen as applied.
``openloop`` is a single shot: optimize everything once, apply it, never
revisit.

Constraint thresholds (picked from the unconstrained prior-optimal control's
own production spread, the same way SPE10's were):

  water-cut cap    = 0.9377  (NOT SPE10's 0.90 -- see below)
  cumulative-oil floor = 4100  (just under the *realized-on-truth* P10 of
                                 ~4125 across a real 100-truth unconstrained
                                 run -- NOT the ensemble-predicted P10 of a
                                 single static ensemble, which was ~2891 and
                                 turned out to be a different, much lower
                                 quantity: sitting at percentile 0 of what
                                 unconstrained control actually achieves, so
                                 the constraint never bound at all)

Water-cut cap is 0.9377, not SPE10's 0.90: trajectory-max water cut in this
model is set almost entirely by *which parameter draw* a member got (its own
breakthrough timing), and only weakly by the control. A low-noise (n=5000)
reference ensemble puts the true reachable band at [0.9333, 0.9421] -- u=U_MAX
(high late-horizon control) achieves 0.9333, u=U_MIN achieves 0.9421. A 0.90
cap is unsatisfiable by any policy.

0.9377 is the *midpoint* of that band, not just "inside" it, and that choice
is load-bearing: at the study's ensemble size (n=100), the P90 estimate
itself carries sampling noise with sd ~= 0.0025 -- about 30% of the entire
band's width. A threshold placed near one edge (0.935 was tried first, only
0.68 sd above the true ceiling) gets flipped by that noise alone on ~25% of
draws, which looks exactly like optimizer failure but isn't. Centered at the
midpoint, each true extreme sits ~1.8 sd from the threshold, so both
directions (high-u feasible, low-u infeasible) hold on the large majority of
draws while still leaving genuine, expected sampling-driven exceptions --
itself a realistic feature of any finite-ensemble robust constraint, not a
bug to chase to zero.

The band is also thin enough that the feasible region is a delicate sliver
for a gradient optimizer to land in from a central or random start -- and
the feasible direction is the *opposite* of what NPV alone would pick (low
late-horizon control maximizes revenue but also maximizes water cut, since
oil decays faster than water builds up at low control). So
``optimize_robust_constrained`` deliberately brackets both control extremes
as multi-start points (see ``optimize.py``) whenever constraints are
present, rather than relying on a central or random start to find it.

CVaR margin (Theorem 28): the raw ``(L_c/eps) * remaining * sigma_bar``
formula overshoots by 1-2 orders of magnitude here too, exactly as it did on
SPE10 (docs/CLRM_STUDY.md 18.8) -- using even a *median*, not maximum,
observed per-stage assimilation displacement (sigma_bar ~ 7.8) and a 90th
(not 100th) percentile Lipschitz estimate still produces a stage-0 margin of
~10,000 against a target of 2850, or a negative required water-cut cap.
Confirming the same failure mode on a completely different, independently
built model is useful evidence that this is a property of the formula as
applied here, not SPE10-specific noise. Pending a real fix, ``SIGMA_BAR`` is
picked the same pragmatic way as SPE10's `v3f` test: back-calculated to
produce a stage-0 margin that is a real but satisfiable fraction of the
constraint's own natural ensemble spread, not a literal physical
displacement measurement.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from petlab.historymatch.esmda import ESMDA  # noqa: E402
from petlab.objective import (  # noqa: E402
    robustness_measure, estimate_constraint_lipschitz, cvar_margin_schedule,
)

from optimize import optimize_robust_constrained  # noqa: E402
from toy_model import (  # noqa: E402
    N_CONTROL_STEPS, T_END, sample_prior, rates, rates_ensemble,
    water_cut_ensemble, cumulative_oil_ensemble, npv,
)

STAGE_STEPS = 2
N_STAGES = N_CONTROL_STEPS // STAGE_STEPS          # 4
STEP_DT = T_END / N_CONTROL_STEPS

CAP_THRESHOLD = 0.9377
DEMAND_TARGET = 2850.0
CONFIDENCE = 90.0

# Back-calculated, not measured -- see module docstring. Sized so the
# stage-0 margin sits inside each constraint's own observed ensemble spread
# rather than demanding something outside the model's reachable range.
SIGMA_BAR = {"demanding_cvar": 0.20}


def checkpoint_time(stage: int) -> float:
    """Time at which ``stage`` begins (i.e. how much horizon is already
    committed when this stage starts planning)."""
    return stage * STAGE_STEPS * STEP_DT


def build_constraints(arm: str) -> list[dict]:
    if arm == "unconstrained":
        return []
    if arm == "capped":
        return [{"kind": "capping", "value": CAP_THRESHOLD,
                 "robustness": {"type": "percentile", "value": CONFIDENCE}}]
    if arm == "demanding_var":
        return [{"kind": "demanding", "value": DEMAND_TARGET,
                 "robustness": {"type": "percentile", "value": CONFIDENCE}}]
    if arm == "demanding_cvar":
        return [{"kind": "demanding", "value": DEMAND_TARGET,
                 "robustness": {"type": "cvar", "value": CONFIDENCE}}]
    raise ValueError(f"unknown arm {arm!r}")


def _per_member_values(spec: dict, u_vec, ens: np.ndarray, t_start: float) -> np.ndarray:
    """Per-member measurement of the constrained quantity, sign-flipped for
    'demanding' (minimum) constraints so both kinds share the same
    '>= 0 feasible' normalization -- same convention as
    ``petlab.objective.evaluate_inequality``, including its sign-flip trap
    documented there (percentile must stay on the *pessimistic* side after
    the flip, which is why both arms below use the same 90, not 10)."""
    if spec["kind"] == "capping":
        # Evaluated only over the *remaining* horizon [t_start, T_END], not
        # from t=0 -- SPE10 18.1's lesson: a whole-horizon path constraint
        # has no backup for a violation already locked in by frozen past
        # controls, so charging it to a future stage that cannot fix it
        # produces spurious infeasibility.
        n_pts = max(2, int(round((T_END - t_start) / T_END * 161)))
        t = np.linspace(t_start, T_END, n_pts)
        return water_cut_ensemble(u_vec, ens, t).max(axis=1)
    # demanding: cumulative oil is monotone and naturally end-of-horizon, so
    # it already correctly reflects the frozen past -- no 'remaining' fix
    # needed, matching SPE10's FOPT (timestep: "last"). Integrated on the
    # default fine grid (401 points), not [0, T_END] -- trapezoidal
    # quadrature with only the two endpoints assumes qo(t) is linear
    # between them, which overestimates the true integral by ~34% for
    # this fast-early/flat-late decaying curve. Found and fixed after
    # comparing this function's output against the fine-grid one directly.
    final_oil = cumulative_oil_ensemble(u_vec, ens)[:, -1]
    return -final_oil


def constraint_target(spec: dict) -> float:
    return -spec["value"] if spec["kind"] == "demanding" else spec["value"]


def constraint_value(spec: dict, u_vec, ens: np.ndarray, t_start: float = 0.0) -> float:
    """Normalized constraint value, feasible when >= 0."""
    values = _per_member_values(spec, u_vec, ens, t_start)
    measured = robustness_measure(values, spec["robustness"])
    target = constraint_target(spec)
    return (target - spec.get("margin", 0.0) - measured) / abs(target)


def apply_cvar_margin(mode: str, arm: str, spec: dict, u_vec, ens: np.ndarray, t_start: float,
                      stage_idx: int) -> tuple[float, float]:
    """Theorem 28's margin, mutating ``spec['margin']`` in place. Returns
    ``(margin, L_c)`` for diagnostics. No-op (margin 0) for VaR constraints,
    arms with no configured ``SIGMA_BAR``, or -- and this is the fix for the
    exact bug found on SPE10 (docs/CLRM_STUDY.md 18.8's noassim result) --
    any mode that never assimilates.

    The margin pre-pays for future ES-MDA parameter movement. ``noassim``
    has the same multi-stage structure as ``closed`` (same n_stages, so the
    same formula would compute the same nonzero remaining-stages count) but
    never actually assimilates, so there is no future movement to protect
    against. Charging it anyway was measured directly here before this fix:
    noassim failed 246/400 stages (61.5%) vs closed's 140/400 (35%), on the
    exact same target -- almost twice the damage for a risk that could never
    materialize. Gating on ``mode`` is the correct fix (rather than shrinking
    ``sigma_bar`` further, which was tried on SPE10 first and only reduces
    the damage without removing its cause)."""
    sigma_bar = SIGMA_BAR.get(arm, 0.0)
    if mode != "closed" or sigma_bar <= 0.0 or spec.get("robustness", {}).get("type") != "cvar":
        spec["margin"] = 0.0
        return 0.0, 0.0
    values = _per_member_values(spec, u_vec, ens, t_start)
    lc = estimate_constraint_lipschitz(values, ens, quantile=90.0)
    remaining = N_STAGES - 1 - stage_idx
    margin = cvar_margin_schedule(lc, spec["robustness"]["value"], N_STAGES, stage_idx, sigma_bar)
    spec["margin"] = margin
    return margin, lc


@dataclass
class ToyCLRMConfig:
    n_ensemble: int = 100
    prior_width: float = 1.0
    obs_rel_error: float = 0.05
    obs_abs_floor: float = 1.0
    n_starts: int = 4


def _obs_sd(d: np.ndarray, cfg: ToyCLRMConfig) -> np.ndarray:
    return np.maximum(cfg.obs_rel_error * np.abs(d), cfg.obs_abs_floor)


def run_arm(mode: str, arm: str, truth: np.ndarray, cfg: ToyCLRMConfig, seed: int,
           trace: list | None = None) -> dict:
    """``mode`` in {"openloop", "noassim", "closed"}.

    ``trace``, if given a list, gets one dict appended per stage holding: the
    ensemble's oil/water-rate prediction under that stage's just-decided
    policy (``t``, ``qo`` shape (Ne, Nt), ``qw`` shape (Ne, Nt)) -- the raw
    material for an ensemble-fan plot (SPE10's ``ensemble_fan_s*.png``); the
    parameter ensemble itself that produced it (``ens``, shape (Ne, 4):
    qo_ini, a, qw_inf, tbt), so the *cause* of any fan-width change is
    inspectable too, not just its effect on rates; and the policy itself
    (``u``, shape (N_CONTROL_STEPS,)) so the realised truth's own trajectory
    under that same policy can be overlaid. ``None`` (default) skips this;
    every study run uses the default, since 1200 traced runs
    would be enormous and no plot needs more than one."""
    rng = np.random.default_rng(seed)
    initial_prior = sample_prior(cfg.n_ensemble, rng, width=cfg.prior_width)
    constraints = build_constraints(arm)

    if mode == "openloop":
        cons_fns = [(lambda uv, s=s: constraint_value(s, uv, initial_prior, 0.0)) for s in constraints]
        u_full, pred, feasible, status = optimize_robust_constrained(
            initial_prior, cons_fns, n_steps=N_CONTROL_STEPS + 1, shutin=True,
            n_starts=cfg.n_starts, seed=seed)
        j = npv(u_full, truth)
        realised = [constraint_value(c, u_full, truth[None, :], 0.0) for c in constraints]
        if trace is not None:
            t = np.linspace(0.0, T_END, 161)
            qo, qw = rates_ensemble(u_full, initial_prior, t)
            trace.append(dict(stage=0, t=t, qo=qo, qw=qw, ens=initial_prior.copy(), u=u_full.copy()))
        return dict(mode=mode, arm=arm, seed=seed, applied_controls=u_full.tolist(),
                    npv=float(j), stages=[dict(
                        stage=0, predicted=float(pred), feasible=bool(feasible),
                        termination=status, margin=0.0, lipschitz=0.0,
                        realised_violation=[max(0.0, -v) for v in realised])])

    ens = initial_prior
    fixed_prefix = np.empty(0)
    u_full = np.full(N_CONTROL_STEPS + 1, 0.5 * (30.0))  # placeholder full vector, overwritten stage 0
    obs_times: list[float] = []
    obs_vals: list[np.ndarray] = []
    stages_log = []

    for stage in range(N_STAGES):
        t_start = checkpoint_time(stage)

        if mode == "closed" and stage > 0:
            t_new = t_start
            qo_t, qw_t = rates(u_full, truth, np.array([t_new]))
            d_new = np.array([qo_t[0], qw_t[0]])
            d_new = d_new + rng.normal(0.0, _obs_sd(d_new, cfg))
            obs_times.append(t_new)
            obs_vals.append(d_new)

            d_obs = np.concatenate(obs_vals)
            qo_p, qw_p = rates_ensemble(u_full, initial_prior, np.array(obs_times))
            g = np.empty((initial_prior.shape[0], 2 * len(obs_times)))
            g[:, 0::2] = qo_p
            g[:, 1::2] = qw_p
            cd = _obs_sd(d_obs, cfg) ** 2
            es = ESMDA(m=initial_prior, g_obs=d_obs, cd=cd, rng=rng)
            ens = es.update(initial_prior, g, alpha=1.0)
            ens = np.clip(ens, [1.0, 1.0, 0.0, 1.0], np.inf)
        # noassim: `ens` stays `initial_prior`, untouched, every stage.

        stage_constraints = [dict(c) for c in constraints]  # per-stage copy, mirrors clrm.py
        margins, lcs = [], []
        for spec in stage_constraints:
            m, lc = apply_cvar_margin(mode, arm, spec, u_full, ens, t_start, stage)
            margins.append(m); lcs.append(lc)

        cons_fns = [(lambda uv, s=s: constraint_value(s, uv, ens, t_start)) for s in stage_constraints]
        x0_warm = u_full[stage * STAGE_STEPS:] if stage > 0 else None
        # T_shut can never be revised to before t_start (that would
        # retroactively zero already-committed production -- see
        # optimize.py's min_shut docstring). But if a *previous* stage
        # already committed to shutting in at or before t_start, the well
        # is, as of now, already off -- min_shut=t_start alone would drag
        # that back open. Freeze T_shut at its already-decided value
        # instead of re-litigating it, exactly like the throttle prefix.
        prev_t_shut = u_full[-1] if stage > 0 else None
        if prev_t_shut is not None and prev_t_shut <= t_start + 1e-9:
            min_shut = max_shut = prev_t_shut
        else:
            min_shut, max_shut = t_start, None
        u_full, pred, feasible, status = optimize_robust_constrained(
            ens, cons_fns, n_steps=N_CONTROL_STEPS + 1, shutin=True,
            min_shut=min_shut, max_shut=max_shut,
            fixed_prefix=fixed_prefix, n_starts=cfg.n_starts,
            seed=seed + 97 * stage, x0_warm=x0_warm)

        fixed_prefix = u_full[:(stage + 1) * STAGE_STEPS]
        if trace is not None:
            t = np.linspace(0.0, T_END, 161)
            qo, qw = rates_ensemble(u_full, ens, t)
            trace.append(dict(stage=stage, t=t, qo=qo, qw=qw, ens=ens.copy(), u=u_full.copy()))
        realised = [constraint_value(s, u_full, truth[None, :], 0.0) for s in stage_constraints]
        stages_log.append(dict(
            stage=stage, checkpoint_years=t_start, predicted=float(pred),
            feasible=bool(feasible), termination=status,
            margin=margins, lipschitz=lcs,
            realised_violation=[max(0.0, -v) for v in realised]))

    j = npv(u_full, truth)
    return dict(mode=mode, arm=arm, seed=seed, applied_controls=u_full.tolist(),
                npv=float(j), stages=stages_log)
