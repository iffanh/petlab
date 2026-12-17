"""Robust life-cycle optimisation for the Barros toy model.

The paper used EnOpt (an ensemble-gradient method) because that is what the
reservoir workflow uses. Here the model is analytic and cheap, so we use a
proper gradient-based optimiser with multi-start instead. That is deliberate:
this study exists to measure the *value of information*, and an optimiser that
only sometimes finds the optimum injects variance that is easily mistaken for
an information effect (a confound that bit the SPE10 study repeatedly). We
want the optimiser to be the reliable part.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from toy_model import N_CONTROL_STEPS, T_END, U_MAX, U_MIN, npv, robust_npv


def _bounds(n):
    return [(U_MIN, U_MAX)] * n


# --- shut-in-aware variants, used only by optimize_robust_constrained -----
# The trailing free variable, when `shutin=True`, is T_shut in [0, T_END]
# rather than a throttle setting in [U_MIN, U_MAX] -- every place that
# builds a start point or a bound list from scratch needs to know that.

def _bounds_shutin(n, shutin, min_shut=0.0, max_shut=None):
    if not shutin:
        return _bounds(n)
    hi = T_END if max_shut is None else max_shut
    return [(U_MIN, U_MAX)] * (n - 1) + [(min_shut, hi)]


def _fill_shutin(n, throttle_val, shutin, t_shut_val=T_END, min_shut=0.0, max_shut=None):
    if not shutin:
        return np.full(n, throttle_val)
    hi = T_END if max_shut is None else max_shut
    return np.concatenate([np.full(n - 1, throttle_val), [np.clip(t_shut_val, min_shut, hi)]])


def _random_start_shutin(rng, n, shutin, min_shut=0.0, max_shut=None):
    if not shutin:
        return rng.uniform(U_MIN, U_MAX, n)
    hi = T_END if max_shut is None else max_shut
    return np.concatenate([rng.uniform(U_MIN, U_MAX, n - 1), [rng.uniform(min_shut, hi) if hi > min_shut else min_shut]])


def _clip_warm_shutin(x0_warm, shutin, min_shut=0.0, max_shut=None):
    x0_warm = np.asarray(x0_warm, dtype=float)
    if not shutin:
        return np.clip(x0_warm, U_MIN, U_MAX)
    hi = T_END if max_shut is None else max_shut
    return np.concatenate([np.clip(x0_warm[:-1], U_MIN, U_MAX), [np.clip(x0_warm[-1], min_shut, hi)]])


def optimize_robust(ensemble: np.ndarray, n_steps: int = N_CONTROL_STEPS,
                    fixed_prefix: np.ndarray | None = None,
                    n_starts: int = 4, seed: int = 0, **npv_kw) -> tuple[np.ndarray, float]:
    """Maximise ensemble-mean NPV over the free control steps.

    ``fixed_prefix`` holds already-committed settings for the earlier control
    steps (the receding-horizon case): those are held fixed and only the
    remaining ``n_steps - len(fixed_prefix)`` are optimised.
    """
    k = 0 if fixed_prefix is None else len(fixed_prefix)
    n_free = n_steps - k
    if n_free <= 0:
        return np.asarray(fixed_prefix, dtype=float), robust_npv(fixed_prefix, ensemble, **npv_kw)

    def full(x):
        return np.concatenate([fixed_prefix, x]) if k else np.asarray(x)

    def neg(x):
        return -robust_npv(full(x), ensemble, **npv_kw)

    rng = np.random.default_rng(seed)
    starts = [np.full(n_free, 0.5 * (U_MIN + U_MAX))]
    starts += [rng.uniform(U_MIN, U_MAX, n_free) for _ in range(n_starts - 1)]

    best_x, best_f = None, np.inf
    for x0 in starts:
        r = minimize(neg, x0, method="L-BFGS-B", bounds=_bounds(n_free),
                     options={"maxiter": 500, "ftol": 1e-12, "gtol": 1e-10})
        if r.fun < best_f:
            best_x, best_f = r.x, r.fun
    return full(best_x), -best_f


def optimize_robust_constrained(ensemble: np.ndarray, constraints: list, n_steps: int = N_CONTROL_STEPS,
                                fixed_prefix: np.ndarray | None = None, n_starts: int = 4,
                                seed: int = 0, x0_warm: np.ndarray | None = None,
                                shutin: bool = False, min_shut: float = 0.0,
                                max_shut: float | None = None,
                                **npv_kw) -> tuple[np.ndarray, float, bool, str]:
    """Like :func:`optimize_robust`, but with general inequality constraints
    (``constraints``: callables ``g(full_u_vec) -> float``, feasible when
    ``>= 0``, matching petlab's own convention). Separate function rather
    than a parameter on ``optimize_robust`` so every existing caller
    (``voi.py``, ``prize_scan.py``, ``decision_sensitivity.py``) keeps its
    plain 2-tuple return untouched.

    ``shutin=True`` means the *last* free variable is not a throttle
    setting but the shut-in time T_shut in [min_shut, max_shut or T_END]
    (see toy_model.py's module docstring) -- `n_steps` must then be
    N_CONTROL_STEPS + 1 and it is the caller's job to ensure the shut-in
    slot is never included in `fixed_prefix` (it never should be: it stays
    free for the life of the run, only the throttle steps get committed
    stage by stage).

    ``min_shut`` defaults to 0.0 (T_shut free over the whole horizon, the
    right choice for a one-shot/stage-0 solve against an untouched prior).
    A receding-horizon caller revisiting T_shut at a later checkpoint must
    pass the current checkpoint time here -- without it, nothing stops the
    optimizer from picking a T_shut *before* the stage's own decision point,
    which retroactively zeroes production over an interval whose throttle is
    already fixed and (in every other sense) already committed. Found by
    inspecting a truth where this had actually happened: stage 3
    (checkpoint 60) chose T_shut=40, erasing 20 years of already-applied
    production from the objective it was being scored on.

    ``max_shut`` handles the mirror-image mistake that a naive ``min_shut``
    fix introduces: if an *earlier* stage already committed to shutting in
    at some T_shut <= the current checkpoint (the well is, as of now,
    already off), a plain ``min_shut = current checkpoint`` would force
    T_shut back *up* past that already-decided value -- reopening a well
    that was validly shut down stages ago, purely because this stage's
    lower bound outran it. Pin ``min_shut = max_shut =`` that already-
    committed value in that case so the shut-in decision is treated as
    frozen (like the throttle prefix), not re-litigated. Caught the same
    way as the min_shut bug: a truth where every stage agreed "shut at 40"
    until the last stage, whose bare min_shut=60 forced T_shut to 80,
    reopening 20 years of production that three prior stages had already
    and correctly decided to forgo.

    L-BFGS-B has no notion of a general constraint, so this switches to
    SLSQP whenever ``constraints`` is non-empty. Returns
    ``(u_full, predicted_npv, feasible, status)`` -- ``feasible`` and
    ``status`` matter here in a way they didn't for the unconstrained case:
    SLSQP can and does report a converged-but-infeasible point when the
    constraint set is too tight (see ``docs/CLRM_STUDY.md`` 18.8 for the
    SPE10 analog of exactly this failure mode).
    """
    k = 0 if fixed_prefix is None else len(fixed_prefix)
    n_free = n_steps - k
    if n_free <= 0:
        full = np.asarray(fixed_prefix, dtype=float)
        feasible = all(c(full) >= -1e-6 for c in constraints) if constraints else True
        return full, robust_npv(full, ensemble, **npv_kw), feasible, "n/a (no free steps)"

    def full(x):
        return np.concatenate([fixed_prefix, x]) if k else np.asarray(x)

    def neg(x):
        return -robust_npv(full(x), ensemble, **npv_kw)

    cons = [{"type": "ineq", "fun": (lambda x, c=c: c(full(x)))} for c in constraints]

    rng = np.random.default_rng(seed)
    starts = [_fill_shutin(n_free, 0.5 * (U_MIN + U_MAX), shutin, min_shut=min_shut, max_shut=max_shut)]
    if x0_warm is not None:
        starts.append(_clip_warm_shutin(x0_warm, shutin, min_shut=min_shut, max_shut=max_shut))
    if constraints:
        # A thin feasible region (the toy CLRM study's water-cut cap: the
        # reachable band is only ~0.01 wide) can leave SLSQP's local search
        # missing it entirely from a central or random start. The one start
        # this can't fix is a *capping*-style constraint whose feasible
        # direction is the opposite of what NPV alone would choose --
        # exactly the toy study's case, where high late-horizon control is
        # what satisfies the cap. Bracketing both extremes costs two cheap
        # extra evaluations and reliably lands at least one start inside
        # whichever direction turns out to be feasible.
        starts += [_fill_shutin(n_free, U_MAX, shutin, min_shut=min_shut, max_shut=max_shut),
                  _fill_shutin(n_free, U_MIN, shutin, min_shut=min_shut, max_shut=max_shut)]
        if shutin:
            # Shutting in is the *other* way to satisfy a cap, alongside
            # (or instead of) throttling -- a random start over a 9-d
            # nonconvex space is not reliable enough to discover "shut
            # early" on its own, so hint it explicitly: max throttle
            # (best oil while open) paired with candidate shut times.
            #
            # Densified from 3 candidates (0.25, 0.5, 0.75) to 9: with only
            # 3, SLSQP routinely failed outright on several of them
            # ("Inequality constraints incompatible", "Positive directional
            # derivative for line search") and converged in as few as 1-16
            # iterations on the survivor -- leaving T_shut effectively
            # picked by which bracket happened to survive, not by the
            # per-truth ensemble. Confirmed directly: capped's T_shut came
            # out bit-identical (40.0) on all 100 truths; demanding_var/cvar
            # collapsed to 3 shared values including a suspiciously exact
            # repeated 79.921875 across dozens of independent truths --
            # an optimizer-seeding artifact, not a real result.
            starts += [_fill_shutin(n_free, U_MAX, shutin, T_END * f, min_shut=min_shut, max_shut=max_shut)
                      for f in np.linspace(0.1, 0.9, 9)]
    # Random starts are additive, not a top-up to n_starts: the block above
    # already produces 6-7 deterministic starts for any constrained
    # problem, so `max(0, n_starts - len(starts))` used to evaluate to 0 --
    # zero random diversity ever ran for a constrained call, which is
    # exactly backwards (constrained problems are the ones most likely to
    # get stuck near a bracket seed and need the extra exploration).
    starts += [_random_start_shutin(rng, n_free, shutin, min_shut=min_shut, max_shut=max_shut)
              for _ in range(n_starts)]

    method = "SLSQP" if cons else "L-BFGS-B"
    best_x, best_f, best_feasible, best_status = None, np.inf, False, "no starts tried"
    for x0 in starts:
        r = minimize(neg, x0, method=method,
                     bounds=_bounds_shutin(n_free, shutin, min_shut=min_shut, max_shut=max_shut),
                     constraints=cons, options={"maxiter": 300, "ftol": 1e-10})
        feasible = all(c(full(r.x)) >= -1e-6 for c in constraints) if constraints else True
        better = best_x is None or (feasible and not best_feasible) or \
                 (feasible == best_feasible and r.fun < best_f)
        if better:
            best_x, best_f, best_feasible, best_status = r.x, r.fun, feasible, r.message
    return full(best_x), -best_f, best_feasible, best_status


def optimize_single(theta: np.ndarray, **kw) -> tuple[np.ndarray, float]:
    """Optimal control for one realisation -- used for the value of
    clairvoyance, and for the decision-sensitivity check (how much does the
    optimal strategy actually move across realisations?)."""
    return optimize_robust(np.atleast_2d(theta), **kw)


def steps_before(t_obs: float, n_steps: int = N_CONTROL_STEPS) -> int:
    """How many whole control steps are already committed by observation time
    ``t_obs``. Controls can only be revised at a step boundary, which is what
    produces the stepwise VOC decline in the paper's Fig. 7."""
    return int(np.clip(np.ceil(t_obs / (T_END / n_steps)), 0, n_steps))
