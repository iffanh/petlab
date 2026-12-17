"""Default optimizer: the derivative-free trust-region filter method
("DFTR" in the thesis; ``py_trsqp``), model-based and typically needing far
fewer simulations than the other backends -- see
``petlab.optimization.extras`` for the rest.

``py_trsqp`` is developed separately from this repo and its API has moved on
since the numbers in most existing config JSON files
(``constants``/``options``) were tuned: the class is now ``DFTRFilter`` (not
``TrustRegionSQPFilter``), constants are a typed ``Constants`` dataclass with
different field names, and points are tracked in normalized coordinates
internally. ``_translate_constants`` maps what it can from the old
``gamma_0``/``eta_1``/``L_threshold``-style keys onto the new
``gamma0``/``epsilon_tol``/``lambda_th``-style ones so existing configs keep
working, rather than raising on an upstream rename; anything with no clear
new-side equivalent is dropped (there's no way to re-derive a value that
represents a different algorithmic step altogether).
"""

from __future__ import annotations

import math
from typing import Callable

from petlab.config import OptimizationConfig
from petlab.optimization.base import OptimizerResult

# old key -> new key. Old keys with no equivalent step in the current
# algorithm (`gamma_2`, `eta_1`, `kappa_vartheta`, `kappa_radius`,
# `kappa_mu`, `kappa_tmd`) are intentionally left out.
_CONSTANTS_RENAME = {
    "gamma_0": "gamma0",
    "gamma_1": "gamma1",
    "eta_2": "eta2",
    "mu": "mu",
    "gamma_vartheta": "gamma_vartheta",
    "init_radius": "init_radius",
    "stopping_radius": "min_radius",
    "L_threshold": "lambda_th",
}


def _translate_constants(constants: dict) -> dict:
    return {_CONSTANTS_RENAME[k]: v for k, v in constants.items() if k in _CONSTANTS_RENAME}


def optimize(
    cf: Callable,
    eqs: list[Callable],
    ineqs: list[Callable],
    x0: list[float],
    lb: list[float],
    ub: list[float],
    config: OptimizationConfig,
) -> OptimizerResult:
    from py_trsqp import DFTRFilter

    dftr = DFTRFilter(x0, cf=cf, ub=ub, lb=lb, eqcs=list(eqs), ineqcs=list(ineqs), constants=_translate_constants(config.constants))
    dftr.optimize(max_iter=config.max_iter, budget=config.options.get("budget"))

    history = {
        "f": [r.f for r in dftr.records],
        "x": [list(r.x) for r in dftr.records],
        "vartheta": [r.vartheta for r in dftr.records],
        "iteration_type": [r.it_type for r in dftr.records],
    }

    termination_status = getattr(dftr, "termination_status", "") or ""
    best = dftr.best
    if best is None:
        # The filter method never accepted an incumbent. With py_trsqp's
        # "fix restoration step" (2026-07-30) this should now only happen
        # when literally every evaluated point failed to produce a usable
        # objective value (`_update_best` only skips updating `self.best`
        # when `rec.f is None`) -- previously (the version this repo had
        # installed until now) it could also happen when no point
        # satisfied the configured constraints anywhere in the search
        # (e.g. a robust inequality infeasible for the whole ensemble at
        # some stage), which crashed here on `None.x`. Still guard
        # defensively rather than trust that fully: fall back to the
        # least-infeasible evaluated point that has a real `f`, if any
        # exist (lowest `vartheta`, DFTR's own aggregate feasibility
        # measure, already exposed in `history` above; ties, or a missing
        # `vartheta`, broken by lowest `f`).
        usable = [r for r in dftr.records if r.f is not None and math.isfinite(r.f)]
        if not usable:
            # Known py_trsqp issue (as installed here, commit f71a8eb):
            # when x0 is already a critical/stationary point -- observed
            # happening when a warm-started x0 sits exactly on a control
            # bound, e.g. INJRATE at its ub -- the criticality step can
            # loop indefinitely, re-recording x0 itself with f=None every
            # time instead of ever producing a usable value. Detected by
            # every record sharing x0's own coordinates.
            #
            # "Critical point" is, definitionally, py_trsqp's own claim
            # that x0 already IS this stage's answer -- so hand it back
            # directly rather than raising. This does not skip evaluating
            # it against the real objective: `petlab.clrm` re-simulates
            # whatever `x_best` comes back against the *current* (possibly
            # since-updated by ES-MDA) ensemble regardless of how it was
            # obtained, immediately after this call returns -- so x0 still
            # gets a real, fresh objective value, just not one DFTR itself
            # could produce here. Temporary workaround pending an upstream
            # py_trsqp fix for the underlying loop.
            stuck_at_x0 = bool(dftr.records) and all(
                len(r.x) == len(x0) and all(math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9) for a, b in zip(r.x, x0))
                for r in dftr.records
            )
            if stuck_at_x0:
                return OptimizerResult(
                    x_best=list(x0),
                    f_best=float("nan"),
                    n_evaluations=dftr.problem.n_cf_evals,
                    history=history,
                    raw=dftr,
                    termination_status=(
                        f"py_trsqp stuck re-evaluating x0 as a critical point "
                        f"({len(dftr.records)} identical attempts, all f=None) -- returned x0 directly."
                    ),
                )

            for i, r in enumerate(dftr.records):
                print(f"[dftr debug] record {i}: x={list(r.x)} f={r.f!r} vartheta={r.vartheta!r} it_type={r.it_type!r}", flush=True)
            raise RuntimeError(
                f"DFTR finished with no incumbent and no evaluated point produced a usable objective value "
                f"({len(dftr.records)} record(s), all failed) -- check the simulator/constraint setup for this stage."
            )
        best = min(usable, key=lambda r: (r.vartheta if r.vartheta is not None else math.inf, r.f))
        vartheta_note = f"{best.vartheta:.4g}" if best.vartheta is not None else "unknown"
        termination_status = f"No feasible incumbent accepted -- returned least-infeasible evaluated point (vartheta={vartheta_note}). {termination_status}".strip()

    # `IterationRecord.x` (despite the internal parameter being named `xn`)
    # is already stored denormalized, in the original x0/lb/ub scale -- do
    # NOT run it through `problem.denormalize()` again (verified directly
    # against the installed package; an earlier version of this wrapper got
    # this wrong and produced badly out-of-bounds "best" points).
    x_best = list(best.x)

    return OptimizerResult(
        x_best=x_best,
        f_best=best.f,
        n_evaluations=dftr.problem.n_cf_evals,
        history=history,
        raw=dftr,
        termination_status=termination_status,
    )
