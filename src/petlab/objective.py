"""Objective (NPV / cashflow / immobile CO2) and constraint evaluation.

This is the "black box" from the thesis's Fig. 1.2: given a control vector
``x``, run the ensemble and return the objective plus equality/inequality
constraint values, all as robustness measures over the ensemble (expected
value by default; other measures -- percentile/min/max -- are configured
per-constraint, matching ``ci(x) = R^ci[Ci(x, w)]``).

Ported from ``optimize_ensemble.py``'s ``calculate_npv``/``cost_function``,
with the one-off CCS-study hacks (a CSV path loaded at import time, hardcoded
control-index pairs) turned into a declarative, config-driven "snap controls
to the nearest valid location" hook (``snap_controls_to_valid_locations``)
instead of being hardcoded into the general evaluator.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from petlab import ensemble
from petlab.config import ControlSpec, EnsembleConfig
from petlab.deck import DeckParser
from petlab.io import resample


# ---------------------------------------------------------------------------
# Units / cost functions
# ---------------------------------------------------------------------------

def get_unit(realization_path: str) -> str:
    is_metric, _ = DeckParser().keyword_search(realization_path, keyword="METRIC")
    return "METRIC" if is_metric else "FIELD"


NPV_PRICES = {
    "FIELD": dict(oil=80.0, gas=1.5, water_prod=10.0, water_inj=5.0, gas_inj=2.0),
    # $/sm3, converted from the FIELD $/stb, $/Mscf prices via 1 stb = 0.15899 sm3,
    # 1 Mscf = 28.316 sm3 (same conversion the original code used)
    "METRIC": dict(oil=503.185, gas=0.0529, water_prod=62.9, water_inj=31.5, gas_inj=0.353),
}


def npv_reference_years(summary: dict[str, dict[str, str]]) -> np.ndarray:
    """The shared time axis ``calculate_npv`` resamples every realization
    onto: the actual ``YEARS`` array of whichever realization has the
    *fewest* report steps. Every realization/truth run in a CLRM stage
    shares the same simulated horizon (just reached via a different number
    of adaptive-timestepping report steps), so the shortest realization's
    own span is guaranteed to be covered by every other realization's own
    span -- no extrapolation is ever needed. Exposed publicly so callers
    that need to plot ``calculate_npv``'s output against a correct years
    axis (e.g. NPV trajectory plots) use the exact same axis internally,
    rather than separately loading one realization's own ``YEARS.npy`` and
    slicing it to length ``tN`` -- that slice is *not* the same thing:
    realization A's own first ``tN`` (< len(A)) steps land at an earlier
    time than A's actual final time, since A needed extra steps to get
    there."""

    shortest = min(summary, key=lambda r: len(np.load(summary[r]["YEARS"])))
    return np.load(summary[shortest]["YEARS"])


def calculate_npv(summary: dict[str, dict[str, str]], is_success: list[bool], unit: str, discount_rate: float = 0.05) -> np.ndarray:
    """Per-realization NPV time series (``time x realization``): each entry
    is that report period's own discounted cashflow (not a running total --
    callers that want cumulative NPV, e.g. ``objective_value``, ``cumsum``
    this themselves). Discounted annually at ``discount_rate`` by *elapsed
    time in years*, not by report-step index.

    Every realization's own cashflow is resampled by actual elapsed time
    (via ``petlab.io.resample``, the same linear interpolation the fan
    charts use) onto ``npv_reference_years(summary)`` -- not by matching
    step *index* across realizations, since realizations can reach the same
    final time via different numbers of adaptive-timestepping report steps
    (an index and a year are not interchangeable). Any of
    FOPR/FWPR/FGPR/FGIR/FWIR missing from ``summary`` is treated as zero
    (some decks don't declare gas vectors, for instance)."""

    prices = NPV_PRICES[unit]
    years_ref = npv_reference_years(summary)

    npv_arr = []
    for real_name in summary:
        years = np.load(summary[real_name]["YEARS"])
        cashflow = np.zeros_like(years)

        for key, price, sign in [
            ("FOPR", prices["oil"], +1),
            ("FWPR", prices["water_prod"], -1),
            ("FGPR", prices["gas"], +1),
            ("FGIR", prices["gas_inj"], -1),
            ("FWIR", prices["water_inj"], -1),
        ]:
            if key in summary[real_name]:
                cashflow = cashflow + sign * price * np.load(summary[real_name][key])

        dy = np.diff(years, prepend=0)
        cashflow = cashflow * dy * 365

        cashflow_ref = resample(years_ref, years, cashflow)
        npv_arr.append(cashflow_ref / (1 + discount_rate) ** years_ref)

    return np.array(npv_arr).T  # shape: (len(years_ref), n_realizations)


def calculate_cashflow_last(summary: dict[str, dict[str, str]], is_success: list[bool], unit: str) -> np.ndarray:
    """Total net cash flow at the end of the run, per realization (used by
    the CO2-storage case studies where CAPEX/tax terms are lump sums, not
    rates -- see ``optimize_ensemble.calculate_net_cash_flow`` for the
    original, case-specific constants)."""

    cf = []
    for real_name, keys in summary.items():
        fopt = np.load(keys["FOPT"])[-1] if "FOPT" in keys else 0.0
        fwpt = np.load(keys["FWPT"])[-1] if "FWPT" in keys else 0.0
        cf.append(fopt * NPV_PRICES[unit]["oil"] - fwpt * NPV_PRICES[unit]["water_prod"])
    return np.array(cf)


def calculate_immobile_co2(summary: dict[str, dict[str, str]], is_success: list[bool], unit: str) -> np.ndarray:
    """Total immobile CO2 (tonnes) at the end of the run, from the ``FCGMI``
    summary vector (see thesis Ch. 5.2 / Article V)."""

    values = []
    for real_name, keys in summary.items():
        fcgmi = np.load(keys["FCGMI"])[-1]
        values.append(fcgmi * 30 * 44 / 1000)  # sm3 -> tonne
    return np.array(values)


COST_FUNCTIONS = {
    "NPV": calculate_npv,
    "NetCashFlow-Last": calculate_cashflow_last,
    "ImmobileCO2": calculate_immobile_co2,
}


def conditional_value_at_risk(values: np.ndarray, confidence: float) -> float:
    """``CVaR_{1-eps}[Z] = min_t { t + (1/eps) * E[(Z - t)_+] }`` over the
    ensemble's empirical measure, with ``eps = 1 - confidence/100``.

    This is the *average of the worst* ``eps`` fraction, not the quantile at
    that level -- it is strictly more conservative than the ``percentile``
    (Value-at-Risk) measure, and unlike VaR it is **Lipschitz in the
    measure**. That is the whole reason to prefer it here: a chance
    constraint built on an indicator is not continuous in the ensemble, so a
    bounded assimilation step does not bound the change in constraint
    satisfaction, and recursive feasibility can be destroyed by a single
    update. With CVaR the change is bounded by ``(L_c/eps) * W1(mu, nu)``,
    which is what lets a margin schedule pre-pay for the learning still to
    come (see :func:`cvar_margin_schedule`).

    The inner minimisation is exact: the objective is piecewise linear in
    ``t`` with kinks only at the sample values, so its minimum is attained at
    one of them and a direct scan is both exact and cheap at ensemble sizes.
    """

    values = np.asarray(values, dtype=float).ravel()
    eps = 1.0 - float(confidence) / 100.0
    if not 0.0 < eps <= 1.0:
        raise ValueError(f"CVaR confidence must be in [0, 100), got {confidence}")
    if values.size == 0:
        return float("nan")
    candidates = np.unique(values)
    scores = candidates + np.array([np.mean(np.maximum(values - t, 0.0)) for t in candidates]) / eps
    return float(np.min(scores))


def robustness_measure(values: np.ndarray, robustness: dict) -> float:
    kind = robustness.get("type", "average")
    if kind == "average":
        return float(np.mean(values))
    elif kind == "percentile":
        return float(np.percentile(values, robustness["value"]))
    elif kind == "cvar":
        return conditional_value_at_risk(values, robustness["value"])
    elif kind == "minimum":
        return float(np.min(values))
    elif kind == "maximum":
        return float(np.max(values))
    raise NotImplementedError(f"Robustness measure {kind!r} is not implemented")


def objective_value(config: EnsembleConfig, summary: dict[str, dict[str, str]], is_success: list[bool], unit: str) -> float:
    """The scalar value the optimizer minimizes: the negative robustness
    measure of the configured cost function (NPV etc. is to be *maximized*,
    so the sign is flipped for the minimizer)."""

    cost_fn = COST_FUNCTIONS[config.optimization.cost_function]
    values = cost_fn(summary, is_success, unit)
    if values.ndim == 2:  # a (time, realization) trajectory -> cumulative total per realization
        values = np.cumsum(values, axis=0)[-1, :]
    values = values[np.array(is_success)] if any(is_success) else values
    return -float(np.mean(values)) if len(values) else float("nan")


# ---------------------------------------------------------------------------
# Constraints
# ---------------------------------------------------------------------------

def _pick_timestep(vector: np.ndarray, spec: dict, years: np.ndarray | None = None) -> float:
    """Reduce a summary vector to the single number the constraint compares.

    ``"all"``  -- max over the whole horizon (a path constraint)
    ``"last"`` -- the end-of-horizon value (cumulatives, endpoint conditions)
    ``"remaining"`` -- max over ``t >= spec["from_year"]`` only.

    Use ``"remaining"`` for a path constraint in a receding/shrinking-horizon
    run. ``"all"`` re-evaluates the *already elapsed* part of the trajectory
    at every stage, and the controls covering that part are frozen -- so a
    member whose predicted history breaches the limit makes the stage
    infeasible with no action available to fix it, and no backup policy can
    exist (Assumption A4 fails). Worse, that elapsed period has actually been
    *measured*, so the ensemble's prediction of it is not uncertainty to
    guard against, it is error to be corrected.

    Measured on SPE10 (`closed_v2c_s1`, stage 3, `WWCT:PROD2 <= 0.9`): the
    truth's realised max over the frozen window was **0.243**, while 6 of 50
    members predicted **> 0.90** for that same observed period -- pushing the
    90% chance constraint past its allowance and emptying the feasible set,
    over a quantity nobody needed to predict. ``"remaining"`` asks the
    ensemble only about the future, which is the only part a control can
    still act on. A genuine breach in the realised past is a fact to report,
    not a constraint to optimise against -- ``petlab.clrm`` records it
    separately in ``StageDiagnostics.realised_constraint_violation``.

    ``from_year`` is written per stage by ``petlab.clrm``, never by hand.
    """

    if spec["timestep"] == "all":
        return float(np.max(vector))
    elif spec["timestep"] == "last":
        return float(vector[-1])
    elif spec["timestep"] == "remaining":
        start = spec.get("from_year")
        if start is None or years is None:
            return float(np.max(vector))
        mask = np.asarray(years) >= start - 1e-9
        return float(np.max(vector[mask])) if mask.any() else float(vector[-1])
    raise ValueError(f"'timestep' must be 'all', 'last' or 'remaining', found {spec['timestep']!r}")


def _summary_key_for(constraint_name: str, spec: dict) -> str:
    if "wellname" in spec:
        base = constraint_name.split(":")[0] if ":" in constraint_name else constraint_name
        return f"{base}:{spec['wellname']}"
    return constraint_name


def evaluate_inequality(constraint_name: str, spec: dict, summary: dict[str, dict[str, str]], is_success: list[bool]) -> float:
    """Evaluate one field/well summary-based inequality constraint (e.g.
    ``FWPT <= 1e6``, ``WWCT:PROD1 <= 0.95``), normalized so that ``>= 0``
    means feasible: ``(target - measured) / |target|``.

    ``FOPT``-style "must be at least this much" constraints are declared
    with ``spec["minimum"] = True`` and get the sign flipped before
    normalizing.

    **The sign flip happens before the robustness measure is applied**, which
    inverts what a percentile means. For a *capping* constraint
    (``c <= value``) at confidence ``1 - eps``, use
    ``percentile = 100*(1 - eps)`` -- the pessimistic upper tail, as
    expected. For a *demanding* constraint (``minimum: True``,
    ``c >= value``) the values are negated first, so the same intent needs
    the *complement*: ``percentile = 100*(1 - eps)`` still, but note it then
    selects the ``100*eps``-th percentile of the *original* quantity. Asking
    for ``percentile = 10`` on a demanding constraint silently selects the
    *optimistic* P90 and the constraint reads feasible when it is not --
    measured directly: an ``FOPT >= 2.30e6`` constraint on an ensemble with
    P10 = 2.17e6 and P90 = 2.63e6 reported ``+0.143`` (feasible) at
    ``percentile 10`` and ``-0.055`` (violated, correct) at ``percentile 90``.
    """

    key = _summary_key_for(constraint_name, spec)
    values = []
    for real_name, keys in summary.items():
        vector = np.load(keys[key])
        years = np.load(keys["YEARS"]) if "YEARS" in keys else None
        val = _pick_timestep(vector, spec, years)
        values.append(-val if spec.get("minimum") else val)

    values = np.array(values)
    if any(is_success):
        values = values[np.array(is_success)]
    measured = robustness_measure(values, spec["robustness"])
    target = -spec["value"] if spec.get("minimum") else spec["value"]
    # `margin` tightens the constraint by gamma (Theorem 28). It is written
    # per stage by `petlab.clrm`, never set by hand in a config file: the
    # schedule depends on how many stages of assimilation are still to come.
    return (target - spec.get("margin", 0.0) - measured) / abs(target)


def evaluate_constraints(config: EnsembleConfig, summary: dict[str, dict[str, str]], is_success: list[bool]) -> tuple[list[float], list[float]]:
    """Evaluate every active constraint in ``config.optimization.constraints``.
    Returns ``(equalities, inequalities)``, each normalized so the feasible
    region is ``== 0`` / ``>= 0``."""

    equalities: list[float] = []
    inequalities: list[float] = []

    for name, spec in config.optimization.constraints.items():
        if not spec.get("is_active", True):
            continue

        value = evaluate_inequality(name, spec, summary, is_success)

        if spec["type"] == "equality":
            equalities.append(value)
        elif spec["type"] == "inequality":
            inequalities.append(value)
        else:
            raise ValueError(f"Constraint type must be 'equality' or 'inequality', found {spec['type']!r}")

    return equalities, inequalities


def count_constraints(config: EnsembleConfig) -> tuple[int, int]:
    n_eq = sum(1 for s in config.optimization.constraints.values() if s.get("is_active", True) and s["type"] == "equality")
    n_ineq = sum(1 for s in config.optimization.constraints.values() if s.get("is_active", True) and s["type"] == "inequality")
    return n_eq, n_ineq



def estimate_constraint_lipschitz(constraint_values: np.ndarray, parameters: np.ndarray,
                                  quantile: float = 100.0) -> float:
    """Estimate ``L_c``, the Lipschitz constant of a constraint output in the
    uncertain parameter, from the ensemble it was already evaluated on:
    ``max_ij |c_i - c_j| / ||w_i - w_j||``.

    The theory leaves ``L_c`` finite but uncomputed; this turns the margin
    schedule from a structural statement into a number. ``quantile < 100``
    reads a high quantile of the pairwise slopes instead of the maximum,
    which is less hostage to a single outlying pair -- at the cost of no
    longer being an upper bound, so the resulting margin is indicative
    rather than certified.
    """

    c = np.asarray(constraint_values, dtype=float).ravel()
    m = np.atleast_2d(np.asarray(parameters, dtype=float))
    if c.size < 2:
        return 0.0
    dc = np.abs(c[:, None] - c[None, :])
    dw = np.linalg.norm(m[:, None, :] - m[None, :, :], axis=2)
    iu = np.triu_indices(c.size, k=1)
    dc, dw = dc[iu], dw[iu]
    ok = dw > 0
    if not ok.any():
        return 0.0
    slopes = dc[ok] / dw[ok]
    return float(np.max(slopes) if quantile >= 100.0 else np.percentile(slopes, quantile))


def cvar_margin_schedule(lipschitz_c: float, confidence: float, n_stages: int,
                         stage_idx: int, sigma_bar: float) -> float:
    """Theorem 28's margin ``gamma_p = (L_c / eps) * (P - p) * sigma_bar``.

    Reading: every stage of assimilation still to come can move the CVaR of
    the constraint by at most ``(L_c/eps) * sigma_bar`` (Lemma 27), so the
    total movement still ahead is pre-paid as margin today. At the final
    stage no learning remains and the margin is zero, which is why the
    schedule ends at ``gamma_P = 0`` rather than at some floor.

    The trade-off this exposes is real and easy to miss: a larger
    ``sigma_bar`` learns faster (shrinking the estimator term in the regret
    bound) but demands proportionally more margin, and margin costs
    production. Capping the assimilation step is what buys feasibility.
    """

    eps = 1.0 - float(confidence) / 100.0
    if eps <= 0.0:
        raise ValueError(f"confidence must be < 100, got {confidence}")
    remaining = max(0, int(n_stages) - 1 - int(stage_idx))
    return float(lipschitz_c) / eps * remaining * float(sigma_bar)


# ---------------------------------------------------------------------------
# Optional control post-processing hook (replaces the old hardcoded
# well-location-snapping/index-pair CCS hack)
# ---------------------------------------------------------------------------

def snap_controls_to_valid_locations(controls: list[ControlSpec], pairs: list[list[int]], csv_path: str) -> None:
    """For each ``(i, j)`` in ``pairs``, snap ``(controls[i].default,
    controls[j].default)`` to the nearest row in the 2-column CSV at
    ``csv_path`` (a discrete well-location grid). Mutates ``controls`` in
    place.

    This is a generalization of a hardcoded 2-pair snap that used to live
    directly in ``optimize_ensemble.cost_function``, for well-placement
    problems where the optimizer works with continuous coordinates but the
    deck only accepts a fixed set of valid grid locations.
    """

    if not pairs:
        return

    locations = pd.read_csv(csv_path).to_numpy()
    for i, j in pairs:
        point = np.array([controls[i].default, controls[j].default])
        nearest = locations[np.argmin(np.linalg.norm(locations - point, axis=1))]
        controls[i].default, controls[j].default = float(nearest[0]), float(nearest[1])


# ---------------------------------------------------------------------------
# Putting it together: control vector -> objective + constraints
# ---------------------------------------------------------------------------

@dataclass
class EvaluationResult:
    objective: float
    equalities: list[float]
    inequalities: list[float]
    is_success: list[bool]
    summary: dict[str, dict[str, str]] = field(default_factory=dict)


def evaluate(
    x: np.ndarray,
    config: EnsembleConfig,
    study: "ensemble.Study",
    simulator_path: str,
    simfolder_path: str,
) -> EvaluationResult:
    """Apply control vector ``x`` (in the order of ``config.controls``),
    simulate the ensemble, extract results, and compute the objective +
    constraints. This is the function every optimizer backend calls."""

    controls = [ControlSpec(name=c.name, default=float(v), kind=c.kind, lb=c.lb, ub=c.ub) for c, v in zip(config.controls, x)]

    snap = getattr(config.optimization, "control_snap_pairs", None)
    if snap:
        csv_path = config.optimization.options.get("control_snap_csv", "")
        snap_controls_to_valid_locations(controls, snap, csv_path)

    controls_dicts = [c.to_dict() for c in controls]
    n_eq, n_ineq = count_constraints(config)
    failed = EvaluationResult(objective=float("nan"), equalities=[float("nan")] * n_eq, inequalities=[float("nan")] * n_ineq, is_success=[])

    try:
        realizations, is_success = ensemble.simulate(study.base_realizations, simulator_path, controls_dicts, simfolder_path, config.n_parallel)
    except (RuntimeError, TimeoutError):
        return failed

    ensemble.apply_simulation_result(study, realizations, is_success)

    if not any(is_success):
        failed.is_success = is_success
        return failed

    ensemble.extract(study, simfolder_path)

    unit = get_unit(next(iter(study.realizations.values())))
    obj = objective_value(config, study.summary, is_success, unit)
    equalities, inequalities = evaluate_constraints(config, study.summary, is_success)

    return EvaluationResult(objective=obj, equalities=equalities, inequalities=inequalities, is_success=is_success, summary=study.summary)


def make_evaluator(config: EnsembleConfig, study: "ensemble.Study", simulator_path: str, simfolder_path: str):
    """Build ``(cf, eqs, ineqs)`` closures for an optimizer backend: ``cf(x)``
    is the objective, ``eqs``/``ineqs`` are lists of per-constraint
    functions. All three share one cache keyed on ``x`` so that evaluating
    the objective and every constraint for the same control vector only
    simulates the ensemble once (mirrors ``optimize_ensemble.py``'s
    ``@np_cache``-wrapped ``cost_function``, without requiring ``config``
    and ``study`` themselves to be hashable).
    """

    cache: dict[tuple, EvaluationResult] = {}

    def cached_evaluate(x) -> EvaluationResult:
        key = tuple(float(v) for v in x)
        if key not in cache:
            cache[key] = evaluate(np.array(key), config, study, simulator_path, simfolder_path)
        return cache[key]

    n_eq, n_ineq = count_constraints(config)
    cf = lambda x: cached_evaluate(x).objective
    eqs = [(lambda x, i=i: cached_evaluate(x).equalities[i]) for i in range(n_eq)]
    ineqs = [(lambda x, i=i: cached_evaluate(x).inequalities[i]) for i in range(n_ineq)]

    return cf, eqs, ineqs
