"""Ensemble Smoother with Multiple Data Assimilation (Emerick and Reynolds,
2013) -- the default history-match method.

``ESMDA`` itself (ported from ``src/utils/es_mda.py``) is a plain linear
update in whatever parameter space it's given. For a full-field parameter
(e.g. Egg's ~18.5k-cell log-PERMX, updated against a 16-member ensemble) that
space is far too wide for the update to be well-posed on its own -- Ne=16 <<
Ncell=18553 -- so :func:`update_plsr` wraps it with a PLSR dimensionality
reduction step (fit on parameters -> simulated production, update in the
reduced score space, inverse-transform back), exactly the "PLSR + ESMDA"
combination the thesis uses for the real (non-toy) CLRM experiments
(Ch. 4.4 / 7.2). This is *not* a new invention -- it's
``hm_ensemble.run_esmda``, cleaned up and generalized so it works whether the
parameter matrix is wide (a full field) or narrow (a handful of scalars).
"""

from __future__ import annotations

import numpy as np
from sklearn.cross_decomposition import PLSRegression


class ESMDA:
    """The linear ensemble-smoother update. Works in whatever space ``m``
    (parameters) and ``g`` (simulated response) are given in -- callers
    decide whether that's a full field, a PLSR score space, or a handful of
    scalars."""

    def __init__(self, m: np.ndarray, g_obs: np.ndarray, cd: np.ndarray):
        """
        m       : prior parameter matrix, shape (Ne, Nc)
        g_obs   : observed/"truth" response, shape (Nd,)
        cd      : per-observation measurement-error variance, shape (Nd,)
        """
        assert g_obs.shape[0] == cd.shape[0]
        self.m = m
        self.g_obs = g_obs
        self.cd = cd

    @staticmethod
    def _covariance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        da = a - np.mean(a, axis=0)
        db = b - np.mean(b, axis=0)
        return (da.T @ db) / (a.shape[0] - 1)

    def update(self, m: np.ndarray, g: np.ndarray, alpha: float) -> np.ndarray:
        """One ES-MDA correction step: ``m`` is the current parameter
        ensemble (Ne, Nc), ``g`` its corresponding simulated response
        (Ne, Nd), ``alpha`` the step size for this update (``1`` for a
        single-step "ensemble smoother"; a schedule across several calls for
        true multi-step MDA -- see ``historymatch.esmda`` module docstring).

        Kept numerically identical to the original ``utils/es_mda.py``:
        gain uses ``cov_gg + (1/alpha) * diag(cd)`` and perturbs the
        observation with std. dev. ``|cd|`` (not ``alpha``-scaled) -- this is
        the actual update rule the existing results in this repo were
        produced with, not the textbook Emerick & Reynolds formula.
        """
        cov_mg = self._covariance(m, g)
        cov_gg = self._covariance(g, g)
        gain = cov_mg @ np.linalg.pinv(cov_gg + (1.0 / alpha) * np.diag(self.cd))

        m_post = np.empty_like(m)
        for j in range(m.shape[0]):
            perturbed_obs = np.random.normal(self.g_obs, np.abs(self.cd))
            m_post[j, :] = m[j, :] + gain @ (perturbed_obs - g[j, :])
        return m_post

    def run(self, g_func, alphas: list[float]) -> tuple[np.ndarray, np.ndarray]:
        """Run a full multi-step MDA schedule, calling ``g_func(m_i)`` to
        re-simulate the response after every update."""
        m = self.m
        g = np.array([g_func(mi) for mi in m])
        for alpha in alphas:
            m = self.update(m, g, alpha)
            g = np.array([g_func(mi) for mi in m])
        return m, g


def clip_to_prior_range(posterior: np.ndarray, prior: np.ndarray) -> np.ndarray:
    lo, hi = np.min(prior, axis=0), np.max(prior, axis=0)
    return np.clip(posterior, lo, hi)


def _drop_degenerate_response_columns(sim_array: np.ndarray, hist_vector: np.ndarray, rel_threshold: float = 1e-8) -> tuple[np.ndarray, np.ndarray]:
    """Drop response columns (e.g. a summary vector at a timestep where
    nothing has happened yet -- no production before breakthrough, for
    instance) whose variance across the ensemble is zero, or small enough
    relative to the widest-varying column to be numerical noise rather than
    signal.

    This matters *before* fitting PLSR, not after: ``PLSRegression``
    internally scales each response column by its own std, so a column
    with a tiny-but-nonzero variance (e.g. ~1e-20, as float rounding noise
    on an otherwise-constant column) gets divided by that tiny std and
    dominates the fit, and evaluating the fitted model on the truth's
    corresponding (still small, but not *that* small) value for that
    column then extrapolates wildly. Confirmed directly against real
    simulator output while building ``data/SPE10_CLRM``: an early-time
    truncation window where most producers hadn't broken through yet
    produced a PLSR-transformed truth score of order 1e12-1e14 against an
    ensemble score range of roughly [-90, 90] -- i.e. the "correction"
    was pure numerical garbage, not a real signal, and every posterior
    ended up identical (ensemble collapse) because ``ESMDA.update`` was
    then correcting toward that garbage target with full confidence.
    """

    variance = np.var(sim_array, axis=0)
    keep = variance > rel_threshold * variance.max()
    return sim_array[:, keep], hist_vector[keep]


def update_plsr(
    m_prior: np.ndarray,
    sim_array: np.ndarray,
    hist_vector: np.ndarray,
    ncomponent: int,
    alpha: float = 1.0,
) -> np.ndarray:
    """One PLSR-reduced ES-MDA correction step.

    m_prior     : prior parameter matrix, shape (Ne, Nc) -- e.g. log-PERMX
                  per active cell, or a handful of scalar parameters
    sim_array   : simulated production data per realization, shape (Ne, Nd)
    hist_vector : observed ("truth") production data, shape (Nd,)
    ncomponent  : number of PLSR components (clamped to what's actually
                  supported by the ensemble size / parameter count)
    alpha       : ES-MDA inflation factor for this step (``1.0`` for a
                  single correction; see :func:`update_plsr_schedule` for a
                  multi-step version)

    Returns the posterior parameter matrix, clipped back to the prior's
    per-column min/max (physical realizability, e.g. no negative
    permeability).

    A single full-strength (``alpha=1.0``) step like this is prone to
    collapsing the ensemble's spread to (near-)zero when ``Ne`` is small
    relative to ``ncomponent`` -- e.g. Ne=16 against a 3-field/3600-cell
    SPE10-style case collapses ~two-thirds of the field to exactly zero
    spread in one step (confirmed directly against real simulator output
    while building ``data/SPE10_CLRM``). Once a cell's ensemble spread hits
    exactly zero, ``clip_to_prior_range`` locks it there permanently, since
    ``min == max`` for that column from then on -- so :mod:`petlab.clrm`
    uses :func:`update_plsr_schedule` instead, which spreads the correction
    over several smaller steps plus covariance inflation to counter this.
    This function is kept for the standalone ``petlab historymatch`` CLI
    command, which matches the old ``hm_ensemble.py`` single-step behavior.
    """

    sim_array, hist_vector = _drop_degenerate_response_columns(sim_array, hist_vector)

    ncomponent = max(1, min(ncomponent, m_prior.shape[0] - 1, m_prior.shape[1]))
    plsr = PLSRegression(ncomponent)
    scores_m, scores_d = plsr.fit_transform(m_prior, sim_array)
    residual = m_prior - plsr.inverse_transform(scores_m)

    _, hist_scores = plsr.transform(m_prior, np.array([hist_vector]))

    variance = np.var(scores_d, axis=0)
    feasible = variance > 0.0

    esmda = ESMDA(m=scores_m, g_obs=hist_scores[0, feasible], cd=1.0 / variance[feasible])
    scores_m_post = esmda.update(scores_m, scores_d[:, feasible], alpha=alpha)

    m_post = plsr.inverse_transform(scores_m_post) + residual
    return clip_to_prior_range(m_post, m_prior)


def update_plsr_schedule(
    m_prior: np.ndarray,
    sim_array: np.ndarray,
    hist_vector: np.ndarray,
    ncomponent: int,
    alphas: list[float],
    inflation: float = 1.0,
) -> np.ndarray:
    """Multi-step ES-MDA-in-PLSR-space correction, using an ``alphas``
    schedule (each satisfying ``sum(1/alpha) == 1`` across the full
    schedule, e.g. ``[9.333, 7.0, 4.0, 2.0]``) instead of one full-strength
    (``alpha=1.0``) step, plus optional covariance inflation between steps.

    PLSR is fit **once**, against the single available ``(m_prior,
    sim_array)`` pair -- there is no re-simulation between steps (that
    would multiply the per-stage simulation cost by ``len(alphas)``, which
    :mod:`petlab.clrm` re-running every realization from t=0 each stage
    already makes expensive enough). Each step recomputes the ES-MDA gain
    from the *current* (already partially corrected) ensemble against that
    same simulated response, which is an approximation of the textbook
    Emerick & Reynolds re-simulate-every-step ES-MDA -- but it still
    achieves the main practical goal of a schedule: several smaller,
    better-conditioned corrections instead of one large one that can
    collapse the ensemble's spread in a single shot (see
    :func:`update_plsr` for the single-step version and why that matters).

    ``inflation`` (>1) multiplicatively re-inflates each step's posterior
    spread around its ensemble mean before the next step -- standard
    ensemble Kalman filter "covariance inflation", used here to directly
    counteract the variance loss that's inherent to any ensemble-based
    update on a small ``Ne``, on top of what the schedule alone buys.
    ``inflation=1.0`` disables it.
    """

    sim_array, hist_vector = _drop_degenerate_response_columns(sim_array, hist_vector)

    ncomponent = max(1, min(ncomponent, m_prior.shape[0] - 1, m_prior.shape[1]))
    plsr = PLSRegression(ncomponent)
    scores_m, scores_d = plsr.fit_transform(m_prior, sim_array)
    residual = m_prior - plsr.inverse_transform(scores_m)

    _, hist_scores = plsr.transform(m_prior, np.array([hist_vector]))

    variance = np.var(scores_d, axis=0)
    feasible = variance > 0.0

    esmda = ESMDA(m=scores_m, g_obs=hist_scores[0, feasible], cd=1.0 / variance[feasible])

    scores_current = scores_m
    for alpha in alphas:
        scores_current = esmda.update(scores_current, scores_d[:, feasible], alpha=alpha)
        if inflation != 1.0:
            mean = scores_current.mean(axis=0)
            scores_current = mean + inflation * (scores_current - mean)

    m_post = plsr.inverse_transform(scores_current) + residual
    return clip_to_prior_range(m_post, m_prior)
