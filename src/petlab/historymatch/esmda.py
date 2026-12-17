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

from collections.abc import Callable

import numpy as np
from sklearn.cross_decomposition import PLSRegression


class ESMDA:
    """The linear ensemble-smoother update. Works in whatever space ``m``
    (parameters) and ``g`` (simulated response) are given in -- callers
    decide whether that's a full field, a PLSR score space, or a handful of
    scalars."""

    def __init__(self, m: np.ndarray, g_obs: np.ndarray, cd: np.ndarray, rng: np.random.Generator | None = None):
        """
        m       : prior parameter matrix, shape (Ne, Nc)
        g_obs   : observed/"truth" response, shape (Nd,)
        cd      : per-observation measurement-error variance, shape (Nd,) --
                  build it with :func:`observation_error_variance`, not from
                  the ensemble's own spread (see that function's docstring)
        rng     : source of the observation perturbation. Defaults to fresh
                  entropy, i.e. a different answer every run -- pass a seeded
                  ``np.random.default_rng(...)`` to make a study reproducible.
                  This draw is the dominant source of run-to-run variation in
                  a CLRM study: across seven otherwise-identical SPE10 runs it
                  alone moved the value of closing the loop between +3.2% and
                  +10.7%, while every ensemble-health metric stayed put.
        """
        assert g_obs.shape[0] == cd.shape[0]
        self.m = m
        self.g_obs = g_obs
        self.cd = cd
        self.rng = rng if rng is not None else np.random.default_rng()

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

        This is the plain, global update -- every parameter against every
        observation. It is only safe where ``Nd`` is small relative to
        ``Ne`` (or where ``m``/``g`` have already been reduced into such a
        space, as :func:`update_plsr` does): a full ``(Nd, Nd)`` response
        covariance from a small ensemble is badly rank-deficient. For a
        wide, spatial parameter matrix use
        :func:`update_local_analysis_schedule` instead, which never forms
        the global response covariance at all.

        Observations are perturbed with std. dev. ``sqrt(alpha * cd)``, the
        Emerick & Reynolds formulation: ``cd`` is a *variance*, so the
        perturbation takes its square root, and inflating it by ``alpha``
        in step with the ``(1/alpha) * diag(cd)`` term in the gain is what
        makes an MDA schedule (``sum(1/alpha) == 1``) equivalent to a
        single full-strength update.
        """
        cov_mg = self._covariance(m, g)
        cov_gg = self._covariance(g, g)
        gain = cov_mg @ np.linalg.pinv(cov_gg + (1.0 / alpha) * np.diag(self.cd))

        m_post = np.empty_like(m)
        for j in range(m.shape[0]):
            perturbed_obs = self.rng.normal(self.g_obs, np.sqrt(alpha * np.abs(self.cd)))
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


def observation_error_variance(observed: np.ndarray, ensemble_variance: np.ndarray, relative_error: float, min_fraction_of_spread: float = 0.0) -> np.ndarray:
    """Per-observation measurement-error variance for :class:`ESMDA`, for
    observations in *physical* units: ``relative_error`` as a fraction of
    the observed magnitude, plus a small floor so an observation that
    happens to sit near zero still gets a finite, non-degenerate error.

    This replaces the ``cd = 1 / ensemble_variance`` this module used to
    build, which was inverted: it handed the observations the ensemble
    disagreed about *most* the *smallest* assumed measurement error, i.e.
    the highest confidence. On the real SPE10 CLRM data that meant a
    summary vector with an ensemble variance of 2.4e9 was assigned an error
    variance of 4e-10 -- ES-MDA then fit it essentially exactly, consuming
    every degree of freedom a 16-member ensemble has and collapsing the
    posterior to zero spread in a single stage (after which nothing could
    recover: a collapsed ensemble has zero response variance, so every
    observation is dropped as degenerate from then on).

    ``min_fraction_of_spread`` puts a floor under the result at that fraction
    of the *ensemble's own* standard deviation for the same column. A purely
    relative model collapses on any bounded quantity that legitimately passes
    through zero -- water cut, saturation, GOR before breakthrough -- because
    5% of ~0 is ~0, i.e. near-infinite confidence in a measurement carrying
    no information. Measured on SPE10: rate columns got an assumed error of
    9-36% of the ensemble spread (reasonable), while several water-cut
    columns got **0.1%** of it, and an update built on water cut alone scored
    a leave-one-out R^2 of -621. The ``1e-6 * ensemble_variance`` term is far
    too small to act as that floor -- it is 0.1% of the spread by
    construction. A floor of ~0.25 keeps the assumed error inside the
    0.3-1.0 band a well-posed inverse problem wants. Defaults to 0.0, i.e.
    the previous behaviour.
    """

    cd = (relative_error * np.abs(observed)) ** 2 + 1e-6 * ensemble_variance
    if min_fraction_of_spread > 0.0:
        cd = np.maximum(cd, (min_fraction_of_spread ** 2) * ensemble_variance)
    return cd


def score_error_variance(ensemble_variance: np.ndarray, relative_error: float) -> np.ndarray:
    """Measurement-error variance for observations that have been projected
    into PLSR *score* space, where :func:`observation_error_variance`'s
    "fraction of the observed magnitude" rule does not apply: scores are
    centred on the ensemble, so a score's magnitude says nothing about the
    underlying measurement's magnitude -- a score that lands near zero
    would be assigned near-zero error, i.e. near-infinite confidence, which
    is the same pathology in a different coordinate system.

    Scaling by the score's own ensemble variance is dimensionally
    consistent and monotone in the right direction (the more room a
    direction has to vary, the more absolute error is tolerated on it).
    """

    return (relative_error ** 2) * ensemble_variance


def gaspari_cohn_taper(distance: np.ndarray, cutoff: float) -> np.ndarray:
    """Gaspari & Cohn (1999)'s compactly-supported 5th-order piecewise
    polynomial: the standard covariance-localization taper in EnKF/ES-MDA.
    ``1.0`` at ``distance=0``, smoothly decaying to exactly ``0.0`` at
    ``distance=cutoff`` (and staying ``0`` beyond) -- unlike a hard 0/1 step
    function, there's no discontinuity to further destabilize an
    already-noisy small-``Ne`` covariance estimate.

    ``cutoff`` is where the taper reaches zero (not the classic papers'
    "c", which is half that -- chosen so callers can pass the actual
    physical radius they mean, e.g. "500m", directly)."""

    r = 2.0 * np.abs(distance) / cutoff
    taper = np.zeros_like(r, dtype=float)

    m1 = r <= 1
    r1 = r[m1]
    taper[m1] = -0.25 * r1**5 + 0.5 * r1**4 + 0.625 * r1**3 - (5.0 / 3.0) * r1**2 + 1

    m2 = (r > 1) & (r <= 2)
    r2 = r[m2]
    taper[m2] = (r2**5) / 12 - 0.5 * r2**4 + 0.625 * r2**3 + (5.0 / 3.0) * r2**2 - 5 * r2 + 4 - 2.0 / (3.0 * r2)

    return np.clip(taper, 0.0, 1.0)


def _drop_degenerate_response_columns(sim_array: np.ndarray, hist_vector: np.ndarray, rel_threshold: float = 1e-8, scale_free: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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

    Returns ``(sim_array, hist_vector, keep)`` -- ``keep`` (a boolean mask
    into the *original* columns) is exposed so a caller that also has a
    per-column localization matrix (built against those same original
    columns) can apply the identical mask and keep both arrays aligned.

    ``scale_free`` fixes a units bug in the default rule. ``variance.max()``
    is taken over columns in *different physical units*, so the threshold is
    set by whichever vector has the largest numerical magnitude. On SPE10
    that is ``WWIR:INJ1`` in m3/day, whose ensemble variance reaches 9.5e7 --
    making the cutoff ~0.95 in absolute variance. A water cut is a
    dimensionless fraction in [0, 1], so its variance can never exceed 0.25:
    **it is arithmetically impossible for any WWCT column to survive
    whenever a rate column is present**, however informative it is. Measured
    on a real run, ``WWCT:PROD2`` had an ensemble std of 0.223 about a mean
    of 0.154 and was still discarded as "degenerate".

    With ``scale_free=True`` each column is judged against its *own* scale
    instead, which is what the original docstring's intent (catch a constant
    column carrying only float rounding noise) actually requires. Left
    ``False`` by default so previously published results stay reproducible.
    """

    if scale_free:
        std = np.std(sim_array, axis=0)
        scale = np.maximum(np.abs(np.mean(sim_array, axis=0)), np.abs(hist_vector))
        relative = np.where(scale > 0, std / np.maximum(scale, 1e-30), 0.0)
        keep = (std > 0) & (relative > rel_threshold)
    else:
        variance = np.var(sim_array, axis=0)
        keep = variance > rel_threshold * variance.max()
    return sim_array[:, keep], hist_vector[keep], keep


def update_plsr(
    m_prior: np.ndarray,
    sim_array: np.ndarray,
    hist_vector: np.ndarray,
    ncomponent: int,
    alpha: float = 1.0,
    observation_error: float = 0.05,
    rng: np.random.Generator | None = None,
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
    observation_error : assumed measurement error, as a fraction of each
                  observation's magnitude (see
                  :func:`observation_error_variance`)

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

    sim_array, hist_vector, _ = _drop_degenerate_response_columns(sim_array, hist_vector)

    ncomponent = max(1, min(ncomponent, m_prior.shape[0] - 1, m_prior.shape[1]))
    plsr = PLSRegression(ncomponent)
    scores_m, scores_d = plsr.fit_transform(m_prior, sim_array)
    residual = m_prior - plsr.inverse_transform(scores_m)

    _, hist_scores = plsr.transform(m_prior, np.array([hist_vector]))

    variance = np.var(scores_d, axis=0)
    feasible = variance > 0.0

    cd = score_error_variance(variance[feasible], observation_error)
    esmda = ESMDA(m=scores_m, g_obs=hist_scores[0, feasible], cd=cd, rng=rng)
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
    observation_error: float = 0.05,
    rng: np.random.Generator | None = None,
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

    sim_array, hist_vector, _ = _drop_degenerate_response_columns(sim_array, hist_vector)

    ncomponent = max(1, min(ncomponent, m_prior.shape[0] - 1, m_prior.shape[1]))
    plsr = PLSRegression(ncomponent)
    scores_m, scores_d = plsr.fit_transform(m_prior, sim_array)
    residual = m_prior - plsr.inverse_transform(scores_m)

    _, hist_scores = plsr.transform(m_prior, np.array([hist_vector]))

    variance = np.var(scores_d, axis=0)
    feasible = variance > 0.0

    cd = score_error_variance(variance[feasible], observation_error)
    esmda = ESMDA(m=scores_m, g_obs=hist_scores[0, feasible], cd=cd, rng=rng)

    scores_current = scores_m
    for alpha in alphas:
        scores_current = esmda.update(scores_current, scores_d[:, feasible], alpha=alpha)
        if inflation != 1.0:
            mean = scores_current.mean(axis=0)
            scores_current = mean + inflation * (scores_current - mean)

    m_post = plsr.inverse_transform(scores_current) + residual
    return clip_to_prior_range(m_post, m_prior)


def _truncated_pinv(matrix: np.ndarray, max_rank: int, rel_threshold: float = 1e-8) -> np.ndarray:
    """Pseudo-inverse with the rank explicitly capped at ``max_rank``, on
    top of the usual relative singular-value threshold.

    An ``Ne``-member ensemble can only estimate its own response covariance
    at rank ``Ne - 1``; every singular value past that is sampling noise,
    typically ~1e-14 against a leading value of ~1e9. ``np.linalg.pinv``'s
    default ``rcond`` is relative to the *largest* singular value, so with
    that kind of dynamic range it happily keeps and inverts those noise
    directions, producing gain entries many orders of magnitude too large.
    Observed directly on the SPE10 CLRM run: a 100-observation update from
    a 16-member ensemble gave a ``cov_gg`` condition number of ~6e15 and
    Kalman gains up to ~5e6, which pushed every cell far outside its prior
    range; ``clip_to_prior_range`` then pinned all 16 members to the same
    bound, collapsing the ensemble to exactly zero spread in a single step
    (and, once collapsed, every later stage's response had zero variance,
    so no further update could ever recover).
    """

    u, s, vt = np.linalg.svd(matrix, full_matrices=False)
    keep = s > rel_threshold * s[0] if s.size and s[0] > 0 else np.zeros(s.shape, dtype=bool)
    keep[max_rank:] = False
    return (vt[keep].T / s[keep]) @ u[:, keep].T


def _remap_groups(groups: list, keep: np.ndarray) -> list:
    """Re-index each group's observation columns after degenerate response
    columns have been dropped, so groups built against the original column
    layout stay aligned with the trimmed ``sim_array``."""

    from petlab.geometry import LocalAnalysisGroup

    new_position = np.cumsum(keep) - 1
    remapped = []
    for group in groups:
        survived = keep[group.obs_indices]
        remapped.append(
            LocalAnalysisGroup(
                cell_indices=group.cell_indices,
                obs_indices=new_position[group.obs_indices[survived]],
                taper=group.taper[:, survived],
            )
        )
    return remapped


def update_local_analysis_schedule(
    m_prior: np.ndarray,
    sim_array: np.ndarray,
    hist_vector: np.ndarray,
    groups: list,
    alphas: list[float],
    inflation: float = 1.0,
    observation_error: float = 0.05,
    rng: np.random.Generator | None = None,
    simulate_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    scale_free_filter: bool = False,
    min_error_fraction_of_spread: float = 0.0,
) -> np.ndarray:
    """Multi-step ES-MDA correction directly in physical parameter space
    (no PLSR dimensionality reduction), using **local analysis**: each
    parameter column is updated only against the observations within its
    localization radius, rather than against all ``Nd`` of them.

    ``groups`` comes from
    :func:`petlab.geometry.build_local_analysis_groups` and is expressed
    against the *original* response columns; this function drops degenerate
    columns and re-indexes the groups to match, so caller and callee always
    agree on which columns survived.

    This is the regularizer that replaces PLSR here -- the two are
    different standard fixes for the same ``Ne << Nc`` problem and aren't
    normally combined. Restricting *which* observations each cell sees (not
    merely down-weighting a still-global solve) is what makes it work at
    small ``Ne``: the ``(Nd_local, Nd_local)`` response covariance each
    group inverts is far smaller than the full ``(Nd, Nd)`` one, and
    :func:`_truncated_pinv` caps even that at the rank the ensemble can
    actually support.

    Observation perturbations are drawn once per (MDA step, member) for the
    *full* observation vector and then sliced per group, so two groups
    sharing an observation see the same realization of its noise -- drawing
    independently per group would let neighbouring regions be pulled toward
    inconsistent versions of the same measurement.

    Same multi-step schedule / covariance-inflation mechanics as
    :func:`update_plsr_schedule` -- see its docstring for why.

    ``simulate_fn``, if given, is called as ``simulate_fn(m_current)`` after
    every ``alphas`` sub-step, to re-simulate the ensemble's production
    response under the just-updated parameters before the *next* sub-step's
    gain is computed -- the textbook Emerick & Reynolds re-simulate-every-
    step ES-MDA. Without it (the default), every sub-step's gain is built
    from the *same* ``sim_array`` this function was called with, i.e. from
    the pre-update parameters -- a documented cost-saving approximation
    (avoids multiplying per-stage simulator cost by ``len(alphas)``) that
    from sub-step 2 onward correlates already-moved parameters against a
    stale response. ``simulate_fn`` must return an array with the same
    *original, unfiltered* column layout ``sim_array`` had on entry to this
    function -- the degenerate-column mask computed once above is re-applied
    to its output, so caller and callee stay aligned on which columns and
    which ``groups`` indices mean what.
    """

    sim_array, hist_vector, keep = _drop_degenerate_response_columns(sim_array, hist_vector, scale_free=scale_free_filter)
    groups = _remap_groups(groups, keep)

    ne = m_prior.shape[0]
    cd = observation_error_variance(hist_vector, np.var(sim_array, axis=0), observation_error,
                                    min_fraction_of_spread=min_error_fraction_of_spread)

    rng = rng if rng is not None else np.random.default_rng()

    m_current = m_prior
    response = sim_array
    for alpha in alphas:
        perturbed_obs = rng.normal(np.tile(hist_vector, (ne, 1)), np.sqrt(alpha * cd))
        m_next = m_current.copy()

        for group in groups:
            if group.obs_indices.size == 0:
                continue

            g_local = response[:, group.obs_indices]
            m_local = m_current[:, group.cell_indices]

            cov_mg = ESMDA._covariance(m_local, g_local) * group.taper
            cov_gg = ESMDA._covariance(g_local, g_local)
            gain = cov_mg @ _truncated_pinv(cov_gg + (1.0 / alpha) * np.diag(cd[group.obs_indices]), ne - 1)

            innovation = perturbed_obs[:, group.obs_indices] - g_local
            m_next[:, group.cell_indices] = m_local + innovation @ gain.T

        m_current = m_next
        if inflation != 1.0:
            mean = m_current.mean(axis=0)
            m_current = mean + inflation * (m_current - mean)

        if simulate_fn is not None:
            fresh = simulate_fn(m_current)
            response = fresh[:, keep]

    return clip_to_prior_range(m_current, m_prior)
