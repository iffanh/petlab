"""ES-MDA math tests against small synthetic problems -- no simulator
needed."""

import numpy as np
import pytest

from petlab.geometry import build_local_analysis_groups
from petlab.historymatch.esmda import (
    ESMDA,
    clip_to_prior_range,
    gaspari_cohn_taper,
    observation_error_variance,
    update_local_analysis_schedule,
    update_plsr,
    update_plsr_schedule,
    _drop_degenerate_response_columns,
    _truncated_pinv,
)


def test_esmda_update_moves_toward_truth_linear_model():
    """A minimal linear inverse problem: g(m) = A @ m. The posterior mean
    should end up closer to the true parameter than the prior mean."""

    rng = np.random.default_rng(0)
    Nc, Nd, Ne = 3, 4, 30

    A = rng.normal(size=(Nd, Nc))
    m_true = np.array([2.0, -1.0, 0.5])
    g_obs = A @ m_true

    m_prior = rng.normal(loc=0.0, scale=2.0, size=(Ne, Nc))
    g_prior = m_prior @ A.T

    esmda = ESMDA(m=m_prior, g_obs=g_obs, cd=np.full(Nd, 0.01))
    m_post = esmda.update(m_prior, g_prior, alpha=1.0)

    prior_error = np.linalg.norm(np.mean(m_prior, axis=0) - m_true)
    post_error = np.linalg.norm(np.mean(m_post, axis=0) - m_true)
    assert post_error < prior_error


def test_esmda_run_with_schedule_further_reduces_error():
    rng = np.random.default_rng(1)
    Nc, Nd, Ne = 2, 3, 25

    A = rng.normal(size=(Nd, Nc))
    m_true = np.array([1.0, 3.0])
    g_obs = A @ m_true

    m_prior = rng.normal(loc=0.0, scale=3.0, size=(Ne, Nc))

    def g_func(m):
        return A @ m

    esmda = ESMDA(m=m_prior, g_obs=g_obs, cd=np.full(Nd, 0.01))
    m_post, g_post = esmda.run(g_func, alphas=[4.0, 4.0, 2.0, 1.0])

    prior_error = np.linalg.norm(np.mean(m_prior, axis=0) - m_true)
    post_error = np.linalg.norm(np.mean(m_post, axis=0) - m_true)
    assert post_error < prior_error


def test_update_plsr_reduces_wide_field_toward_truth():
    """A wide parameter matrix (Nc >> Ne), as with a full permeability
    field, updated through PLSR reduction."""

    rng = np.random.default_rng(2)
    Ne, Nc = 10, 40

    true_mean = 5.0
    m_prior = rng.normal(loc=2.0, scale=1.0, size=(Ne, Nc))

    # every "cell" responds to the same underlying mean shift, plus noise --
    # a stand-in for a permeability field driving a single production curve
    weights = rng.normal(scale=0.1, size=Nc)
    sim_array = (m_prior @ weights)[:, None] + rng.normal(scale=0.01, size=(Ne, 1))
    hist_vector = np.array([true_mean * np.sum(weights)])

    m_post = update_plsr(m_prior, sim_array, hist_vector, ncomponent=3, alpha=1.0)

    prior_gap = abs(np.mean(m_prior) - true_mean)
    post_gap = abs(np.mean(m_post) - true_mean)
    assert post_gap < prior_gap


def _wide_field_problem(rng, Ne=10, Nc=40):
    """Same shape as ``test_update_plsr_reduces_wide_field_toward_truth``'s
    problem (a full-field parameter driving a single production curve via
    a shared mean-shift direction) -- reused here to check
    ``update_plsr_schedule`` against the same kind of case that motivated
    it: on the real SPE10 CLRM case (Ne=16 against a 3600-cell x3 field),
    a single full-strength (alpha=1) ES-MDA-in-PLSR-space step collapsed
    ~two-thirds of the field to *exactly* zero ensemble spread in one
    shot, confirmed directly against real simulator output while building
    ``data/SPE10_CLRM``."""

    true_mean = 5.0
    m_prior = rng.normal(loc=2.0, scale=1.0, size=(Ne, Nc))
    weights = rng.normal(scale=0.1, size=Nc)
    sim_array = (m_prior @ weights)[:, None] + rng.normal(scale=0.01, size=(Ne, 1))
    hist_vector = np.array([true_mean * np.sum(weights)])
    return m_prior, sim_array, hist_vector


def test_update_plsr_schedule_moves_toward_truth():
    """The multi-step schedule should still correct the ensemble mean
    toward the truth, same as a single full-strength step does."""

    rng = np.random.default_rng(2)
    m_prior, sim_array, hist_vector = _wide_field_problem(rng)

    m_post = update_plsr_schedule(m_prior, sim_array, hist_vector, ncomponent=3, alphas=[9.333, 7.0, 4.0, 2.0], inflation=1.05)

    true_mean = 5.0
    prior_gap = abs(np.mean(m_prior) - true_mean)
    post_gap = abs(np.mean(m_post) - true_mean)
    assert post_gap < prior_gap


def test_update_plsr_schedule_inflation_preserves_more_spread():
    """Higher covariance inflation should monotonically preserve more of
    the ensemble's spread -- the direct, mechanistic point of the
    ``inflation`` parameter, independent of how severely any particular
    problem happens to collapse without it."""

    rng = np.random.default_rng(2)
    m_prior, sim_array, hist_vector = _wide_field_problem(rng)

    spreads = []
    for inflation in [1.0, 1.1, 1.3, 1.5]:
        m_post = update_plsr_schedule(m_prior, sim_array, hist_vector, ncomponent=3, alphas=[9.333, 7.0, 4.0, 2.0], inflation=inflation)
        spreads.append((m_post.max(axis=0) - m_post.min(axis=0)).mean())

    assert spreads == sorted(spreads)
    assert spreads[-1] > spreads[0]


def test_update_plsr_schedule_ignores_near_constant_response_columns():
    """Regression test for a real failure found running the SPE10 CLRM
    demo: an early-time truncation window where most producers hadn't
    broken through yet left most response columns at (near-)zero variance
    across the ensemble -- e.g. floating-point noise on an otherwise
    constant zero, not real signal. Fitting PLSR against those columns
    let the truth's corresponding value (small in absolute terms, but
    enormous relative to that column's near-zero spread) blow the
    PLSR-transformed truth score up to ~1e12-1e14 against an ensemble
    score range of roughly [-90, 90], which then made every posterior
    identical (ESMDA "correcting" toward numerical garbage with full
    confidence) -- collapse that looked like the small-Ne pathology
    ``update_plsr_schedule`` was built for, but wasn't."""

    rng = np.random.default_rng(4)
    Ne, Nc = 16, 40
    m_prior = rng.normal(loc=2.0, scale=1.0, size=(Ne, Nc))
    weights = rng.normal(scale=0.1, size=Nc)

    # A few informative columns (respond to the ensemble's parameters)
    # alongside many degenerate ones (~zero variance, floating-point noise
    # only) -- like FOPR at timesteps before any well has broken through.
    informative = (m_prior @ weights)[:, None] + rng.normal(scale=0.01, size=(Ne, 5))
    degenerate = rng.normal(scale=1e-10, size=(Ne, 50))
    sim_array = np.concatenate([informative, degenerate], axis=1)

    # hist_vector's degenerate-column entries differ from the ensemble's
    # tiny cluster by an amount that's small in absolute terms but huge
    # relative to that column's near-zero variance.
    hist_vector = np.concatenate([
        np.full(5, 5.0 * np.sum(weights)),
        np.full(50, 0.5),
    ])

    m_post = update_plsr_schedule(m_prior, sim_array, hist_vector, ncomponent=4, alphas=[9.333, 7.0, 4.0, 2.0], inflation=3.0)

    assert np.all(np.isfinite(m_post))
    assert np.abs(m_post).max() < 100  # sane values, not a ~1e12 blow-up
    spread = m_post.max(axis=0) - m_post.min(axis=0)
    assert np.mean(spread < 1e-6) < 0.5  # not fully collapsed


def test_drop_degenerate_response_columns():
    sim_array = np.array([[1.0, 100.0, 5.0], [2.0, 100.0 + 1e-12, 6.0], [3.0, 100.0 - 1e-12, 7.0]])
    hist_vector = np.array([2.0, 100.0, 6.0])

    kept_sim, kept_hist, keep = _drop_degenerate_response_columns(sim_array, hist_vector)

    assert kept_sim.shape[1] == 2  # the near-constant middle column is dropped
    np.testing.assert_allclose(kept_hist, [2.0, 6.0])
    np.testing.assert_array_equal(keep, [True, False, True])


def test_clip_to_prior_range():
    prior = np.array([[0.0, 1.0], [2.0, 3.0]])
    posterior = np.array([[-5.0, 10.0], [1.0, 2.0]])
    clipped = clip_to_prior_range(posterior, prior)

    np.testing.assert_allclose(clipped[0], [0.0, 3.0])
    np.testing.assert_allclose(clipped[1], [1.0, 2.0])


def test_gaspari_cohn_taper_zero_at_origin_one_at_cutoff_and_beyond():
    d = np.array([0.0, 100.0, 250.0, 500.0, 600.0, 2000.0])
    taper = gaspari_cohn_taper(d, cutoff=500.0)

    assert taper[0] == pytest.approx(1.0)
    assert taper[3] == pytest.approx(0.0, abs=1e-9)  # exactly at the cutoff
    assert taper[4] == 0.0  # beyond the cutoff
    assert taper[5] == 0.0
    assert np.all(np.diff(taper[:4]) < 0)  # strictly decreasing up to the cutoff


def test_gaspari_cohn_taper_negative_distance_same_as_positive():
    d = np.array([-200.0, 200.0])
    taper = gaspari_cohn_taper(d, cutoff=500.0)
    assert taper[0] == pytest.approx(taper[1])


def test_update_local_analysis_schedule_dampens_response_far_from_observation():
    """Cells far from the single observation's location should barely move,
    even though they'd otherwise have the exact same (spurious, at this
    small Ne) empirical correlation to that observation as a nearby cell
    does -- isolating localization's own effect from "some cells are more
    physically related to this observation than others", which this fixture
    deliberately doesn't have (every cell contributes identically to
    ``sim_array``)."""

    rng = np.random.default_rng(3)
    Ne, Nc = 12, 20

    m_prior = rng.normal(loc=2.0, scale=1.0, size=(Ne, Nc))
    weights = np.full(Nc, 0.1)
    sim_array = (m_prior @ weights)[:, None] + rng.normal(scale=0.01, size=(Ne, 1))
    true_mean = 5.0
    hist_vector = np.array([true_mean * np.sum(weights)])

    # cells 0..9 sit right on top of the observation; cells 10..19 are far
    # beyond the cutoff
    cell_xy = np.array([[0.0, 0.0]] * 10 + [[10_000.0, 0.0]] * 10)
    groups = build_local_analysis_groups(
        param_names=["field"],
        param_ranges=[(0, Nc)],
        param_locations={"field": cell_xy},
        obs_locations=[(0.0, 0.0)],
        cutoff=100.0,
    )

    m_post = update_local_analysis_schedule(m_prior, sim_array, hist_vector, groups, alphas=[9.333, 7.0, 4.0, 2.0], inflation=1.0)

    close_shift = abs(m_post[:, :10].mean() - m_prior[:, :10].mean())
    far_shift = abs(m_post[:, 10:].mean() - m_prior[:, 10:].mean())
    assert close_shift > far_shift
    assert far_shift == 0.0  # out-of-range cells are excluded outright, not just damped


def test_update_local_analysis_schedule_without_locations_moves_toward_truth():
    """With no spatial parameters at all (every cell in range of every
    observation) this must reduce to plain ES-MDA, on a well-posed problem
    (small Nc relative to Ne -- unlike ``_wide_field_problem``, which is
    deliberately the opposite: a severely underdetermined case that
    PLSR/localization exist to regularize, and isn't a fair test of "does
    the update math work at all" on its own)."""

    rng = np.random.default_rng(1)
    Nc, Nd, Ne = 2, 3, 25

    A = rng.normal(size=(Nd, Nc))
    m_true = np.array([1.0, 3.0])
    g_obs = A @ m_true

    m_prior = rng.normal(loc=0.0, scale=3.0, size=(Ne, Nc))
    sim_array = m_prior @ A.T
    groups = build_local_analysis_groups(
        param_names=["scalars"],
        param_ranges=[(0, Nc)],
        param_locations={"scalars": None},
        obs_locations=[None] * Nd,
        cutoff=100.0,
    )

    m_post = update_local_analysis_schedule(m_prior, sim_array, g_obs, groups, alphas=[9.333, 7.0, 4.0, 2.0], inflation=1.05)

    prior_gap = np.linalg.norm(np.mean(m_prior, axis=0) - m_true)
    post_gap = np.linalg.norm(np.mean(m_post, axis=0) - m_true)
    assert post_gap < prior_gap


def test_truncated_pinv_ignores_noise_singular_values_beyond_ensemble_rank():
    """A rank-2 matrix polluted with ~1e-14 noise directions, as an
    ensemble-estimated response covariance always is. ``np.linalg.pinv``
    inverts those noise directions into enormous entries; capping the rank
    must not."""

    rng = np.random.default_rng(7)
    basis = rng.normal(size=(8, 8))
    low_rank = basis[:, :2] @ np.diag([1e9, 1e8]) @ basis[:, :2].T

    # ES-MDA adds `(1/alpha) * diag(cd)` before inverting. That lifts the
    # rank-deficient directions off zero -- and lands them just *above*
    # numpy's relative rcond cutoff, so `pinv` keeps and inverts them.
    # Exactly what happened on the real run: singular values ~1.5e-6
    # against a leading ~8.9e9 gave pinv entries ~8e4.
    matrix = low_rank + 1e-5 * np.eye(8)

    assert np.abs(np.linalg.pinv(matrix)).max() > 1e3  # the failure mode being guarded against
    assert np.abs(_truncated_pinv(matrix, max_rank=2)).max() < 1e-7


def test_update_local_analysis_schedule_keeps_spread_with_more_observations_than_members():
    """The exact regression that broke the first localized SPE10 CLRM run:
    with Nd >> Ne the ensemble cannot support the update, and the posterior
    collapsed to *exactly* zero spread in every cell in a single stage --
    after which nothing could recover, since a collapsed ensemble has zero
    response variance and so has every observation dropped as degenerate
    from then on."""

    np.random.seed(0)  # ES-MDA perturbs observations from the global RNG
    rng = np.random.default_rng(11)
    Ne, Nc, Nd = 16, 60, 200

    m_prior = rng.normal(loc=2.0, scale=1.0, size=(Ne, Nc))
    A = rng.normal(size=(Nd, Nc))
    sim_array = m_prior @ A.T + rng.normal(scale=1.0, size=(Ne, Nd))
    hist_vector = A @ np.full(Nc, 5.0)

    # one well at the origin, every cell within range of it: the local
    # solve still faces all Nd observations at once, so this isolates the
    # conditioning fixes rather than the neighbourhood restriction
    groups = build_local_analysis_groups(
        param_names=["field"],
        param_ranges=[(0, Nc)],
        param_locations={"field": np.zeros((Nc, 2))},
        obs_locations=[(0.0, 0.0)] * Nd,
        cutoff=100.0,
    )

    m_post = update_local_analysis_schedule(m_prior, sim_array, hist_vector, groups, alphas=[9.333, 7.0, 4.0, 2.0], inflation=3.0)

    assert np.all(np.isfinite(m_post))
    spread = m_post.max(axis=0) - m_post.min(axis=0)
    assert np.mean(spread < 1e-9) < 0.5  # the regression collapsed *every* cell


def test_update_local_analysis_schedule_conditions_each_cell_on_its_own_well():
    """Two wells far apart, each with its own cells: changing well A's
    observed value must leave well B's cells bit-for-bit untouched. This is
    the property plain covariance tapering can't offer -- there, B's cells
    sit in the same global solve as A's and are reachable through
    cross-terms in the inverted response covariance.

    Compared across two runs rather than against the prior because ES-MDA
    perturbs observations stochastically, so B's cells legitimately move
    even with no mismatch at B; what must not happen is for them to react
    to *A*."""

    rng = np.random.default_rng(5)
    Ne, Nc = 20, 8

    m_prior = rng.normal(loc=2.0, scale=1.0, size=(Ne, Nc))
    sim_array = np.stack([m_prior[:, :4].mean(axis=1), m_prior[:, 4:].mean(axis=1)], axis=1)

    cell_xy = np.array([[0.0, 0.0]] * 4 + [[10_000.0, 0.0]] * 4)
    groups = build_local_analysis_groups(
        param_names=["field"],
        param_ranges=[(0, Nc)],
        param_locations={"field": cell_xy},
        obs_locations=[(0.0, 0.0), (10_000.0, 0.0)],
        cutoff=100.0,
    )

    def run(well_a_observed):
        # both runs must see the *same* perturbation draws, or the
        # comparison below would be measuring noise rather than the
        # mismatch that was deliberately introduced
        hist_vector = np.array([well_a_observed, float(sim_array[:, 1].mean())])
        return update_local_analysis_schedule(m_prior, sim_array, hist_vector, groups, alphas=[9.333, 7.0, 4.0, 2.0],
                                              inflation=1.0, rng=np.random.default_rng(0))

    baseline = run(float(sim_array[:, 0].mean()))
    mismatched = run(5.0)

    assert abs(mismatched[:, :4].mean() - baseline[:, :4].mean()) > 0.1
    np.testing.assert_array_equal(mismatched[:, 4:], baseline[:, 4:])


def test_seeded_esmda_is_reproducible_and_unseeded_is_not():
    """The observation perturbation is the dominant source of run-to-run
    variation in a CLRM study, so it has to be pinnable."""

    prior, sim, hist = _wide_field_problem(np.random.default_rng(3))
    cd = observation_error_variance(hist, np.var(sim, axis=0), 0.05)

    a = ESMDA(m=prior, g_obs=hist, cd=cd, rng=np.random.default_rng(7)).update(prior, sim, alpha=1.0)
    b = ESMDA(m=prior, g_obs=hist, cd=cd, rng=np.random.default_rng(7)).update(prior, sim, alpha=1.0)
    np.testing.assert_allclose(a, b)

    c = ESMDA(m=prior, g_obs=hist, cd=cd, rng=np.random.default_rng(8)).update(prior, sim, alpha=1.0)
    assert not np.allclose(a, c)

    # the default must stay un-seeded: reproducibility is opt-in
    d = ESMDA(m=prior, g_obs=hist, cd=cd).update(prior, sim, alpha=1.0)
    e = ESMDA(m=prior, g_obs=hist, cd=cd).update(prior, sim, alpha=1.0)
    assert not np.allclose(d, e)
