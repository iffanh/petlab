"""ES-MDA math tests against small synthetic problems -- no simulator
needed."""

import numpy as np

from petlab.historymatch.esmda import ESMDA, clip_to_prior_range, update_plsr, update_plsr_schedule, _drop_degenerate_response_columns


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

    kept_sim, kept_hist = _drop_degenerate_response_columns(sim_array, hist_vector)

    assert kept_sim.shape[1] == 2  # the near-constant middle column is dropped
    np.testing.assert_allclose(kept_hist, [2.0, 6.0])


def test_clip_to_prior_range():
    prior = np.array([[0.0, 1.0], [2.0, 3.0]])
    posterior = np.array([[-5.0, 10.0], [1.0, 2.0]])
    clipped = clip_to_prior_range(posterior, prior)

    np.testing.assert_allclose(clipped[0], [0.0, 3.0])
    np.testing.assert_allclose(clipped[1], [1.0, 2.0])
