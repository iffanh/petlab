"""Value of information / value of clairvoyance for the Barros toy model.

Implements the workflow of Barros, Van den Hof & Jansen (2016) Fig. 5. For
each candidate observation time ``t_obs``, and for each realisation taken in
turn as the synthetic truth:

    1. build a prior ensemble of N-1 *fresh* samples (not containing the truth)
    2. robust-optimise over the prior for the whole life cycle   -> u_prior
    3. apply u_prior to the truth                                -> J_prior
    4. observe the truth at t_obs, add noise                     -> d_obs
    5. assimilate d_obs into the prior ensemble                  -> posterior
    6. re-optimise the *remaining* control steps on the posterior-> u_post
    7. apply [u_prior[:k], u_post[k:]] to the truth              -> J_post
    8. VOI = J_post - J_prior

VOC replaces steps 5-6 with "the truth is revealed", giving the upper bound.

Two things this measures that the SPE10/SPE1 studies never did: the *value*
of the information (in money, against a decision), and the ceiling on that
value (VOC). A closed-loop scheme that captures none of a large VOC is
broken; one that captures none of a ~zero VOC was never going to work.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from petlab.historymatch.esmda import ESMDA  # noqa: E402

from optimize import optimize_robust, optimize_single, steps_before  # noqa: E402
from toy_model import N_CONTROL_STEPS, PRIOR, rates, rates_ensemble, npv, sample_prior  # noqa: E402


@dataclass
class Config:
    n_truths: int = 100
    n_ensemble: int = 100          # paper: N; prior ensembles hold N-1
    obs_rel_error: float = 0.05    # paper: sigma_data = 5% of the measured value
    obs_abs_floor: float = 1.0     # absolute floor on the observation sd
    alphas: tuple = (1.0,)         # (1.0,) = single-step ES, as the paper's EnKF
    n_starts: int = 3
    seed: int = 0
    prior_width: float = 1.0   # scales every prior sd; see toy_model.sample_prior


def observe(u_vec, theta, t_obs, cfg: Config, rng) -> np.ndarray:
    """Noisy measurement of oil and water rate at ``t_obs`` on the truth."""
    qo, qw = rates(u_vec, theta, np.array([t_obs]))
    d = np.array([qo[0], qw[0]])
    return d + rng.normal(0.0, obs_sd(d, cfg))


def obs_sd(d: np.ndarray, cfg: Config) -> np.ndarray:
    """Observation standard deviation.

    A purely *relative* error model (5% of the measured value) collapses to
    zero on a quantity that legitimately passes through zero -- water rate
    before breakthrough is exactly that, and a near-zero sd means the update
    is told to fit a zero with near-infinite confidence. ``obs_abs_floor``
    is the absolute floor that prevents it; set it to 0 to reproduce the
    pathology deliberately.
    """
    return np.maximum(cfg.obs_rel_error * np.abs(d), cfg.obs_abs_floor)


def predicted(u_vec, ens: np.ndarray, t_obs: float) -> np.ndarray:
    """(Ne, 2) ensemble prediction of the observed quantities."""
    qo, qw = rates_ensemble(u_vec, ens, np.array([t_obs]))
    return np.column_stack([qo[:, 0], qw[:, 0]])


def assimilate(ens: np.ndarray, g: np.ndarray, d_obs: np.ndarray,
               cfg: Config, rng) -> np.ndarray:
    """ES / ES-MDA update of the 4 uncertain parameters, using petlab's own
    ESMDA so this study exercises the same update code as the reservoir
    cases."""
    cd = obs_sd(d_obs, cfg) ** 2
    es = ESMDA(m=ens, g_obs=d_obs, cd=cd, rng=rng)
    m = ens
    for alpha in cfg.alphas:
        m = es.update(m, g, alpha=alpha)
    # keep parameters physical: a and tbt must stay positive
    return np.clip(m, [1.0, 1.0, 0.0, 1.0], [np.inf, np.inf, np.inf, np.inf])


def one_truth(args):
    """One (truth, observation-time) cell of the study. Top-level so it can
    be sent to a process pool."""
    truth, t_obs, u_prior, j_prior, prior_ens, cfg_d, seed = args
    cfg = Config(**cfg_d)
    rng = np.random.default_rng(seed)
    k = steps_before(t_obs)

    # --- VOI: observe, assimilate, re-optimise -------------------------
    d_obs = observe(u_prior, truth, t_obs, cfg, rng)
    g = predicted(u_prior, prior_ens, t_obs)
    post = assimilate(prior_ens, g, d_obs, cfg, rng)
    u_voi, _ = optimize_robust(post, fixed_prefix=u_prior[:k],
                               n_starts=cfg.n_starts, seed=seed + 1)
    j_voi = npv(u_voi, truth)

    # --- VOC: the truth is revealed instead ----------------------------
    u_voc, _ = optimize_single(truth, fixed_prefix=u_prior[:k],
                               n_starts=cfg.n_starts, seed=seed + 2)
    j_voc = npv(u_voc, truth)

    return t_obs, j_voi - j_prior, j_voc - j_prior


def prepare_truth(args):
    """Per-truth setup that does not depend on the observation time: the
    prior ensemble and the prior-optimal strategy."""
    truth, cfg_d, seed = args
    cfg = Config(**cfg_d)
    rng = np.random.default_rng(seed)
    prior_ens = sample_prior(cfg.n_ensemble - 1, rng, width=cfg.prior_width)
    u_prior, _ = optimize_robust(prior_ens, n_starts=cfg.n_starts, seed=seed)
    return truth, u_prior, npv(u_prior, truth), prior_ens
