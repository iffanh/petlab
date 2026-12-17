"""Barros, Van den Hof & Jansen (2016), section 4.1 -- the decline-curve toy
reservoir used for value-of-information analysis in a CLRM framework.

No reservoir simulator: oil and water rates are closed-form functions of a
scalar control ``u`` and four uncertain parameters. That makes a full VOI
study (which the paper notes cost them >50 million forward simulations per
VOI value) tractable in seconds.

Model (paper eqs. 6-7)::

    qo(u,t) = (qo_ini + c1*u) * exp(-t / (a + u/c2))

    qw(u,t) = H(t - tbt_eff) * (qw_inf + u)
              * (1 - exp(-(t - tbt_eff) / (c4*a - u/c5)))

    with tbt_eff = tbt * (1 - u/c3)

Higher ``u`` slows the oil decline and raises initial oil rate, but brings
water breakthrough forward and raises the water rate -- so there is a real
trade-off to optimise.

NOTE on the Heaviside argument: the paper prints ``H[tbt(1 - u/c3)]``, whose
argument does not contain ``t`` and so could never switch. That is a typo;
the only reading consistent with the surrounding text ("water production
builds up exponentially from a breakthrough time modelled by a Heaviside
step function") and with their Fig. 6 is ``H(t - tbt_eff)``, which is what
is implemented here.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# --- constant parameters (paper Table 1) ---------------------------------
C1 = 0.1        # [-]        oil rate gain per unit control
C2 = 4.0        # [L3 t-2]   control -> oil decline time-constant
C3 = 150.0      # [L3 t-1]   control -> breakthrough advance
C4 = 2.0        # [-]        water build-up time-constant vs `a`
C5 = 1.33       # [L3 t-2]   control -> water build-up speed-up

# --- economics (paper Table 1) -------------------------------------------
R_OIL = 70.0    # [M L-3]
R_WATER = 10.0  # [M L-3]
R_INJ = 10.0    # [M L-3]  cost per unit injected (see TAU note below)
DISCOUNT_B = 0.10
# TAU is under-specified in the paper ("typically 1 year") and the published
# NPV anchors cannot be reproduced from Table 1 alone. Calibrated here against
# the one anchor that is scale-discriminating -- the prior NPV spread: TAU=4.0
# gives sd $11,939 against the paper's reported $11,960. The mean then lands
# ~9% above their $108,900, which no (TAU, r_inj) pair resolves exactly, so
# some convention in their eq. 2 is not recoverable from the paper. Model
# *dynamics* reproduce their Fig. 6 closely, which is what matters here.
TAU = 4.0

# --- control / horizon ----------------------------------------------------
U_MIN, U_MAX = 10.0, 50.0
T_END = 80.0
N_CONTROL_STEPS = 8      # paper: M = 8

# --- optional shut-in (backup policy) --------------------------------------
# Not in the paper. `u_vec` may optionally carry one extra element beyond
# the N_CONTROL_STEPS throttle settings: a permanent shut-in time
# T_shut in [0, T_END]. For t > T_shut, the well produces nothing -- qo and
# qw are forced to zero, not merely throttled. This matters because
# throttling alone (u in [U_MIN, U_MAX]) can *never* zero production (even
# u=0 still gives qo = qo_ini*exp(-t/a) > 0, see the docstring below) and a
# uniform rate scale-down cancels out of the water-cut ratio qw/(qo+qw)
# entirely -- so a genuine "choke or shut" backup (Theorem 25's recursive-
# feasibility argument) is not representable by the throttle control alone.
# `u_vec` without the extra element (length N_CONTROL_STEPS) behaves exactly
# as before -- shut-in is opt-in per call site, not a breaking change.

# --- uncertain parameters (paper Table 1): mean, std ----------------------
PRIOR = {
    "qo_ini": (100.0, 8.0),
    "a": (30.5, 3.67),
    "qw_inf": (132.0, 6.0),
    "tbt": (32.0, 6.0),
}
PARAM_ORDER = ["qo_ini", "a", "qw_inf", "tbt"]

# Physical lower bounds. At the published prior width these never bind
# (`a` is 4 sd above zero), but a widened prior samples deep enough into the
# tails to produce negative decline constants and negative breakthrough
# times, which are not reservoirs. Clipping rather than rejection-sampling
# keeps the ensemble size exact and the widening monotone.
PARAM_MIN = np.array([5.0, 2.0, 0.0, 2.0])


@dataclass(frozen=True)
class Realization:
    qo_ini: float
    a: float
    qw_inf: float
    tbt: float

    def as_array(self) -> np.ndarray:
        return np.array([self.qo_ini, self.a, self.qw_inf, self.tbt])

    @staticmethod
    def from_array(v) -> "Realization":
        return Realization(*(float(x) for x in np.asarray(v).ravel()[:4]))


def sample_prior(n: int, rng: np.random.Generator, width: float = 1.0) -> np.ndarray:
    """(n, 4) sample from the prior. Columns follow ``PARAM_ORDER``.

    ``width`` scales every standard deviation, leaving the means alone. It is
    the lever that controls how much the *optimal decision* varies between
    realisations, and therefore the entire size of the prize: at the
    published width (1.0) perfect knowledge is worth 0.14% of NPV, at 3.0 it
    is worth 1.5%. Results are clipped to ``PARAM_MIN``.
    """
    cols = [rng.normal(PRIOR[p][0], PRIOR[p][1] * width, n) for p in PARAM_ORDER]
    return np.maximum(np.column_stack(cols), PARAM_MIN)


def _throttle(u_vec: np.ndarray) -> np.ndarray:
    """The N_CONTROL_STEPS throttle settings, stripping the optional
    trailing shut-in time if present."""
    u_vec = np.atleast_1d(np.asarray(u_vec, dtype=float))
    return u_vec[:N_CONTROL_STEPS]


def _shut_time(u_vec: np.ndarray) -> float:
    """T_shut if `u_vec` carries it, else T_END (never shuts -- identical
    to the model before shut-in existed)."""
    u_vec = np.atleast_1d(np.asarray(u_vec, dtype=float))
    return float(u_vec[N_CONTROL_STEPS]) if len(u_vec) > N_CONTROL_STEPS else T_END


def _u_at(u_vec: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Piecewise-constant control: ``u_vec`` holds M settings, each held for
    ``T_END / M`` time units."""
    u_vec = np.atleast_1d(np.asarray(u_vec, dtype=float))
    step = T_END / len(u_vec)
    idx = np.clip((np.asarray(t, dtype=float) / step).astype(int), 0, len(u_vec) - 1)
    return u_vec[idx]


def rates(u_vec, theta: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Oil and water rate at each time in ``t`` for control ``u_vec`` and
    parameter vector ``theta`` (order = ``PARAM_ORDER``). ``u_vec`` may
    optionally carry a trailing shut-in time (see module-level note) --
    qo and qw are forced to exactly zero past it."""
    qo_ini, a, qw_inf, tbt = (float(x) for x in theta)
    t = np.asarray(t, dtype=float)
    u = _u_at(_throttle(u_vec), t)

    qo = (qo_ini + C1 * u) * np.exp(-t / (a + u / C2))

    tbt_eff = tbt * (1.0 - u / C3)
    tau_w = C4 * a - u / C5
    tau_w = np.where(tau_w <= 1e-9, 1e-9, tau_w)          # guard
    dt = t - tbt_eff
    qw = np.where(dt > 0.0, (qw_inf + u) * (1.0 - np.exp(-np.maximum(dt, 0.0) / tau_w)), 0.0)

    shut = t > _shut_time(u_vec)
    qo = np.where(shut, 0.0, qo)
    qw = np.where(shut, 0.0, qw)
    return qo, qw


def npv(u_vec, theta: np.ndarray, t_grid: np.ndarray | None = None,
        r_inj: float = R_INJ, tau: float = TAU) -> float:
    """Discounted NPV over ``[0, T_END]`` (paper eq. 2), trapezoidal in time.

    ``r_inj`` is the cost per unit of injected water. The paper's Table 1
    lists only ``ro`` and ``rw``; ``r_inj`` is exposed so the injection-cost
    convention can be calibrated against the two NPV anchors the paper
    reports (see ``calibrate.py``)."""
    if t_grid is None:
        t_grid = _DEFAULT_GRID
    qo, qw = rates(u_vec, theta, t_grid)
    u = _u_at(_throttle(u_vec), t_grid)
    u = np.where(t_grid > _shut_time(u_vec), 0.0, u)  # no injection cost once shut
    cash = qo * R_OIL - qw * R_WATER - u * r_inj
    disc = cash / (1.0 + DISCOUNT_B) ** (t_grid / tau)
    return float(np.trapezoid(disc, t_grid))


def robust_npv(u_vec, ensemble: np.ndarray, **kw) -> float:
    """Ensemble-mean NPV -- the robust objective (paper eq. 1)."""
    return float(np.mean(npv_ensemble(u_vec, ensemble, **kw)))


def rates_ensemble(u_vec, ens: np.ndarray, t: np.ndarray):
    """Vectorised over an (Ne, 4) ensemble. Returns (Ne, Nt) oil and water.
    ``u_vec`` may optionally carry a trailing shut-in time, as :func:`rates`."""
    ens = np.atleast_2d(ens)
    qo_ini = ens[:, 0:1]; a = ens[:, 1:2]; qw_inf = ens[:, 2:3]; tbt = ens[:, 3:4]
    t = np.asarray(t, dtype=float)[None, :]
    u = _u_at(_throttle(u_vec), t.ravel())[None, :]

    qo = (qo_ini + C1 * u) * np.exp(-t / (a + u / C2))
    tbt_eff = tbt * (1.0 - u / C3)
    tau_w = np.maximum(C4 * a - u / C5, 1e-9)
    dt = t - tbt_eff
    qw = np.where(dt > 0.0, (qw_inf + u) * (1.0 - np.exp(-np.maximum(dt, 0.0) / tau_w)), 0.0)

    shut = t > _shut_time(u_vec)
    qo = np.where(shut, 0.0, qo)
    qw = np.where(shut, 0.0, qw)
    return qo, qw


def npv_ensemble(u_vec, ens: np.ndarray, t_grid: np.ndarray | None = None,
                 r_inj: float = R_INJ, tau: float = TAU) -> np.ndarray:
    """(Ne,) NPV per realisation -- vectorised counterpart of :func:`npv`."""
    if t_grid is None:
        t_grid = _DEFAULT_GRID
    qo, qw = rates_ensemble(u_vec, ens, t_grid)
    u = _u_at(_throttle(u_vec), t_grid)[None, :]
    u = np.where(t_grid[None, :] > _shut_time(u_vec), 0.0, u)
    cash = qo * R_OIL - qw * R_WATER - u * r_inj
    disc = cash / (1.0 + DISCOUNT_B) ** (t_grid[None, :] / tau)
    return np.trapezoid(disc, t_grid, axis=1)


_DEFAULT_GRID = np.linspace(0.0, T_END, 401)


def water_cut(u_vec, theta: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Instantaneous water cut qw/(qo+qw). ``qo`` is a strictly positive
    exponential decay in this model (never reaches zero at finite t), so no
    zero-denominator guard is needed -- unlike SPE10's WWCT, which does pass
    through 0/0 at wells not yet online."""
    qo, qw = rates(u_vec, theta, t)
    denom = qo + qw
    return np.where(denom > 0.0, np.divide(qw, denom, where=denom > 0.0, out=np.zeros_like(denom)), 0.0)


def water_cut_ensemble(u_vec, ens: np.ndarray, t: np.ndarray) -> np.ndarray:
    qo, qw = rates_ensemble(u_vec, ens, t)
    denom = qo + qw
    return np.where(denom > 0.0, np.divide(qw, denom, where=denom > 0.0, out=np.zeros_like(denom)), 0.0)


def npv_cumulative(u_vec, theta: np.ndarray, t_grid: np.ndarray | None = None,
                   r_inj: float = R_INJ, tau: float = TAU) -> np.ndarray:
    """Running discounted-cash-flow integral up to each time in ``t_grid`` --
    same integrand as :func:`npv`, but a trajectory instead of only the
    final value (for plotting NPV accrual over the horizon)."""
    if t_grid is None:
        t_grid = _DEFAULT_GRID
    qo, qw = rates(u_vec, theta, t_grid)
    u = _u_at(_throttle(u_vec), t_grid)
    u = np.where(t_grid > _shut_time(u_vec), 0.0, u)
    cash = qo * R_OIL - qw * R_WATER - u * r_inj
    disc = cash / (1.0 + DISCOUNT_B) ** (t_grid / tau)
    return np.concatenate([[0.0], np.cumsum(0.5 * (disc[1:] + disc[:-1]) * np.diff(t_grid))])


def npv_cumulative_ensemble(u_vec, ens: np.ndarray, t_grid: np.ndarray | None = None,
                            r_inj: float = R_INJ, tau: float = TAU) -> np.ndarray:
    """(Ne, Nt) running discounted-cash-flow integral -- vectorised
    counterpart of :func:`npv_cumulative`, for ensemble fan plots."""
    if t_grid is None:
        t_grid = _DEFAULT_GRID
    qo, qw = rates_ensemble(u_vec, ens, t_grid)
    u = _u_at(_throttle(u_vec), t_grid)[None, :]
    u = np.where(t_grid[None, :] > _shut_time(u_vec), 0.0, u)
    cash = qo * R_OIL - qw * R_WATER - u * r_inj
    disc = cash / (1.0 + DISCOUNT_B) ** (t_grid[None, :] / tau)
    inc = 0.5 * (disc[:, 1:] + disc[:, :-1]) * np.diff(t_grid)[None, :]
    return np.concatenate([np.zeros((disc.shape[0], 1)), np.cumsum(inc, axis=1)], axis=1)


def cumulative_oil(u_vec, theta: np.ndarray, t_grid: np.ndarray | None = None) -> np.ndarray:
    """Cumulative produced oil volume up to each time in ``t_grid`` --
    trapezoidal running integral of ``qo(t)``, undiscounted (a volume, not a
    cash flow: the toy-model analog of SPE10's FOPT)."""
    if t_grid is None:
        t_grid = _DEFAULT_GRID
    qo, _ = rates(u_vec, theta, t_grid)
    return np.concatenate([[0.0], np.cumsum(0.5 * (qo[1:] + qo[:-1]) * np.diff(t_grid))])


def cumulative_oil_ensemble(u_vec, ens: np.ndarray, t_grid: np.ndarray | None = None) -> np.ndarray:
    """(Ne, Nt) running cumulative oil -- vectorised counterpart of
    :func:`cumulative_oil`."""
    if t_grid is None:
        t_grid = _DEFAULT_GRID
    qo, _ = rates_ensemble(u_vec, ens, t_grid)
    dt = np.diff(t_grid)
    inc = 0.5 * (qo[:, 1:] + qo[:, :-1]) * dt[None, :]
    return np.concatenate([np.zeros((qo.shape[0], 1)), np.cumsum(inc, axis=1)], axis=1)
