"""What makes the prize (value of clairvoyance) big or small?

VOC at t=0 = mean over realisations of [NPV under that realisation's own
optimum] - [NPV under the single robust strategy]. It is the entire budget
any assimilation scheme competes for. If it is ~0, closed-loop cannot win
no matter how good the update is.

This scans the two levers that control it:
  * prior width  -- how different the realisations are from each other
  * control bounds -- whether the optimum is interior or pinned at a bound
"""
from __future__ import annotations

import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import toy_model as tm  # noqa: E402
from optimize import optimize_robust, optimize_single  # noqa: E402


def _one(a):
    th, seed, lo, hi = a
    tm.U_MIN, tm.U_MAX = lo, hi
    import optimize as op
    op.U_MIN, op.U_MAX = lo, hi
    u, _ = op.optimize_single(th, n_starts=4, seed=seed)
    return u


def scan(width_mult, lo, hi, n=30, workers=30, seed=11):
    """Sample a prior scaled by ``width_mult`` and measure the prize."""
    rng = np.random.default_rng(seed)
    ens = np.column_stack([
        rng.normal(tm.PRIOR[p][0], tm.PRIOR[p][1] * width_mult, n) for p in tm.PARAM_ORDER])
    ens[:, 1] = np.maximum(ens[:, 1], 2.0)    # a > 0
    ens[:, 3] = np.maximum(ens[:, 3], 2.0)    # tbt > 0

    tm.U_MIN, tm.U_MAX = lo, hi
    import optimize as op
    op.U_MIN, op.U_MAX = lo, hi

    with Pool(workers) as p:
        us = np.array(p.map(_one, [(ens[i], 200 + i, lo, hi) for i in range(n)]))
    u_rob, _ = op.optimize_robust(ens, n_starts=6, seed=5)

    own = np.array([tm.npv(us[i], ens[i]) for i in range(n)])
    rob = np.array([tm.npv(u_rob, ens[i]) for i in range(n)])
    prize = (own - rob).mean()
    at_bound = np.mean((np.abs(us - lo) < 1e-6) | (np.abs(us - hi) < 1e-6)) * 100
    spread = np.linalg.norm(us - us.mean(0), axis=1).mean()
    return prize, prize / rob.mean() * 100, at_bound, spread, rob.mean()


if __name__ == "__main__":
    print("PRIZE = VOC at t=0 = what perfect knowledge is worth.\n")
    print(f"{'prior width':>12}{'u bounds':>14}{'prize $':>11}{'% of NPV':>11}{'% at bound':>12}{'||spread||':>12}")
    for wm in (1.0, 2.0, 3.0):
        for lo, hi in ((10.0, 50.0), (0.0, 120.0)):
            pr, pct, ab, sp, base = scan(wm, lo, hi)
            print(f"{wm:>10.1f}x{f'[{lo:g},{hi:g}]':>14}{pr:>11,.0f}{pct:>10.3f}%{ab:>11.0f}%{sp:>12.1f}")
