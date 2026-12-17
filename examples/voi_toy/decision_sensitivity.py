"""Check A1: does the optimal decision actually depend on the geology?

For each of `n` prior realisations, find that realisation's own optimal
control. If those optima cluster, the robust (prior-optimal) strategy is
already near-optimal for every realisation, the value of information is
~zero, and no assimilation scheme can help. If they spread, there is a real
prize for learning.

This is the cheapest and most decisive pre-flight check there is, and it is
the one the SPE10/SPE1 studies never ran.
"""
from __future__ import annotations

import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from optimize import optimize_robust, optimize_single  # noqa: E402
from toy_model import N_CONTROL_STEPS, U_MAX, U_MIN, npv, sample_prior  # noqa: E402


def _one(a):
    th, seed = a
    u, _ = optimize_single(th, n_starts=4, seed=seed)
    return u


def main(n=40, workers=40):
    rng = np.random.default_rng(7)
    ens = sample_prior(n, rng)
    with Pool(workers) as p:
        us = np.array(p.map(_one, [(ens[i], 100 + i) for i in range(n)]))
    u_rob, _ = optimize_robust(ens, n_starts=6, seed=3)

    print(f"per-realisation optima, n={n}   (control bounds {U_MIN:g}-{U_MAX:g})\n")
    print(f"{'step':>5}{'robust u*':>11}{'mean':>9}{'sd':>8}{'min':>8}{'max':>8}{'% at a bound':>14}")
    for k in range(N_CONTROL_STEPS):
        c = us[:, k]
        at_b = np.mean((np.abs(c - U_MIN) < 1e-6) | (np.abs(c - U_MAX) < 1e-6)) * 100
        print(f"{k:>5}{u_rob[k]:>11.1f}{c.mean():>9.1f}{c.std():>8.2f}{c.min():>8.1f}{c.max():>8.1f}{at_b:>13.0f}%")

    spread = np.linalg.norm(us - us.mean(0), axis=1).mean()
    print(f"\nmean ||u*_i - mean(u*)||      = {spread:8.2f}   (control range = {U_MAX-U_MIN:g} per step)")
    print(f"mean ||u*_i - u_robust||      = {np.linalg.norm(us - u_rob, axis=1).mean():8.2f}")

    # what that spread is worth: each realisation under its own optimum vs
    # under the single robust strategy -- this IS the value of clairvoyance
    # at t=0, computed without any assimilation machinery.
    own = np.array([npv(us[i], ens[i]) for i in range(n)])
    rob = np.array([npv(u_rob, ens[i]) for i in range(n)])
    gain = own - rob
    print(f"\nNPV under own optimum vs under the robust strategy:")
    print(f"  mean gain {gain.mean():10,.1f}   median {np.median(gain):10,.1f}   max {gain.max():10,.1f}")
    print(f"  as % of NPV: {gain.mean()/rob.mean()*100:.3f}%")
    print(f"\n  => this is the VOC at t=0: the entire prize any assimilation")
    print(f"     scheme could ever compete for.")


if __name__ == "__main__":
    main(n=int(sys.argv[1]) if len(sys.argv) > 1 else 40)
