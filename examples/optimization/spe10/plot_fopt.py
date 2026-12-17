#!/usr/bin/env python3
"""Cumulative oil (FOPT) across the three v2 arms: ensemble vs truth.

FOPT is the quantity the *demanding* constraint acts on
(`FOPT >= 2.30e6` at `timestep: last`), so what matters is the endpoint
distribution, not just the trajectory. Each panel therefore marks the
ensemble **P10** -- the statistic a 90% chance constraint on a
`minimum: True` spec actually reads -- alongside the target line.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "src"))
from petlab.io import resample  # noqa: E402

B = "simulations/clrm/study"
OUT = "docs/figures"
STEM = "SPE10_CLRM"
TARGET = 2.30e6
ARMS = [("", "unconstrained"), ("c", "per-well capped"), ("d", "demanding FOPT>=2.3e6 (VaR)"), ("f", "demanding FOPT>=2.3e6 (CVaR fixed)")]
GEN = "v2"


def truth_series(run, key="FOPT"):
    d = f"{B}/{run}/final/truth/results/summary"
    c = os.listdir(d)[0]
    return np.load(f"{d}/{c}/YEARS.npy"), np.load(f"{d}/{c}/{key}.npy")


def main(seed=1):
    stages = list(range(5))
    fig, ax = plt.subplots(len(ARMS), len(stages),
                           figsize=(3.2 * len(stages), 3.0 * len(ARMS)),
                           squeeze=False, sharey=True, sharex=True)
    for r, (arm, label) in enumerate(ARMS):
        run = f"closed_{GEN}{arm}_s{seed}"
        if not os.path.isdir(f"{B}/{run}"):
            continue
        ty, tv = truth_series(run)
        grid = np.linspace(0, ty.max(), 120)
        for c, st in enumerate(stages):
            a = ax[r][c]
            sd = f"{B}/{run}/stage_{st}/ensemble/results/summary"
            if not os.path.isdir(sd):
                continue
            arr, ends = [], []
            for m in sorted(os.listdir(sd)):
                try:
                    yy = np.load(f"{sd}/{m}/YEARS.npy"); vv = np.load(f"{sd}/{m}/FOPT.npy")
                except FileNotFoundError:
                    continue
                arr.append(resample(grid, yy, vv)); ends.append(vv[-1])
            if not arr:
                continue
            arr = np.array(arr); ends = np.array(ends)
            a.fill_between(grid, np.percentile(arr, 10, axis=0), np.percentile(arr, 90, axis=0),
                           alpha=.3, color="#2ca02c", label="P10-P90" if r == 0 and c == 0 else None)
            a.plot(grid, arr.mean(0), color="#2ca02c", lw=1.3,
                   label="ens. mean" if r == 0 and c == 0 else None)
            a.plot(grid, np.percentile(arr, 10, axis=0), color="#2ca02c", lw=.9, ls=":",
                   label="ens. P10" if r == 0 and c == 0 else None)
            a.plot(ty, tv, color="k", lw=1.7, label="realised truth" if r == 0 and c == 0 else None)
            a.axhline(TARGET, color="crimson", ls="--", lw=1.2)
            if r == 0 and c == 0:
                a.annotate("2.30e6 target", xy=(0.03, TARGET), xycoords=("axes fraction", "data"),
                           fontsize=7, color="crimson", va="bottom")
            p10 = np.percentile(ends, 10)
            a.annotate(f"end P10 {p10/1e6:.3f}M\ntruth {tv[-1]/1e6:.3f}M",
                       xy=(.97, .04), xycoords="axes fraction", ha="right", fontsize=7.5,
                       color="crimson" if p10 < TARGET else "green")
            if r == 0:
                a.set_title(f"stage {st}", fontsize=10)
            if c == 0:
                a.set_ylabel(f"{label}\nFOPT [sm3]", fontsize=9)
            a.grid(alpha=.3); a.set_xlabel("years", fontsize=8)
    ax[0][0].legend(fontsize=7, loc="upper left")
    fig.suptitle(f"Cumulative oil: ensemble vs realised truth, all three {GEN} arms "
                 f"(closed seed {seed})", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    p = f"{OUT}/{GEN}_fopt_arms_s{seed}.png"
    fig.savefig(p, dpi=140); plt.close(fig)
    print(f"wrote {p}")

    # endpoint distributions, which is what the constraint actually reads
    fig, ax = plt.subplots(1, len(ARMS), figsize=(5.2 * len(ARMS), 4.4), sharey=True)
    for i, (arm, label) in enumerate(ARMS):
        run = f"closed_{GEN}{arm}_s{seed}"
        data, labels = [], []
        for st in stages:
            sd = f"{B}/{run}/stage_{st}/ensemble/results/summary"
            if not os.path.isdir(sd):
                continue
            e = [np.load(f"{sd}/{m}/FOPT.npy")[-1] for m in sorted(os.listdir(sd))
                 if os.path.exists(f"{sd}/{m}/FOPT.npy")]
            data.append(e); labels.append(f"s{st}")
        if not data:
            continue
        ax[i].boxplot(data, tick_labels=labels, whis=(10, 90), showfliers=False)
        ax[i].axhline(TARGET, color="crimson", ls="--", lw=1.2)
        _, tv = truth_series(run)
        ax[i].axhline(tv[-1], color="k", lw=1.5)
        ax[i].annotate(f"realised truth {tv[-1]/1e6:.3f}M", xy=(0.03, tv[-1]),
                       xycoords=("axes fraction", "data"), fontsize=7.5, va="bottom")
        ax[i].set_title(label, fontsize=11); ax[i].set_xlabel("stage"); ax[i].grid(alpha=.3)
    ax[0].set_ylabel("end-of-horizon FOPT [sm3]")
    fig.suptitle("End-of-horizon FOPT distribution per stage (box = quartiles, "
                 "whiskers = P10/P90; red = 2.3e6 target)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    p = f"{OUT}/{GEN}_fopt_endpoint_s{seed}.png"
    fig.savefig(p, dpi=140); plt.close(fig)
    print(f"wrote {p}")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    gens = sys.argv[1:] or ["v2", "v3"]
    for g in gens:
        globals()["GEN"] = g
        for seed in (1, 2, 3):
            if not os.path.exists(f"{B}/closed_{g}_s{seed}/clrm_result.json"):
                continue
            print(f"--- {g} seed {seed} ---")
            main(seed=seed)
