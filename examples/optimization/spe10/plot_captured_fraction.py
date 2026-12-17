#!/usr/bin/env python3
"""Headline summary: share of the perfect-information gap captured, by
generation (v2 vs v3) and by regime (unconstrained vs per-well capped).

v2 = original optimizer budget (budget=102, max_points=26, linear
trust-region model). v3 = same config, bigger optimizer budget
(budget=450, max_points=51, diagonal-quadratic model) -- see
docs/CLRM_STUDY.md Sec. 17.6's caveat that the v2 numbers were confounded
by optimizer budget. v2c/v3c additionally add the per-well WWCT<=0.90
capping constraint; v3c uses the "timestep: remaining" fix (Sec. 18.2) so,
unlike v2c, it never hits the whole-horizon infeasibility trap (Sec. 18.1).

Each bar is stacked: bottom segment = noassim's captured share (receding-
horizon structure alone), top segment = the *additional* share assimilation
adds on top (closed mean - noassim). Numbers are read directly from
clrm_result.json's final_truth_objective; not retyped from the doc.

    python3 examples/optimization/spe10/plot_captured_fraction.py
"""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

B = "simulations/clrm/study"
ARCHIVE = "docs/results_archive/v2"
OUT = "docs/figures"

# House palette, matching plot_v2_npv_controls.py's COLORS dict.
C_NOASSIM = "#1f77b4"
C_ASSIM = "#d62728"
C_GRID = "#888888"


def npv(case: str) -> float:
    for base in (B, ARCHIVE):
        f = f"{base}/{case}/clrm_result.json"
        if os.path.exists(f):
            return json.load(open(f))["final_truth_objective"]
        f = f"{base}/{case}.json"
        if os.path.exists(f):
            return json.load(open(f))["final_truth_objective"]
    raise FileNotFoundError(case)


def closed_mean(gen: str, arm: str) -> float:
    vals = [npv(f"closed_{gen}{arm}_s{s}") for s in (1, 2, 3)]
    return sum(vals) / len(vals)


def captured(gen: str, arm: str) -> tuple[float, float]:
    """Returns (noassim_pct, closed_pct) of the arm's own perfect-vs-openloop gap."""
    ol = npv(f"openloop_{gen}{arm}")
    na = npv(f"noassim_{gen}{arm}")
    cl = closed_mean(gen, arm)
    pf = npv(f"perfect_{gen}{arm}")
    gap = pf - ol
    return 100 * (na - ol) / gap, 100 * (cl - ol) / gap


def main():
    regimes = [("", "unconstrained"), ("c", "per-well capped\n(WWCT<=0.90)")]
    gens = ["v2", "v3"]

    fig, axes = plt.subplots(1, 2, figsize=(8.5, 5.2), sharey=True)
    for ax, (arm, label) in zip(axes, regimes):
        xs = range(len(gens))
        for x, gen in zip(xs, gens):
            na_pct, cl_pct = captured(gen, arm)
            ax.bar(x, na_pct, width=0.55, color=C_NOASSIM,
                   label="noassim (structure)" if (ax is axes[0] and x == 0) else None,
                   zorder=3)
            ax.bar(x, cl_pct - na_pct, width=0.55, bottom=na_pct, color=C_ASSIM,
                   label="closed − noassim (assimilation)" if (ax is axes[0] and x == 0) else None,
                   zorder=3)
            ax.annotate(f"{cl_pct:.1f}%", xy=(x, cl_pct + 1.5), ha="center",
                        fontsize=9, fontweight="bold")
            ax.annotate(f"{na_pct:.1f}%", xy=(x, na_pct / 2), ha="center", va="center",
                        fontsize=8, color="white")
        ax.axhline(100, color=C_GRID, ls="--", lw=1, zorder=1)
        ax.annotate("perfect", xy=(1.35, 100), fontsize=8, color=C_GRID, va="center")
        ax.set_xticks(list(xs)); ax.set_xticklabels(gens)
        ax.set_title(label, fontsize=10)
        ax.set_ylim(0, 110)
        ax.grid(axis="y", alpha=.3, zorder=0)
        ax.set_xlabel("optimizer generation")

    axes[0].set_ylabel("% of (perfect − openloop) gap captured")
    axes[0].legend(fontsize=8, loc="upper left", framealpha=0.9)
    fig.suptitle("How much of the achievable gain each configuration captures,\n"
                 "before vs. after the bigger optimizer budget (v2 -> v3)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    p = f"{OUT}/captured_fraction_v2_vs_v3.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    print(f"wrote {p}")

    for gen in gens:
        for arm, label in regimes:
            na_pct, cl_pct = captured(gen, arm)
            print(f"{gen}{arm or '':<3} {label.splitlines()[0]:<22} "
                  f"noassim={na_pct:6.2f}%  closed={cl_pct:6.2f}%  "
                  f"assimilation_add={cl_pct - na_pct:6.2f} pp")


if __name__ == "__main__":
    main()
