#!/usr/bin/env python3
"""Case-comparison views: NPV vs time, NPV vs optimizer iteration, and the
prescribed control schedule per well.

The existing helpers in ``examples/optimization/plotting.py`` are per-stage
(one subplot per CLRM stage, ensemble fan inside each). These are the
orthogonal cut: one line per *case*, so openloop / noassim / closed seeds /
perfect can be read against each other.

    python examples/optimization/spe10/plot_v2_npv_controls.py [arm ...]
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "src"))
from petlab import objective  # noqa: E402

B = "simulations/clrm/study"
OUT = "docs/figures"
CFG = "data/SPE10_CLRM/studies/configs"
COLORS = {"openloop": "#888888", "noassim": "#1f77b4", "closed s1": "#d62728",
          "closed s2": "#e377c2", "closed s3": "#ff7f0e", "perfect": "#2ca02c"}


GEN = "v2"


def cases(arm, gen=None):
    g = gen or GEN
    seeds = [i for i in (1, 2, 3) if os.path.exists(f"{B}/closed_{g}{arm}_s{i}/clrm_result.json")]
    out = [(f"openloop_{g}{arm}", "openloop"), (f"noassim_{g}{arm}", "noassim")]
    out += [(f"closed_{g}{arm}_s{i}", f"closed s{i}") for i in seeds]
    # prefer this generation's own perfect run once it exists; fall back to
    # v2's, which is the best bound found before v3 perfect was run
    perfect = f"perfect_{g}{arm}" if os.path.exists(f"{B}/perfect_{g}{arm}/clrm_result.json") else "perfect_v2"
    out += [(perfect, "perfect")]
    return out


def tag(arm, gen=None): return f"{gen or GEN}{arm}"


def label(arm, gen=None):
    lab = {"": "unconstrained", "c": "per-well capped",
           "d": "demanding FOPT>=2.3e6 (VaR)", "f": "demanding FOPT>=2.3e6 (CVaR, fixed)"}[arm]
    return f"{lab}, {gen or GEN}"


def truth_npv(run):
    """Cumulative discounted NPV on the truth, using petlab's own cashflow
    model so the curve integrates to the reported final_truth_objective."""
    d = f"{B}/{run}/final/truth/results/summary"
    case = os.listdir(d)[0]
    summary = {case: {k[:-4]: f"{d}/{case}/{k}" for k in os.listdir(f"{d}/{case}")}}
    unit = "METRIC"
    npv = objective.calculate_npv(summary, [True], unit)      # (time, realization)
    years = objective.npv_reference_years(summary)
    return years, np.cumsum(npv[:, 0])


def npv_vs_time(arm):
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    for run, name in cases(arm):
        if not os.path.isdir(f"{B}/{run}"):
            continue
        y, v = truth_npv(run)
        for a, series in ((ax[0], v), (ax[1], np.gradient(v, y))):
            a.plot(y, series, label=name, color=COLORS[name],
                   lw=2.2 if name == "closed s1" else 1.5,
                   ls="--" if name in ("openloop", "perfect") else "-")
    ax[0].set_title("cumulative discounted NPV realised on the truth"); ax[0].legend(fontsize=8)
    ax[1].set_title("rate of NPV accrual  (d/dt of the left panel)")
    ax[1].axhline(0, color="k", lw=.8)
    for a in ax:
        a.set_xlabel("years"); a.grid(alpha=.3)
    fig.suptitle(f"NPV trajectory vs time -- {label(arm)}", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p = f"{OUT}/{tag(arm)}_npv_vs_time.png"; fig.savefig(p, dpi=140); plt.close(fig)
    print(f"wrote {p}")


def npv_vs_iteration(arm):
    """Optimizer trace, evaluations concatenated across stages. `f` is the
    minimised objective (negative NPV over the *ensemble*), so it is negated
    here -- and note it is the ensemble's prediction, not the truth."""
    fig, ax = plt.subplots(figsize=(12, 5.5))
    for run, name in cases(arm):
        r = f"{B}/{run}/clrm_result.json"
        if not os.path.exists(r):
            continue
        d = json.load(open(r))
        vals, bounds, n = [], [], 0
        for st in d["stages"]:
            f = [x for x in st.get("optimizer_history", {}).get("f", []) if x is not None]
            vals += [-x for x in f]
            n += len(f); bounds.append(n)
        if not vals:
            continue
        ax.plot(np.arange(1, len(vals) + 1), vals, label=f"{name} ({len(vals)} evals)",
                color=COLORS[name], lw=1.6 if name == "closed s1" else 1.1,
                ls="--" if name in ("openloop", "perfect") else "-")
        for b in bounds[:-1]:
            ax.axvline(b, color=COLORS[name], lw=.5, alpha=.25)
    ax.set_xlabel("cumulative optimizer evaluation (stage boundaries marked faintly)")
    ax.set_ylabel("predicted ensemble-mean NPV")
    ax.grid(alpha=.3); ax.legend(fontsize=8)
    fig.suptitle(f"NPV vs optimizer iteration -- {label(arm)}", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p = f"{OUT}/{tag(arm)}_npv_vs_iteration.png"; fig.savefig(p, dpi=140); plt.close(fig)
    print(f"wrote {p}")


def control_schedule(arm):
    """Applied BHP per well as a step function over the horizon.

    Controls are ordered stage-major: index i is well ``i % 5`` in stage
    ``i // 5``, so a well's own schedule is every 5th entry.
    """
    ref = json.load(open(f"{CFG}/closed_{GEN}{arm}_s1.json"))
    names = [c["Name"] for c in ref["prior"]["controls"]]
    bounds = [(c.get("lb"), c.get("ub")) for c in ref["prior"]["controls"]]
    edges = [0.0] + [s["checkpoint_years"] for s in ref["stages"]]
    wells = [names[i].strip("$").replace("BHP1", "") for i in range(5)]

    fig, ax = plt.subplots(1, 5, figsize=(19, 4.2), sharey=True)
    for w in range(5):
        a = ax[w]
        for run, name in cases(arm):
            r = f"{B}/{run}/clrm_result.json"
            if not os.path.exists(r):
                continue
            u = np.array(json.load(open(r))["applied_controls"])[w::5]
            a.step(edges, list(u) + [u[-1]], where="post", label=name, color=COLORS[name],
                   lw=2.2 if name == "closed s1" else 1.4,
                   ls="--" if name in ("openloop", "perfect") else "-")
        lb, ub = bounds[w]
        for lim, txt in ((lb, "lb"), (ub, "ub")):
            a.axhline(lim, color="k", ls=":", lw=1)
            a.annotate(txt, xy=(0.01, lim), xycoords=("axes fraction", "data"), fontsize=7, va="bottom")
        a.axhline(170, color="crimson", ls="-.", lw=1.1)
        a.annotate("initial res. pressure 170 bar", xy=(0.02, 170), xycoords=("axes fraction", "data"),
                   fontsize=6.5, color="crimson", va="bottom")
        a.set_title(wells[w], fontsize=11); a.set_xlabel("years"); a.grid(alpha=.3)
    ax[0].set_ylabel("BHP [bar]"); ax[0].legend(fontsize=7)
    fig.suptitle(f"Prescribed control (applied BHP) per well -- {label(arm)}", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    p = f"{OUT}/{tag(arm)}_controls.png"; fig.savefig(p, dpi=140); plt.close(fig)
    print(f"wrote {p}")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for g in (sys.argv[1:] or ["v2", "v3"]):
        globals()["GEN"] = g
        for arm in ("", "c", "d", "f"):
            if not os.path.isdir(f"{B}/closed_{g}{arm}_s1"):
                continue
            print(f"--- {g} arm {arm!r} ({label(arm, g)}) ---")
            npv_vs_time(arm); npv_vs_iteration(arm); control_schedule(arm)
