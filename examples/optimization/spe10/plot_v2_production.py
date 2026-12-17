#!/usr/bin/env python3
"""Production plots for the unconstrained v2 SPE10 study.

Two figures:
  v2_realised_production.png -- what each CASE actually delivered on the
      truth (openloop / noassim / closed seeds / perfect), field level plus
      per-well water cut. This is what output constraints would have to bite
      on.
  v2_ensemble_fan.png -- the ensemble spread the optimiser actually saw at
      each stage of closed_v2_s1, against the realised truth. This is what a
      *robust* constraint would be evaluated over.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"xtick.labelsize": 12, "ytick.labelsize": 12})

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from petlab.io import resample  # noqa: E402

B = "simulations/clrm/study"
OUT = "docs/figures"
# GEN is the study generation ("v2" = maxIter 15/60, budget 102;
# "v3" = maxIter 200, budget 450, max_points 51). ARM is the constraint set:
# "" unconstrained, "c" per-well capping, "d" field demanding.
GEN = "v2"
ARM = ""

# `perfect` only exists for v2; it is the best bound found for this problem
# and is reused as the reference line for v3 plots, labelled as such.
PERFECT = {"v2": "perfect_v2", "v3": "perfect_v2"}


def cases(arm=None, gen=None):
    a = ARM if arm is None else arm
    g = GEN if gen is None else gen
    seeds = [i for i in (1, 2, 3) if os.path.exists(f"{B}/closed_{g}{a}_s{i}/clrm_result.json")]
    out = [(f"openloop_{g}{a}", "openloop"), (f"noassim_{g}{a}", "noassim")]
    out += [(f"closed_{g}{a}_s{i}", f"closed s{i}") for i in seeds]
    perfect = f"perfect_{g}{a}" if os.path.exists(f"{B}/perfect_{g}{a}/clrm_result.json") else PERFECT[g]
    out += [(perfect, "perfect")]
    return out


def tag(arm=None, gen=None):
    a = ARM if arm is None else arm
    g = GEN if gen is None else gen
    return f"{g}{a}"


def title_suffix(arm=None, gen=None):
    a = ARM if arm is None else arm
    g = GEN if gen is None else gen
    label = {"": "unconstrained", "c": "per-well capped (WWCT<=0.90)",
             "d": "demanding (FOPT>=2.3e6, VaR)", "f": "demanding (FOPT>=2.3e6, CVaR fixed)"}[a]
    return f"{label}, {g}"


COLORS = {"openloop": "#888888", "noassim": "#1f77b4", "closed s1": "#d62728",
          "closed s2": "#e377c2", "closed s3": "#ff7f0e", "perfect": "#2ca02c"}


def constraint_limits(arm=None, gen=None):
    """``{summary_key: limit}`` read from the arm's own config, so the line
    drawn is the constraint that actually ran -- not a number retyped here."""
    a = ARM if arm is None else arm
    path = f"data/SPE10_CLRM/studies/configs/closed_{GEN if gen is None else gen}{a}_s1.json"
    if not os.path.exists(path):
        return {}
    cons = (json.load(open(path))["prior"]["optimization"]["parameters"]
            .get("constraints") or {})
    out = {}
    for name, spec in cons.items():
        if spec.get("is_active", True):
            out[name] = (float(spec["value"]), bool(spec.get("minimum", False)))
    return out


def draw_limit(ax_, key, limits):
    """Mark the constraint on a panel, if one applies to that quantity."""
    if key not in limits:
        return
    v, is_min = limits[key]
    ax_.axhline(v, color="crimson", ls="--", lw=1.3, zorder=5)
    ax_.annotate("min" if is_min else "cap", xy=(0.02, v), xycoords=("axes fraction", "data"),
                 fontsize=13, color="crimson", va="bottom")


def truth_summary(run):
    d = f"{B}/{run}/final/truth/results/summary"
    case = os.listdir(d)[0]
    return f"{d}/{case}"


def load(run, key):
    p = truth_summary(run)
    return np.load(f"{p}/YEARS.npy"), np.load(f"{p}/{key}.npy")


def realised():
    rows = [("FOPR", "field oil rate  [sm3/d]"), ("FWPR", "field water rate  [sm3/d]"),
            ("FWIR", "field water injection  [sm3/d]"), ("FWCT", "field water cut  [-]"),
            ("FOPT", "cumulative oil  [sm3]"), ("FWPT", "cumulative water  [sm3]")]
    fig, ax = plt.subplots(3, 2, figsize=(13, 11))
    for a, (key, lab) in zip(ax.ravel(), rows):
        for run, name in cases():
            try:
                y, v = load(run, key)
            except FileNotFoundError:
                continue
            a.plot(y, v, label=name, color=COLORS[name],
                   lw=2.2 if name.startswith("closed s1") else 1.5,
                   ls="--" if name in ("openloop", "perfect") else "-")
        a.set_title(lab, fontsize=15)
        a.set_xlabel("years"); a.grid(alpha=.3)
    ax[0, 0].legend(fontsize=14, ncol=2)
    fig.suptitle(f"Realised production on the truth -- {title_suffix()}", fontsize=17)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(f"{OUT}/{tag()}_realised_production.png", dpi=140)
    print(f"wrote {OUT}/{tag()}_realised_production.png")


def per_well():
    wells = ["PROD1", "PROD2", "PROD3", "PROD4"]
    lims = constraint_limits()
    fig, ax = plt.subplots(2, 4, figsize=(16, 7))
    for j, w in enumerate(wells):
        for i, key in enumerate([f"WWCT:{w}", f"WOPR:{w}"]):
            a = ax[i, j]
            for run, name in cases():
                try:
                    y, v = load(run, key)
                except FileNotFoundError:
                    continue
                a.plot(y, v, label=name, color=COLORS[name], lw=1.4,
                       ls="--" if name in ("openloop", "perfect") else "-")
            a.set_title(key, fontsize=14); a.set_xlabel("years"); a.grid(alpha=.3)
            draw_limit(a, key, lims)
            if i == 0:
                a.set_ylim(-0.02, 1.02)
    ax[0, 0].legend(fontsize=13, ncol=2)
    fig.suptitle("Per-well water cut (top, dotted line = 0.9) and oil rate (bottom)", fontsize=17)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(f"{OUT}/{tag()}_per_well.png", dpi=140)
    print(f"wrote {OUT}/{tag()}_per_well.png")


def ensemble_fan(run=None):
    keys = ["FOPR", "FWPR", "FWCT"]
    run = run or f"closed_{GEN}{ARM}_s1"
    stages = sorted(int(d.split("_")[1]) for d in os.listdir(f"{B}/{run}") if d.startswith("stage_"))
    stages = [s for s in stages if os.path.isdir(f"{B}/{run}/stage_{s}/ensemble/results/summary")]
    # rows are different quantities (different units) so share only along a
    # row -- across stages, which is the comparison that matters here
    fig, ax = plt.subplots(len(keys), len(stages), figsize=(3.1 * len(stages), 2.7 * len(keys)),
                           squeeze=False, sharey="row", sharex=True)
    ty, _ = load(run, "FOPR")
    for c, st in enumerate(stages):
        sd = f"{B}/{run}/stage_{st}/ensemble/results/summary"
        members = sorted(os.listdir(sd))
        for r, key in enumerate(keys):
            a = ax[r][c]
            grid = np.linspace(0, ty.max(), 120)
            arr = []
            for m in members:
                try:
                    yy = np.load(f"{sd}/{m}/YEARS.npy"); vv = np.load(f"{sd}/{m}/{key}.npy")
                except FileNotFoundError:
                    continue
                arr.append(resample(grid, yy, vv))
            if not arr:
                continue
            arr = np.array(arr)
            a.fill_between(grid, np.percentile(arr, 10, axis=0), np.percentile(arr, 90, axis=0),
                           alpha=.3, color="#1f77b4", label="P10-P90" if r == 0 and c == 0 else None)
            a.plot(grid, arr.mean(0), color="#1f77b4", lw=1.3,
                   label="ens. mean" if r == 0 and c == 0 else None)
            yt, vt = load(run, key)
            a.plot(yt, vt, color="k", lw=1.6, label="realised truth" if r == 0 and c == 0 else None)
            if r == 0:
                a.set_title(f"stage {st}", fontsize=15)
            if c == 0:
                a.set_ylabel(key, fontsize=15)
            a.grid(alpha=.3); a.set_xlabel("years", fontsize=14)
    ax[0][0].legend(fontsize=13)
    fig.suptitle(f"Ensemble spread the optimiser saw at each stage ({run}, {title_suffix()})", fontsize=17)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    p = f"{OUT}/{tag()}_ensemble_fan_{run.split(chr(95))[-1]}.png"
    fig.savefig(p, dpi=140); plt.close(fig)
    print(f"wrote {p}")




def well_fan(run=None, quantity="WWPR", wells=("PROD1", "PROD2", "PROD3", "PROD4")):
    """Per-well version of ensemble_fan: rows = wells, columns = CLRM stages.

    Per-well capping constraints are the interesting case: the backup (choke
    or shut *that* well) still exists, so Theorem 25 still applies, but the
    optimiser now has to choose *which* well to give up -- which is a
    portfolio decision the field-level constraint hides.
    """
    run = run or f"closed_{GEN}{ARM}_s1"
    stages = sorted(int(d.split("_")[1]) for d in os.listdir(f"{B}/{run}") if d.startswith("stage_"))
    stages = [s for s in stages if os.path.isdir(f"{B}/{run}/stage_{s}/ensemble/results/summary")]
    # One shared y axis across every panel: the wells differ by an order of
    # magnitude in water rate, and per-row autoscaling hides that -- PROD1
    # and PROD2 look equally busy when one produces 5x the water of the
    # other. Sharing the axis makes the comparison the eye actually wants.
    fig, ax = plt.subplots(len(wells), len(stages), figsize=(3.1 * len(stages), 2.6 * len(wells)),
                           squeeze=False, sharey=True, sharex=True)
    ty, _ = load(run, "FOPR")
    grid = np.linspace(0, ty.max(), 120)
    lims = constraint_limits()
    for r, w in enumerate(wells):
        key = f"{quantity}:{w}"
        for c, st in enumerate(stages):
            a = ax[r][c]
            sd = f"{B}/{run}/stage_{st}/ensemble/results/summary"
            arr = []
            for m in sorted(os.listdir(sd)):
                try:
                    yy = np.load(f"{sd}/{m}/YEARS.npy"); vv = np.load(f"{sd}/{m}/{key}.npy")
                except FileNotFoundError:
                    continue
                arr.append(resample(grid, yy, vv))
            if arr:
                arr = np.array(arr)
                a.fill_between(grid, np.percentile(arr, 10, axis=0), np.percentile(arr, 90, axis=0),
                               alpha=.3, color="#1f77b4",
                               label="P10-P90" if r == 0 and c == 0 else None)
                a.plot(grid, arr.mean(0), color="#1f77b4", lw=1.3,
                       label="ens. mean" if r == 0 and c == 0 else None)
                a.plot(grid, np.percentile(arr, 100, axis=0), color="#1f77b4", lw=.7, ls=":",
                       label="worst member" if r == 0 and c == 0 else None)
            yt, vt = load(run, key)
            a.plot(yt, vt, color="k", lw=1.6, label="realised truth" if r == 0 and c == 0 else None)
            if r == 0:
                a.set_title(f"stage {st}", fontsize=15)
            if c == 0:
                a.set_ylabel(w, fontsize=15)
            draw_limit(a, key, lims)
            if quantity == "WWCT":
                a.set_ylim(-0.03, 1.05)
            a.grid(alpha=.3); a.set_xlabel("years", fontsize=14)
    ax[0][0].legend(fontsize=13)
    unit = {"WWPR": "water rate [sm3/d]", "WOPR": "oil rate [sm3/d]", "WWCT": "water cut [-]"}[quantity]
    fig.suptitle(f"Per-well {unit} -- ensemble spread the optimiser saw ({run}, {title_suffix()})", fontsize=17)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    seed = run.split("_")[-1]
    p = f"{OUT}/{tag()}_wellfan_{quantity}_{seed}.png"
    fig.savefig(p, dpi=140); plt.close(fig)
    print(f"wrote {p}")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    gens = sys.argv[1:] or ["v2", "v3"]
    for g in gens:
        globals()["GEN"] = g
        for arm in ("", "c", "d", "f"):
            if not os.path.isdir(f"{B}/closed_{g}{arm}_s1"):
                continue
            globals()["ARM"] = arm
            print(f"--- {g} arm {arm!r} ({title_suffix(arm, g)}) ---")
            realised()
            per_well()
            seeds = [f"s{i}" for i in (1, 2, 3)
                     if os.path.exists(f"{B}/closed_{g}{arm}_s{i}/clrm_result.json")]
            for sd in seeds:
                run = f"closed_{g}{arm}_{sd}"
                if not os.path.isdir(f"{B}/{run}"):
                    continue
                ensemble_fan(run=run)
                for q in ("WWPR", "WWCT", "WOPR"):
                    well_fan(run=run, quantity=q)
