#!/usr/bin/env python3
"""2D permeability maps: truth, prior, and all 3 closed-loop posteriors.

One row per scenario. Columns: the truth, the stage-0 ensemble mean (prior
-- identical across seeds, shown once), and the final-stage posterior
ensemble mean for each of the 3 closed seeds.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe

plt.rcParams.update({
    "font.size": 15,
    "axes.titlesize": 16,
    "axes.labelsize": 15,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 13,
})

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "src"))
from petlab import geometry  # noqa: E402

B = "simulations/clrm/study"
OUT = "docs/figures"
STEM = "SPE10_CLRM"
NX = NY = 60
DECK = "data/SPE10_CLRM/SPE10_CLRM.DATA"
WELLS = geometry.get_well_locations(DECK)  # {name: (I, J)}, 1-indexed


def plot_wells(ax):
    seen = set()
    for name, (i, j) in WELLS.items():
        is_inj = name.startswith("INJ")
        kind = "injector" if is_inj else "producer"
        ax.scatter(j - 1, i - 1, marker=("^" if is_inj else "o"), s=90,
                  facecolor=("#00bfff" if is_inj else "white"),
                  edgecolor="black", linewidth=1.2, zorder=5,
                  label=kind if kind not in seen else None)
        seen.add(kind)
        on_right = (j - 1) > NX / 2
        ax.annotate(name, xy=(j - 1, i - 1), xytext=(-5 if on_right else 5, 4),
                    textcoords="offset points", ha=("right" if on_right else "left"),
                    fontsize=9, color="black", fontweight="bold", zorder=6,
                    path_effects=[pe.withStroke(linewidth=2.5, foreground="white")])


def deck_array(path, kw="PERMX"):
    t = open(path).read()
    i = t.index(f"\n{kw}\n")
    r = t[i + len(kw) + 2:]
    return np.array([float(x) for x in r[:r.index("/")].split()])


PRIOR_DIR = "data/SPE10_CLRM/studies/truth_1_singleperm"


def inc_values(path):
    """Values of a one-keyword Eclipse include (keyword line, values, '/')."""
    return np.array([float(v) for v in open(path).read().split()[1:-1]])


def grid(v):
    return np.log10(np.asarray(v).reshape(NX, NY, order="F"))


def ensemble_mean(run, stage, which="prior"):
    """Mean log-PERMX of the ensemble at `stage`.

    ``which="prior"`` reads the *decks* -- the ensemble as it stood going
    **into** that stage's update. ``which="posterior"`` reads the saved
    posterior arrays, i.e. after it.

    Keep these distinct. An earlier version preferred the posterior whenever
    one existed, so a panel labelled "prior (stage 0)" was really the stage-0
    posterior -- which made the three constraint arms look like they had
    different priors. They do not: the stage-0 decks are byte-identical
    across arms (the prior is file-backed and deterministic). What differed
    was the update each arm had already applied, because each collected
    different data under different controls.
    """
    if which == "posterior":
        pd = f"{B}/{run}/stage_{stage}/posterior"
        files = sorted(f for f in os.listdir(pd) if f.startswith("PERMXARR_"))
        return np.mean([np.log(np.load(f"{pd}/{f}")) for f in files], axis=0)
    ed = f"{B}/{run}/stage_{stage}/ensemble"
    cases = sorted(int(d.split("_")[-1]) for d in os.listdir(ed)
                   if d.startswith(f"{STEM}_") and os.path.isdir(f"{ed}/{d}"))
    if not cases and stage == 0:
        # The distillate keeps no decks: the stage-0 ensemble is the
        # file-backed prior, PERMX_<case>.INC for the cases that were run.
        cases = sorted(int(f.split("_")[-1]) for f in os.listdir(f"{ed}/results/summary")
                       if f.startswith(f"{STEM}_") and f.split("_")[-1].isdigit())
        return np.mean([np.log(inc_values(f"{PRIOR_DIR}/PERMX_{c}.INC")) for c in cases], axis=0)
    return np.mean([np.log(deck_array(f"{ed}/{STEM}_{c}/{STEM}_{c}.DATA")) for c in cases], axis=0)


def truth_field(run, case):
    deck = f"{B}/{run}/truth/BASE_{STEM}_Truth/{STEM}_{case}/{STEM}_{case}.DATA"
    if not os.path.exists(deck):  # distillate: no truth deck, use the include
        return np.log(inc_values(f"{PRIOR_DIR}/PERMX_{case}.INC"))
    return np.log(deck_array(f"{B}/{run}/truth/BASE_{STEM}_Truth/{STEM}_{case}/{STEM}_{case}.DATA"))


def posterior_field(run, seeds_all_stages_cache=None):
    stages = sorted(int(d.split("_")[1]) for d in os.listdir(f"{B}/{run}") if d.startswith("stage_"))
    last = max(st for st in stages if os.path.isdir(f"{B}/{run}/stage_{st}/posterior"))
    return ensemble_mean(run, last, "posterior")


def fig_truth_prior(scenarios, vmin, vmax):
    """Truth and prior are the same field regardless of scenario or seed
    (same truth pool, same file-backed prior) -- shown once, not repeated
    per scenario."""
    arm, _, tcase, seeds = scenarios[0]
    base_run = f"closed_{GEN}{arm}_s{seeds[0]}"
    tr = truth_field(base_run, tcase)
    pri = ensemble_mean(base_run, 0, "prior")

    fig, ax = plt.subplots(1, 2, figsize=(9.5, 4.8))
    for a, (fld, title) in zip(ax, [(tr, "truth"), (pri, "prior")]):
        im = a.imshow(grid(np.exp(fld)), origin="lower", cmap="magma", vmin=vmin, vmax=vmax)
        plot_wells(a)
        a.set_title(title)
        a.set_xticks([]); a.set_yticks([])
    fig.tight_layout(rect=[0, 0.08, 0.89, 1])
    cbar_ax = fig.add_axes([0.90, 0.16, 0.02, 0.72])
    fig.colorbar(im, cax=cbar_ax, label="log10 PERMX [mD]")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=2, fontsize=11,
              bbox_to_anchor=(0.44, 0))
    p = f"{OUT}/{GEN}_perm_truth_prior.png"
    fig.savefig(p, dpi=140); plt.close(fig)
    print(f"wrote {p}")


def fig_closed_posteriors(scenarios, vmin, vmax):
    """4 (scenario) x 3 (closed seed) grid of final-stage posterior means."""
    fig, ax = plt.subplots(len(scenarios), 3, figsize=(12, 4.0 * len(scenarios) + 0.4), squeeze=False)
    for r, (arm, label, tcase, seeds) in enumerate(scenarios):
        for c, s in enumerate((1, 2, 3)):
            run = f"closed_{GEN}{arm}_s{s}"
            pos = posterior_field(run)
            im = ax[r][c].imshow(grid(np.exp(pos)), origin="lower", cmap="magma", vmin=vmin, vmax=vmax)
            plot_wells(ax[r][c])
            ax[r][c].set_title(f"{label}\nclosed s{s}" if c == 1 else f"closed s{s}")
            ax[r][c].set_xticks([]); ax[r][c].set_yticks([])
    fig.tight_layout(rect=[0, 0.03, 0.90, 1])
    cbar_ax = fig.add_axes([0.91, 0.06, 0.018, 0.90])
    fig.colorbar(im, cax=cbar_ax, label="log10 PERMX [mD]")
    fig.legend(*ax[0][0].get_legend_handles_labels(), loc="lower center", ncol=2, fontsize=11,
              bbox_to_anchor=(0.44, 0))
    p = f"{OUT}/{GEN}_perm_posteriors.png"
    fig.savefig(p, dpi=140); plt.close(fig)
    print(f"wrote {p}")


def make(gen):
    """Both permeability-map figures for one study generation."""
    globals()["GEN"] = gen
    labels = {"": "unconstrained", "c": "capped", "d": "demanding (VaR)", "f": "demanding (CVaR)"}
    scenarios = []
    for a in ("", "c", "d", "f"):
        seeds = [s for s in (1, 2, 3) if os.path.isdir(f"{B}/closed_{gen}{a}_s{s}")]
        if seeds:
            scenarios.append((a, labels[a], 201, seeds))
    if not scenarios:
        return

    base_run = f"closed_{gen}{scenarios[0][0]}_s{scenarios[0][3][0]}"
    tr = truth_field(base_run, scenarios[0][2])
    pri = ensemble_mean(base_run, 0, "prior")
    all_posteriors = [posterior_field(f"closed_{gen}{arm}_s{s}")
                      for arm, _, _, seeds in scenarios for s in seeds]
    fields = [tr, pri] + all_posteriors
    vmin = min(grid(np.exp(x)).min() for x in fields)
    vmax = max(grid(np.exp(x)).max() for x in fields)

    fig_truth_prior(scenarios, vmin, vmax)
    fig_closed_posteriors(scenarios, vmin, vmax)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for gen in (sys.argv[1:] or ["v2", "v3"]):
        make(gen)
