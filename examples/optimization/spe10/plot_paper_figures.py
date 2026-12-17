#!/usr/bin/env python3
"""Paper figures for the v3-generation SPE10 CLRM study: NPV summary,
structure-vs-assimilation decomposition, optimal controls, and history-match
RMSE quality -- one figure per request, all four scenarios as panels.

Scope: `v3` generation only (bigger optimizer budget), `v3e` excluded (the
CVaR run with a broken, too-large margin -- superseded by `v3f`). See
docs/CLRM_STUDY.md Sec. 19.

    python3 examples/optimization/spe10/plot_paper_figures.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "src"))
from petlab import objective as obj  # noqa: E402
from petlab.io import resample  # noqa: E402

plt.rcParams.update({
    "font.size": 16,
    "axes.titlesize": 19,
    "axes.labelsize": 18,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 15,
    "figure.titlesize": 21,
})

B = "simulations/clrm/study"
OUT = "docs/figures"
GEN = "v3"
SCENARIOS = [("", "unconstrained"), ("c", "capped"), ("d", "demanding\n(VaR)"), ("f", "demanding\n(CVaR)")]
FOPT_TARGET = 2.30e6
WWCT_CAP = 0.90
WELLS = ["PROD1", "PROD2", "PROD3", "PROD4", "INJ1"]

C_OPENLOOP = "#888888"
C_NOASSIM = "#1f77b4"
C_CLOSED = ["#2ca02c", "#ff7f0e", "#9467bd"]  # s1 green, not red -- red is reserved for "infeasible"
C_ASSIM = "#2ca02c"
C_STRUCT = "#1f77b4"
C_BAD = "#d62728"


ARCHIVE = "archive/results"


def result(case):
    """The run's clrm_result.json from the study tree, or, without the
    simulation distillate, its copy in archive/results/ (same JSON)."""
    path = f"{B}/{case}/clrm_result.json"
    if not os.path.exists(path):
        path = f"{ARCHIVE}/{case}.json"
    return json.load(open(path))


def has_result(case):
    return (os.path.exists(f"{B}/{case}/clrm_result.json")
            or os.path.exists(f"{ARCHIVE}/{case}.json"))


def npv(case):
    return result(case)["final_truth_objective"]


def cases_for(arm):
    seeds = [s for s in (1, 2, 3) if os.path.exists(f"{B}/closed_{GEN}{arm}_s{s}/clrm_result.json")]
    return [f"openloop_{GEN}{arm}", f"noassim_{GEN}{arm}"] + [f"closed_{GEN}{arm}_s{s}" for s in seeds]


def truth_fopt(case):
    d = f"{B}/{case}/final/truth/results/summary"
    c = os.listdir(d)[0]
    return float(np.load(f"{d}/{c}/FOPT.npy")[-1])


def ensemble_npv(case):
    """Per-member full-horizon NPV at the case's last stage's ensemble
    (evaluated at that stage's x_best). Verified: `calculate_npv(...).sum(0)`
    on this ensemble has a mean that equals `predicted_objective` exactly --
    each stage's ensemble already re-simulates the *whole* horizon (elapsed
    part frozen to what was applied, remainder at the trial control), it is
    not a remaining-horizon-only figure needing a truth_objective_so_far
    offset."""
    d = result(case)
    stage = d["stages"][-1]["stage"]
    base = f"{B}/{case}/stage_{stage}/ensemble/results/summary"
    members = sorted(os.listdir(base))
    summary = {m: {k[:-4]: f"{base}/{m}/{k}" for k in os.listdir(f"{base}/{m}")} for m in members}
    deck = f"{B}/{case}/stage_{stage}/ensemble/{members[0]}/{members[0]}.DATA"
    if not os.path.exists(deck):
        # The simulation distillate omits the decks; every ensemble deck is
        # generated from the base deck, so its unit system is the same.
        deck = "data/SPE10_CLRM/SPE10_CLRM.DATA"
    unit = obj.get_unit(deck)
    return obj.calculate_npv(summary, [True] * len(members), unit).sum(axis=0)


def max_realised_violation(case):
    d = result(case)
    m = 0.0
    for s in d["stages"]:
        rcv = s.get("realised_constraint_violation") or {}
        if rcv:
            m = max(m, max(rcv.values()))
    return m


def is_infeasible(case, arm):
    if arm in ("", "c"):
        return max_realised_violation(case) > 1e-6
    if arm in ("d", "f"):
        return truth_fopt(case) < FOPT_TARGET
    return False


# ---------------------------------------------------------------- Fig 1: NPV
def fig_npv():
    """All 5 cases' ensemble NPV ECDFs overlaid in one panel per scenario,
    2x2 grid. Realised truth is a marker sitting *on* each case's own curve
    (at its empirical percentile there), not a full-height vertical line --
    5 dots read far better than 5 overlapping verticals. Ensemble mean is
    dropped -- the curve's own midpoint already shows it. Infeasible cases
    get a red-edged marker (colour palette keeps "closed s1" off red so the
    red edge always reads as the infeasibility flag, never a case colour)."""
    row_labels = ["openloop", "noassim", "closed s1", "closed s2", "closed s3"]
    fig, axes = plt.subplots(2, 2, figsize=(15, 12), sharey=True)
    for ax, (arm, label) in zip(axes.flat, SCENARIOS):
        cases = cases_for(arm)
        colors = [C_OPENLOOP, C_NOASSIM] + C_CLOSED[: len(cases) - 2]
        for case, color, rlabel in zip(cases, colors, row_labels):
            dist = np.sort(ensemble_npv(case) / 1e6)
            realised = npv(case) / 1e6
            bad = is_infeasible(case, arm)
            ys = np.arange(1, len(dist) + 1) / len(dist)
            ax.step(dist, ys, where="post", color=color, lw=2.4, alpha=.85,
                    label=rlabel if ax is axes.flat[0] else None)
            frac_below = np.searchsorted(dist, realised, side="right") / len(dist)
            ax.scatter([realised], [frac_below], color=color, s=170, zorder=5,
                       edgecolor=(C_BAD if bad else "white"), linewidth=2.5)
        ax.set_title(label)
        ax.set_xlabel("NPV [M USD]")
        ax.set_ylim(0, 1)
        ax.grid(alpha=.3)
    for ax in axes[:, 0]:
        ax.set_ylabel("cum. probability (ensemble)")
    axes.flat[0].legend(loc="upper left", fontsize=13)
    fig.tight_layout()
    p = f"{OUT}/paper_npv.png"
    fig.savefig(p, dpi=160); plt.close(fig)
    print(f"wrote {p}")


# ------------------------------------------------- Fig 2: structure vs assim
def fig_structure_assim():
    """Slope chart: openloop -> noassim -> closed (per seed), plotted as
    connected NPV levels rather than a bar of deltas. The first segment
    (one thick grey line, deterministic) is the receding-horizon/structure
    effect; the fan of coloured segments from noassim to each closed seed
    is the assimilation effect -- its spread across seeds is visible
    directly as how much the three lines diverge, not just as error bars.
    Delta labels sit off to the side (offset points, not on the segment
    midpoint) with a white backing box so they never sit on top of a line."""
    fig, axes = plt.subplots(2, 2, figsize=(15, 13), sharey=False)
    xs = [0, 1, 2]
    xlabels = ["openloop", "noassim", "closed"]
    bbox = dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1.5)
    for ax, (arm, label) in zip(axes.flat, SCENARIOS):
        ol = npv(f"openloop_{GEN}{arm}") / 1e6
        na = npv(f"noassim_{GEN}{arm}") / 1e6
        seeds = [s for s in (1, 2, 3) if os.path.exists(f"{B}/closed_{GEN}{arm}_s{s}/clrm_result.json")]
        closed = [npv(f"closed_{GEN}{arm}_s{s}") / 1e6 for s in seeds]

        ax.plot([xs[0], xs[1]], [ol, na], color="#444444", lw=4, marker="o", ms=11, zorder=3)
        ax.annotate(f"{na - ol:+.1f}", xy=(0.5, (ol + na) / 2), xytext=(-55, 20),
                    textcoords="offset points", ha="center", fontsize=15, color="#444444",
                    fontweight="bold", bbox=bbox)
        for c, color in zip(closed, C_CLOSED):
            ax.plot([xs[1], xs[2]], [na, c], color=color, lw=3, marker="o", ms=11, zorder=3)
        mean_assim = np.mean(closed) - na
        ax.annotate(f"{mean_assim:+.1f} avg", xy=(1.5, (na + np.mean(closed)) / 2), xytext=(55, -20),
                    textcoords="offset points", ha="center", fontsize=15, color=C_ASSIM,
                    fontweight="bold", bbox=bbox)
        ax.set_xticks(xs); ax.set_xticklabels(xlabels)
        ax.set_xlim(-0.15, 2.15)
        ax.set_title(label)
        ax.grid(axis="y", alpha=.3, zorder=0)
    for ax in axes[:, 0]:
        ax.set_ylabel("NPV [M USD]")
    fig.tight_layout()
    p = f"{OUT}/paper_structure_vs_assimilation.png"
    fig.savefig(p, dpi=160); plt.close(fig)
    print(f"wrote {p}")


def fig_structure_assim_column():
    """fig_structure_assim() for one journal column: the same 2x2 slope
    charts drawn at print size (3.4 in wide), so the fonts come out at
    7-8 pt in the paper without any scaling. Reads only the final NPVs,
    so archive/results/ is enough; the simulation distillate is not needed."""
    from petlab.paperstyle import COLUMN_WIDTH_IN, LABEL_PT, TICK_PT
    rc = {"font.size": LABEL_PT, "axes.titlesize": LABEL_PT, "axes.labelsize": LABEL_PT,
          "xtick.labelsize": TICK_PT, "ytick.labelsize": TICK_PT}
    with plt.rc_context(rc):
        fig, axes = plt.subplots(2, 2, figsize=(COLUMN_WIDTH_IN, 3.7))
        xs = [0, 1, 2]
        bbox = dict(facecolor="white", edgecolor="none", alpha=0.8, pad=0.8)
        for ax, (arm, label) in zip(axes.flat, SCENARIOS):
            ol = npv(f"openloop_{GEN}{arm}") / 1e6
            na = npv(f"noassim_{GEN}{arm}") / 1e6
            seeds = [s for s in (1, 2, 3) if has_result(f"closed_{GEN}{arm}_s{s}")]
            closed = [npv(f"closed_{GEN}{arm}_s{s}") / 1e6 for s in seeds]
            ax.plot([xs[0], xs[1]], [ol, na], color="#444444", lw=1.8, marker="o", ms=4, zorder=3)
            ax.annotate(f"{na - ol:+.1f}", xy=(0.5, (ol + na) / 2), xytext=(5, -4),
                        textcoords="offset points", ha="left", va="top", fontsize=TICK_PT, color="#444444",
                        fontweight="bold", bbox=bbox)
            for c, color in zip(closed, C_CLOSED):
                ax.plot([xs[1], xs[2]], [na, c], color=color, lw=1.3, marker="o", ms=4, zorder=3)
            mean_assim = np.mean(closed) - na
            # Just below the noassim level, flush right: the grey segment
            # ends at noassim and the seed lines rise from it, so this
            # corner is free.
            ax.annotate(f"{mean_assim:+.1f} avg", xy=(2.3, na), xytext=(0, -9),
                        textcoords="offset points", ha="right", va="top", fontsize=TICK_PT, color=C_ASSIM,
                        fontweight="bold", bbox=bbox)
            ax.set_xticks(xs)
            ax.set_xticklabels(["openloop", "noassim", "closed"], rotation=25, ha="right",
                               rotation_mode="anchor")
            ax.set_xlim(-0.35, 2.35)
            ax.set_title(label.replace("\n", " "))
            ax.grid(axis="y", alpha=.3, zorder=0)
        for ax in axes[:, 0]:
            ax.set_ylabel("NPV [M USD]")
        handles = [plt.Line2D([], [], color=c, lw=1.3, marker="o", ms=4) for c in C_CLOSED]
        fig.legend(handles, [f"closed s{s}" for s in (1, 2, 3)], loc="upper center",
                   ncol=3, frameon=False, fontsize=TICK_PT, bbox_to_anchor=(0.5, 1.0),
                   handlelength=1.5, columnspacing=1.2)
        fig.tight_layout(pad=0.3, h_pad=0.6, w_pad=0.5, rect=(0, 0, 1, 0.935))
        p = f"{OUT}/paper_structure_vs_assimilation_column.png"
        fig.savefig(p, dpi=400); plt.close(fig)
    print(f"wrote {p}")


# ----------------------------------------------------------- Fig 3: controls
def fig_controls():
    fig, axes = plt.subplots(len(WELLS), 4, figsize=(24, 3.1 * len(WELLS)),
                              sharex=True, sharey="row")
    for col, (arm, label) in enumerate(SCENARIOS):
        checkpoints = [0.0] + [s["checkpoint_years"] for s in
                                json.load(open(f"data/SPE10_CLRM/studies/configs/closed_{GEN}{arm}_s1.json"))["stages"]]
        n_int = len(checkpoints) - 1
        runs = [(f"openloop_{GEN}{arm}", "openloop", C_OPENLOOP, "--"),
                (f"noassim_{GEN}{arm}", "noassim", C_NOASSIM, ":")]
        runs += [(f"closed_{GEN}{arm}_s{s}", f"closed s{s}", color, "-")
                 for s, color in zip((1, 2, 3), C_CLOSED)
                 if has_result(f"closed_{GEN}{arm}_s{s}")]
        for row, well in enumerate(WELLS):
            ax = axes[row][col]
            for case, rlabel, color, ls in runs:
                ac = np.array(result(case)["applied_controls"]).reshape(n_int, len(WELLS))
                vals = ac[:, WELLS.index(well)]
                xs, ys = [], []
                for i in range(n_int):
                    xs += [checkpoints[i], checkpoints[i + 1]]
                    ys += [vals[i], vals[i]]
                ax.plot(xs, ys, color=color, ls=ls, lw=2.8,
                        label=rlabel if (row == 0 and col == 0) else None)
            ax.grid(alpha=.3)
            if col == 0:
                ax.set_ylabel(f"{well}\n[bar]")
            if row == 0:
                ax.set_title(label)
            if row == len(WELLS) - 1:
                ax.set_xlabel("years")
    axes[0][0].legend(loc="upper left", ncol=1, fontsize=13)
    fig.tight_layout()
    p = f"{OUT}/paper_controls.png"
    fig.savefig(p, dpi=160); plt.close(fig)
    print(f"wrote {p}")


TRUTH_LOG_PERMX = None


PRIOR_DIR = "data/SPE10_CLRM/studies/truth_1_singleperm"


def inc_values(path):
    """Values of a one-keyword Eclipse include (keyword line, values, '/')."""
    return np.array([float(v) for v in open(path).read().split()[1:-1]])


def truth_log_permx():
    global TRUTH_LOG_PERMX
    if TRUTH_LOG_PERMX is None:
        vals = open("data/SPE10_CLRM/studies/truth_1_singleperm/PERMX_201.INC").read().split()[1:-1]
        TRUTH_LOG_PERMX = np.log(np.array([float(v) for v in vals]))
    return TRUTH_LOG_PERMX


STEM = "SPE10_CLRM"


def deck_permx(path):
    t = open(path).read()
    i = t.index("\nPERMX\n")
    r = t[i + len("PERMX") + 2:]
    return np.array([float(x) for x in r[:r.index("/")].split()])


def member_rmse_by_stage(run):
    """Per-member (not ensemble-mean) RMSE to the truth, averaged over
    members: the initial prior (stage-0 decks) plus every stage's posterior.
    This is the number that actually reflects match quality for
    decision-making (bias AND spread); the ensemble-mean RMSE the config
    reports is bias only (Sec. 17.7)."""
    truth = truth_log_permx()
    ed = f"{B}/{run}/stage_0/ensemble"
    members_0 = sorted(int(d.split("_")[-1]) for d in os.listdir(ed)
                        if d.startswith(f"{STEM}_") and os.path.isdir(f"{ed}/{d}"))
    if members_0:
        prior = np.array([np.log(deck_permx(f"{ed}/{STEM}_{c}/{STEM}_{c}.DATA")) for c in members_0])
    else:
        # The simulation distillate omits the decks. Deck SPE10_CLRM_<c> took
        # its PERMX from PERMX_<c>.INC (IncrementalArray), so read the same
        # file-backed prior directly; case numbers from the stage-0 summaries.
        cases = sorted(int(m.split("_")[-1]) for m in os.listdir(f"{ed}/results/summary"))
        prior = np.array([np.log(inc_values(f"{PRIOR_DIR}/PERMX_{c}.INC")) for c in cases])
    out = [np.sqrt(((prior - truth) ** 2).mean(axis=1)).mean()]

    stages = sorted(int(d.split("_")[1]) for d in os.listdir(f"{B}/{run}")
                     if d.startswith("stage_") and os.path.isdir(f"{B}/{run}/{d}/posterior"))
    for st in stages:
        pd = f"{B}/{run}/stage_{st}/posterior"
        files = sorted(f for f in os.listdir(pd) if f.startswith("PERMXARR_"))
        members = np.array([np.log(np.load(f"{pd}/{f}")) for f in files])
        out.append(np.sqrt(((members - truth) ** 2).mean(axis=1)).mean())
    return out


# --------------------------------------------------------- Fig 5a: HM RMSE
def fig_hm_rmse():
    """Member-mean RMSE to truth (bias AND spread), per seed, per stage.
    `noassim`'s ensemble never changes, so it's the flat starting value."""
    fig, axes = plt.subplots(2, 2, figsize=(15, 12), sharey=False)
    for ax, (arm, label) in zip(axes.flat, SCENARIOS):
        seeds = [s for s in (1, 2, 3) if os.path.exists(f"{B}/closed_{GEN}{arm}_s{s}/clrm_result.json")]
        na_rmse = None
        for s, color in zip(seeds, C_CLOSED):
            run = f"closed_{GEN}{arm}_s{s}"
            member = member_rmse_by_stage(run)
            na_rmse = na_rmse or member[0]
            xs = list(range(len(member)))
            ax.plot(xs, member, color=color, ls="-", lw=3, marker="o", ms=9,
                    label=f"closed s{s}" if ax is axes.flat[0] else None)
        ax.axhline(na_rmse, color=C_NOASSIM, ls="--", lw=2.4,
                   label="noassim (never updates)" if ax is axes.flat[0] else None, zorder=1)
        ax.set_xlabel("stage")
        ax.set_title(label)
        ax.grid(alpha=.3)
    for ax in axes[:, 0]:
        ax.set_ylabel("member-mean PERMX RMSE to truth [log mD]")
    axes.flat[0].legend(loc="best")
    fig.tight_layout()
    p = f"{OUT}/paper_hm_rmse.png"
    fig.savefig(p, dpi=160); plt.close(fig)
    print(f"wrote {p}")


def truth_summary_dir(case):
    d = f"{B}/{case}/final/truth/results/summary"
    return f"{d}/{os.listdir(d)[0]}"


def load_truth_series(case, key):
    p = truth_summary_dir(case)
    return np.load(f"{p}/YEARS.npy"), np.load(f"{p}/{key}.npy")


# ------------------------------------------------ Fig: HM validity (general)
def fig_prior_posterior_validity(arm="", arm_label="unconstrained"):
    """Does HM + optimisation work in general? Ensemble P10-P90 band, prior
    (stage 0, seed 1 -- the applied stage-0 controls, and so the simulated
    prior response, can differ by scenario, so this is NOT reused across
    scenarios) vs each closed seed's own final-stage posterior, against the
    realised truth, for the 3 field production quantities the history match
    is actually conditioned on. A band that both narrows and keeps
    bracketing the truth from prior to posterior, on every seed, is the
    plot-level answer to "does this work at all"."""
    keys = [("FOPR", "field oil rate [sm3/d]"), ("FWPR", "field water rate [sm3/d]"),
            ("FWCT", "field water cut [-]")]
    seeds = [s for s in (1, 2, 3) if os.path.exists(f"{B}/closed_{GEN}{arm}_s{s}/clrm_result.json")]
    base_case = f"closed_{GEN}{arm}_s{seeds[0]}"
    prior_stage = min(int(d.split("_")[1]) for d in os.listdir(f"{B}/{base_case}")
                      if d.startswith("stage_") and os.path.isdir(f"{B}/{base_case}/{d}/ensemble/results/summary"))
    cols = [(base_case, prior_stage, "prior")]
    for s in seeds:
        case = f"closed_{GEN}{arm}_s{s}"
        stages = sorted(int(d.split("_")[1]) for d in os.listdir(f"{B}/{case}")
                        if d.startswith("stage_") and os.path.isdir(f"{B}/{case}/{d}/ensemble/results/summary"))
        cols.append((case, stages[-1], f"closed s{s}"))

    fig, axes = plt.subplots(len(keys), len(cols), figsize=(6.6 * len(cols), 4.0 * len(keys)),
                             sharex=True, sharey="row")
    ty, _ = load_truth_series(base_case, "FOPR")
    grid = np.linspace(0, ty.max(), 150)
    for col, (case, st, coltitle) in enumerate(cols):
        sd = f"{B}/{case}/stage_{st}/ensemble/results/summary"
        members = sorted(os.listdir(sd))
        for row, (key, ylabel) in enumerate(keys):
            ax = axes[row][col]
            arr = []
            for m in members:
                try:
                    yy = np.load(f"{sd}/{m}/YEARS.npy"); vv = np.load(f"{sd}/{m}/{key}.npy")
                except FileNotFoundError:
                    continue
                arr.append(resample(grid, yy, vv))
            arr = np.array(arr)
            ax.fill_between(grid, np.percentile(arr, 10, axis=0), np.percentile(arr, 90, axis=0),
                            alpha=.3, color=C_NOASSIM, label="ensemble P10-P90" if (row == 0 and col == 0) else None)
            ax.plot(grid, arr.mean(0), color=C_NOASSIM, lw=2,
                    label="ensemble mean" if (row == 0 and col == 0) else None)
            yt, vt = load_truth_series(case, key)
            ax.plot(yt, vt, color="black", lw=2.4, label="realised truth" if (row == 0 and col == 0) else None)
            if row == 0:
                ax.set_title(coltitle, fontsize=22)
            if col == 0:
                ax.set_ylabel(ylabel, fontsize=20)
            ax.tick_params(labelsize=16)
            ax.grid(alpha=.3)
            if row == len(keys) - 1:
                ax.set_xlabel("years", fontsize=18)
    axes[0][0].legend(loc="upper left", fontsize=16)
    fig.suptitle(arm_label, fontsize=24)
    fig.tight_layout()
    p = f"{OUT}/paper_hm_validity_{arm_label.replace(' ', '_').replace('(', '').replace(')', '')}.png"
    fig.savefig(p, dpi=160); plt.close(fig)
    print(f"wrote {p}")


# --------------------------------------------- Fig: why the VaR cases fail
def fig_infeasibility_mechanism():
    """What actually happens in the demanding runs, VaR vs CVaR, paired by
    seed: one axes, 3 pairs of boxplots (box = quartiles, whiskers =
    P10/P90 -- P10 is the statistic VaR actually constrains), with the
    2.30e6 target and the realised truth marked. VaR pins its P10 whisker
    at/above target by construction -- that says nothing about where the
    realised truth (star) ends up, and two of three seeds land below it.
    CVaR instead pushes the whole box above target, so every seed's truth
    clears it too."""
    C_VAR, C_CVAR = C_NOASSIM, C_CLOSED[0]
    fig, ax = plt.subplots(figsize=(15, 7))
    pair_gap, within_gap = 1.0, 1.15
    positions, ends_by_pos, colors = [], [], []
    seed_centers = []
    for s in (1, 2, 3):
        base = (s - 1) * (2 * within_gap + pair_gap)
        pos_var, pos_cvar = base, base + within_gap
        seed_centers.append((pos_var + pos_cvar) / 2)
        for arm, pos, color in [("d", pos_var, C_VAR), ("f", pos_cvar, C_CVAR)]:
            case = f"closed_v3{arm}_s{s}"
            stages = sorted(int(d.split("_")[1]) for d in os.listdir(f"{B}/{case}") if d.startswith("stage_"))
            last = max(st for st in stages if os.path.isdir(f"{B}/{case}/stage_{st}/ensemble/results/summary"))
            sd = f"{B}/{case}/stage_{last}/ensemble/results/summary"
            members = sorted(os.listdir(sd))
            ends = np.array([np.load(f"{sd}/{m}/FOPT.npy")[-1] for m in members
                             if os.path.exists(f"{sd}/{m}/FOPT.npy")]) / 1e6
            truth = truth_fopt(case) / 1e6
            bad = truth < FOPT_TARGET / 1e6

            ax.boxplot(ends, positions=[pos], whis=(10, 90), showfliers=False, widths=.85,
                      boxprops=dict(color=color, linewidth=2),
                      whiskerprops=dict(color=color, linewidth=2),
                      capprops=dict(color=color, linewidth=2),
                      medianprops=dict(color=color, linewidth=2))
            ax.scatter([pos], [truth], marker="o", s=180, color=(C_BAD if bad else "black"),
                      edgecolor="black", linewidth=1, zorder=5,
                      label="realised truth" if (s == 1 and arm == "d") else None)

    ax.axhline(FOPT_TARGET / 1e6, color=C_BAD, ls="-", lw=2.2, zorder=1, label="target (2.30M)")
    from matplotlib.lines import Line2D
    proxies = [Line2D([0], [0], color=C_VAR, lw=2.5, label="VaR"),
              Line2D([0], [0], color=C_CVAR, lw=2.5, label="CVaR")]
    ax.legend(handles=proxies + ax.get_legend_handles_labels()[0], loc="upper center",
             bbox_to_anchor=(0.5, 1.16), ncol=4, fontsize=18, frameon=False)

    ax.set_xticks([p for c in seed_centers for p in (c - within_gap / 2, c + within_gap / 2)])
    ax.set_xticklabels(["VaR", "CVaR"] * 3, fontsize=17)
    trans = ax.get_xaxis_transform()
    for s, c in zip((1, 2, 3), seed_centers):
        ax.text(c, -0.12, f"seed {s}", transform=trans, ha="center", fontsize=19, fontweight="bold")
    ax.set_ylabel("end-of-horizon FOPT [M sm3]\n(box = quartiles, whiskers = P10-P90)", fontsize=17)
    ax.tick_params(axis="y", labelsize=16)
    ax.grid(axis="y", alpha=.3)
    fig.tight_layout()
    p = f"{OUT}/paper_infeasibility_mechanism.png"
    fig.savefig(p, dpi=160); plt.close(fig)
    print(f"wrote {p}")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    fig_npv()
    fig_structure_assim()
    fig_structure_assim_column()
    fig_controls()
    fig_hm_rmse()
    for arm, arm_label in SCENARIOS:
        fig_prior_posterior_validity(arm, arm_label.replace("\n", " "))
    fig_infeasibility_mechanism()
