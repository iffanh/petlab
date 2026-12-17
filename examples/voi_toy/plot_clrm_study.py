"""Plots for the toy CLRM study -- the toy-model analog of
``examples/optimization/spe10/plot_v2_npv_controls.py`` /
``plot_v2_production.py`` /  ``plot_fopt.py``.

    python examples/voi_toy/plot_clrm_study.py

Two families:

  npv_distribution.png, constraint_satisfaction.png
      Use the full n=100-truths sample the toy study can afford but SPE10
      never could -- the direct upgrade of SPE10's fopt_arms/fopt_endpoint
      (an ensemble-of-50 stand-in for statistics) to an actual sampling
      distribution over independent truths.

  npv_vs_time_<arm>.png, controls_<arm>.png, production_<arm>.png
      One representative truth (truth index 0, same truth reused across
      every arm/mode since ``run_clrm_study.py``'s truths array is seeded
      identically each run) -- the single-run views SPE10's npv_vs_time /
      controls / realised_production plots give, recomputed here from the
      saved ``applied_controls`` since the toy study doesn't re-simulate.
"""

from __future__ import annotations

import json
import os
import sys
import warnings
from multiprocessing import Pool

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Paper-consistent sizing: these figures are embedded (shrunk) in a
# document, so the default matplotlib sizes read as too small. Kept as
# rcParams (rather than per-call fontsize=) so every figure in this module
# -- current and future -- stays consistent without repeating numbers.
plt.rcParams.update({
    "font.size": 19,
    "axes.titlesize": 22,
    "axes.labelsize": 19,
    "xtick.labelsize": 16,
    "ytick.labelsize": 16,
    "legend.fontsize": 17,
})

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from clrm_toy import CAP_THRESHOLD, DEMAND_TARGET, run_arm, ToyCLRMConfig  # noqa: E402
from toy_model import (  # noqa: E402
    T_END, sample_prior, rates, water_cut, cumulative_oil, npv_cumulative,
    npv_cumulative_ensemble, cumulative_oil_ensemble,
)

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
OUT = RESULTS
ARMS = ("unconstrained", "capped", "demanding_var", "demanding_cvar")
MODES = ("openloop", "noassim", "closed")
COLORS = {"openloop": "#ff7f0e", "noassim": "#1f77b4", "closed": "#d62728"}
ARM_LABEL = {"unconstrained": "unconstrained", "capped": f"capped (WCT<={CAP_THRESHOLD:g})",
            "demanding_var": f"demanding VaR (oil>={DEMAND_TARGET:g})",
            "demanding_cvar": f"demanding CVaR (oil>={DEMAND_TARGET:g})"}

_T = np.linspace(0.0, T_END, 401)


def load(mode: str, arm: str) -> dict:
    return json.load(open(f"{RESULTS}/clrm_{mode}_{arm}.json"))


def _wct(qo, qw):
    """Water cut, 0 (not NaN) once shut-in makes both qo and qw exactly
    zero. toy_model.water_cut/water_cut_ensemble already handle this; this
    is for the handful of places here that compute qw/(qo+qw) inline from
    a trace's raw arrays rather than calling those functions."""
    denom = qo + qw
    return np.where(denom > 0.0, np.divide(qw, denom, where=denom > 0.0, out=np.zeros_like(denom)), 0.0)


def truths(n: int = 100, seed: int = 0) -> np.ndarray:
    """Reproduces run_clrm_study.py's truths array exactly (same seed)."""
    return sample_prior(n, np.random.default_rng(seed), width=1.0)


SCENARIO_LABEL = {"unconstrained": "unconstrained", "capped": "capped",
                  "demanding_var": "demanding VaR", "demanding_cvar": "demanding CVaR"}
SCENARIO_COLOR = {"unconstrained": "#888888", "capped": "#2ca02c",
                  "demanding_var": "#1f77b4", "demanding_cvar": "#d62728"}


def _study_seed(scenario: str, i: int) -> int:
    """Reproduces run_clrm_study.py's per-(scenario, truth) seed exactly, so
    a fresh traced re-run of truth i under a given scenario uses the
    identical ensemble/optimizer seed the archived study actually used for
    it. (``run_clrm_study.py``'s own tag variable is named ``arm`` -- not
    renamed here since that's an internal identifier, not user-facing
    text.)"""
    import zlib
    return 10_000 + 137 * i + (zlib.crc32(scenario.encode()) % 97)


def _hm_worker(args):
    """Runs one (mode, scenario, truth) with tracing on. Returns, per
    stage: the ensemble mean (bias of the point estimate used for
    history_match_rmse()'s line plot) and the per-truth ensemble RMSE
    against the truth -- sqrt(mean over the Ne members of squared error),
    used by history_match_rmse_boxplot() -- rather than the full (Ne,4)
    ensembles, to keep Pool.map's payload small across n_truths x 2 modes
    x 4 scenarios workers."""
    mode, scenario, truth, seed = args
    from clrm_toy import run_arm, ToyCLRMConfig
    trace: list = []
    run_arm(mode, scenario, truth, ToyCLRMConfig(n_ensemble=100, n_starts=4), seed=seed, trace=trace)
    means = np.array([tr["ens"].mean(axis=0) for tr in trace])
    ens_rmse = np.array([np.sqrt(((tr["ens"] - truth) ** 2).mean(axis=0)) for tr in trace])
    return truth, means, ens_rmse


def _trace_history_match(n_truths: int = 40, workers: int = 20) -> dict:
    """Traces closed/noassim across all four scenarios, once -- shared by
    history_match_rmse() and history_match_rmse_boxplot() so a caller
    generating both doesn't pay for 320 traced multi-stage optimisations
    twice. Returns {(scenario, mode): [(truth, means, ens_rmse), ...]}."""
    th = truths(n_truths)
    jobs = [(mode, scenario, th[i], _study_seed(scenario, i))
           for scenario in ARMS for mode in ("closed", "noassim") for i in range(n_truths)]
    with Pool(workers) as pool:
        results = pool.map(_hm_worker, jobs)
    out, idx = {}, 0
    for scenario in ARMS:
        for mode in ("closed", "noassim"):
            out[(scenario, mode)] = results[idx:idx + n_truths]
            idx += n_truths
    return out


def history_match_rmse(data: dict | None = None, n_truths: int = 40, workers: int = 20):
    """How well does ES-MDA's parameter update perform, per scenario? RMSE
    of the ensemble mean against the true parameter vector, per stage, per
    parameter -- the toy-model analog of the SPE10 study's RMSE-degradation
    investigation (docs/CLRM_STUDY.md), but small enough to trace every
    stage of a real sample (n_truths) rather than extrapolate from one
    ensemble-of-50.

    All four scenarios (rows), not just one: the update itself doesn't
    depend on which constraint is active, only on the applied controls and
    observed data, so rows should look the same modulo noise -- worth
    being able to see rather than assume.

    ``noassim`` (dashed) is traced identically as a no-update control: same
    stage-0 ensemble as ``closed`` (§5.5), never revised, so its flat line
    isolates what the ES-MDA update itself is doing versus anything
    incidental to the multi-stage machinery.

    No prior-sd reference line: it was the *configured* population sd,
    while stage 0's own point is the empirical RMSE of this run's specific
    n_truths sample against it -- a finite sample doesn't reproduce the
    population value exactly (confirmed directly: this run's 40 truths
    have their own empirical sd, e.g. 6.30 vs qo_ini's configured 8.0,
    ordinary n=40 sampling variation), so the line didn't mean what it
    looked like it meant and was more confusing than informative.

    This is one aggregate number per stage (RMS'd over all n_truths) --
    it shows the trend but not how much it varies truth to truth; see
    history_match_rmse_boxplot() for the full per-truth distribution at
    the prior/posterior endpoints."""
    from toy_model import PARAM_ORDER
    if data is None:
        data = _trace_history_match(n_truths, workers)

    fig, ax = plt.subplots(len(ARMS), 4, figsize=(5.2 * 4, 4.0 * len(ARMS)), sharex=True)
    for row, scenario in enumerate(ARMS):
        rmse = {}
        for mode in ("closed", "noassim"):
            res = data[(scenario, mode)]
            n_stages = res[0][1].shape[0]
            arr = np.zeros((n_stages, 4))
            for stage in range(n_stages):
                err = np.array([means[stage] - truth for truth, means, _ in res])
                arr[stage] = np.sqrt((err ** 2).mean(axis=0))
            rmse[mode] = arr
        stages = np.arange(n_stages)
        for col, pname in enumerate(PARAM_ORDER):
            a = ax[row][col]
            for mode, ls in (("noassim", "--"), ("closed", "-")):
                a.plot(stages, rmse[mode][:, col], marker="o", ms=9, color=COLORS[mode], ls=ls, lw=3,
                      label=mode if row == 0 and col == 0 else None)
            if row == 0:
                a.set_title(pname, fontsize=33)
            if col == 0:
                a.set_ylabel(SCENARIO_LABEL[scenario], fontsize=28.5)
            if row == len(ARMS) - 1:
                a.set_xlabel("stage", fontsize=27)
            a.set_xticks(stages)
            a.tick_params(axis="both", labelsize=24)
            a.grid(alpha=.3)
    ax[0][0].legend(fontsize=25.5, loc="upper right")
    fig.tight_layout()
    p = f"{OUT}/history_match_rmse.png"; fig.savefig(p, dpi=140); plt.close(fig)
    print(f"wrote {p}")


def history_match_rmse_boxplot(data: dict | None = None, n_truths: int = 40, workers: int = 20):
    """Prior vs posterior ensemble RMSE against the truth, one boxplot pair
    per parameter per scenario, across all n_truths -- the distributional
    complement to history_match_rmse()'s per-stage line, which only shows
    the trend aggregated (RMS'd) across truths, not how much that trend
    varies from one truth to the next.

    "RMSE" here is per truth: sqrt(mean over the Ne ensemble members of
    (member - truth)^2) -- the standard ensemble-quality measure, folding
    in both how biased and how spread out the ensemble is around the (at
    decision time, unknown) truth. Prior = stage 0 (shared by
    closed/noassim, §5.5); posterior = closed's final stage."""
    from toy_model import PARAM_ORDER
    if data is None:
        data = _trace_history_match(n_truths, workers)

    fig, ax = plt.subplots(len(ARMS), 4, figsize=(4.8 * 4, 4.0 * len(ARMS)))
    for row, scenario in enumerate(ARMS):
        res = data[(scenario, "closed")]
        prior = np.array([ens_rmse[0] for _, _, ens_rmse in res])
        post = np.array([ens_rmse[-1] for _, _, ens_rmse in res])
        for col, pname in enumerate(PARAM_ORDER):
            a = ax[row][col]
            bp = a.boxplot([prior[:, col], post[:, col]], tick_labels=["prior", "posterior"],
                          whis=(10, 90), showfliers=True, patch_artist=True, widths=.6)
            for patch, c in zip(bp["boxes"], ("0.6", COLORS["closed"])):
                patch.set_facecolor(c); patch.set_alpha(.45)
            if row == 0:
                a.set_title(pname, fontsize=33)
            if col == 0:
                a.set_ylabel(SCENARIO_LABEL[scenario], fontsize=28.5)
            a.grid(alpha=.3, axis="y")
            a.tick_params(axis="both", labelsize=24)
    fig.tight_layout()
    p = f"{OUT}/history_match_rmse_boxplot.png"; fig.savefig(p, dpi=140); plt.close(fig)
    print(f"wrote {p}")


def structure_vs_shut_timing():
    """Why does structure (noassim - openloop) collapse to exactly zero for
    capped but not for unconstrained? First cut at this used |T_shut
    disagreement| directly and it was wrong (kept here as the cautionary
    tale): demanding_cvar has T_shut pinned at ~T_END for *both* modes
    (never shuts in) yet still shows some of the largest structure effects
    in the whole study. Checking the actual applied_controls explains why:
    the two modes' *throttle* steps also aren't always bit-identical (only
    checked on unconstrained before generalising) -- they just don't matter
    when they land after T_shut, as they always did on the two hand-traced
    examples (unconstrained truth 90, capped truth 0) that first motivated
    this. capped's noassim and openloop routinely disagree by up to 40 units
    of throttle on steps 5-7 -- but T_shut=40 for both, so those steps are
    already dead time for both policies and the disagreement is invisible
    to production. demanding_cvar has nothing but live time (T_shut~=80),
    so the same kind of throttle disagreement (e.g. truth 67: openloop
    stays at max throttle the whole horizon, noassim throttles down to 30
    from step 2 onward) translates directly into oil rate and NPV.

    So the right measure isn't T_shut disagreement specifically, it's
    *realised production* disagreement -- max|qo_noassim(t) - qo_openloop(t)|
    against the truth's own true parameters -- which is agnostic to whether
    the underlying cause was a T_shut gap, a throttle gap, or both, and
    correctly collapses to ~0 for capped while picking up demanding_cvar's
    effect that the T_shut-only version above completely missed.

    x-axis in both panels: T_shut openloop actually chose -- how much of
    the horizon was still live when noassim started re-deciding anything.
    Left: the production-disagreement measure above. Right: the same
    x-axis against the *signed* NPV structure effect, showing the two
    track each other scenario-for-scenario."""
    fig, ax = plt.subplots(1, 2, figsize=(9.0 * 2, 7.5))
    for arm in ARMS:
        ol = load("openloop", arm)["runs"]
        na = load("noassim", arm)["runs"]
        th = truths()
        t_shut_ol = np.array([r["applied_controls"][8] for r in ol])
        npv_ol = np.array([r["npv"] for r in ol])
        npv_na = np.array([r["npv"] for r in na])
        prod_disagreement = np.array([
            np.max(np.abs(rates(np.array(o["applied_controls"]), th[i], _T)[0]
                         - rates(np.array(n["applied_controls"]), th[i], _T)[0]))
            for i, (o, n) in enumerate(zip(ol, na))
        ])
        ax[0].scatter(t_shut_ol, prod_disagreement, s=45, alpha=.6,
                      color=SCENARIO_COLOR[arm], label=ARM_LABEL[arm], edgecolor="none")
        ax[1].scatter(t_shut_ol, npv_na - npv_ol, s=45, alpha=.6,
                      color=SCENARIO_COLOR[arm], label=ARM_LABEL[arm], edgecolor="none")

    ax[0].set_xlabel("T_shut chosen by openloop (months)")
    ax[0].set_ylabel("max |oil rate(noassim) - oil rate(openloop)|")
    ax[0].set_title("realised production: how much do they disagree?")
    ax[0].grid(alpha=.3)
    ax[0].legend(fontsize=15, loc="upper left")

    ax[1].axhline(0, color="k", lw=1)
    ax[1].set_xlabel("T_shut chosen by openloop (months)")
    ax[1].set_ylabel("structure NPV (noassim - openloop)")
    ax[1].set_title("...and what that disagreement is worth")
    ax[1].grid(alpha=.3)

    fig.tight_layout()
    p = f"{OUT}/structure_vs_shut_timing.png"; fig.savefig(p, dpi=140); plt.close(fig)
    print(f"wrote {p}")


def npv_distribution():
    """Raw NPV-by-mode boxplots would put ~300-500 NPV of real signal
    against ~35,000 of truth-to-truth variance -- invisible on any sensible
    axis, the same captured-fraction-vs-noise problem SPE10 hit (docs/
    CLRM_STUDY.md 13). Since every mode is run against the *same* 100
    truths, the truth-to-truth variance is a paired nuisance term: plot the
    per-truth differences instead, which cancel it and isolate the actual
    effect of structure (noassim-openloop) and assimilation
    (closed-noassim)."""
    fig, ax = plt.subplots(1, len(ARMS), figsize=(6.6 * len(ARMS), 6.9), sharey=True)
    for a, arm in enumerate(ARMS):
        npv = {m: np.array([r["npv"] for r in load(m, arm)["runs"]]) for m in MODES}
        deltas = [npv["noassim"] - npv["openloop"], npv["closed"] - npv["noassim"],
                 npv["closed"] - npv["openloop"]]
        labels = ["structure\n(noassim-openloop)", "assimilation\n(closed-noassim)",
                 "total\n(closed-openloop)"]
        bp = ax[a].boxplot(deltas, tick_labels=labels, whis=(10, 90), showfliers=False, patch_artist=True)
        for patch in bp["boxes"]:
            patch.set_facecolor("#1f77b4"); patch.set_alpha(.35)
        ax[a].axhline(0, color="k", lw=.8)
        for i, d in enumerate(deltas):
            ax[a].annotate(f"mean {d.mean():+.0f}", xy=(i + 1, d.mean()), xytext=(0, 6),
                          textcoords="offset points", ha="center", fontsize=15, color="#d62728")
        ax[a].set_title(ARM_LABEL[arm], fontsize=21)
        ax[a].grid(alpha=.3, axis="y")
        ax[a].tick_params(axis="x", labelsize=15)
    ax[0].set_ylabel("NPV difference, paired per truth (n=100)")
    fig.tight_layout()
    p = f"{OUT}/npv_distribution.png"; fig.savefig(p, dpi=140); plt.close(fig)
    print(f"wrote {p}")


def _realised_capping(mode: str, th: np.ndarray) -> np.ndarray:
    d = load(mode, "capped")
    out = []
    for i, run in enumerate(d["runs"]):
        u = np.array(run["applied_controls"])
        out.append(water_cut(u, th[i], _T).max())
    return np.array(out)


def _realised_demanding(mode: str, arm: str, th: np.ndarray) -> np.ndarray:
    # Integrated on the default fine grid, not [0, T_END] -- see
    # clrm_toy.py's constraint_value docstring for why the 2-point grid
    # overestimates by ~34%.
    d = load(mode, arm)
    out = []
    for i, run in enumerate(d["runs"]):
        u = np.array(run["applied_controls"])
        out.append(cumulative_oil(u, th[i])[-1])
    return np.array(out)


def _realised_feasible(arm: str, mode: str, th: np.ndarray) -> np.ndarray:
    """Boolean per truth: did this policy actually satisfy its scenario's
    constraint when applied to the real reservoir -- not the optimizer's
    own ensemble-based belief at decision time (`stages[-1]["feasible"]`
    in the saved study JSON, which is what npv_by_feasibility() used to
    plot, and is a materially different thing: it's evaluated against the
    ensemble before the truth is ever consulted, so it can and does
    disagree with what actually happens on the real truth)."""
    if arm == "unconstrained":
        return np.ones(len(th), dtype=bool)
    if arm == "capped":
        return _realised_capping(mode, th) <= CAP_THRESHOLD
    return _realised_demanding(mode, arm, th) >= DEMAND_TARGET


def constraint_satisfaction():
    th = truths()
    fig, ax = plt.subplots(1, 3, figsize=(22.5, 6.9))

    data = [_realised_capping(m, th) for m in MODES]
    bp = ax[0].boxplot(data, tick_labels=MODES, whis=(10, 90), showfliers=True, patch_artist=True)
    for patch, m in zip(bp["boxes"], MODES):
        patch.set_facecolor(COLORS[m]); patch.set_alpha(.35)
    ax[0].axhline(CAP_THRESHOLD, color="crimson", ls="--", lw=1.3)
    ax[0].annotate("cap", xy=(0.02, CAP_THRESHOLD), xycoords=("axes fraction", "data"),
                  fontsize=15, color="crimson", va="bottom")
    ax[0].set_title("capped: realised max water cut", fontsize=21)
    ax[0].set_ylabel("water cut"); ax[0].grid(alpha=.3, axis="y")
    for i, m in enumerate(MODES):
        frac = 100 * (data[i] > CAP_THRESHOLD).mean()
        ax[0].annotate(f"{frac:.0f}% breach", xy=(i + 1, data[i].max()), ha="center",
                       va="bottom", fontsize=15)

    for j, arm in enumerate(("demanding_var", "demanding_cvar")):
        a = ax[j + 1]
        data = [_realised_demanding(m, arm, th) for m in MODES]
        bp = a.boxplot(data, tick_labels=MODES, whis=(10, 90), showfliers=True, patch_artist=True)
        for patch, m in zip(bp["boxes"], MODES):
            patch.set_facecolor(COLORS[m]); patch.set_alpha(.35)
        a.axhline(DEMAND_TARGET, color="crimson", ls="--", lw=1.3)
        a.annotate("target", xy=(0.02, DEMAND_TARGET), xycoords=("axes fraction", "data"),
                   fontsize=15, color="crimson", va="top")
        a.set_title(f"demanding ({'VaR' if j == 0 else 'CVaR'}): realised cumulative oil", fontsize=21)
        a.grid(alpha=.3, axis="y")
        for i, m in enumerate(MODES):
            frac = 100 * (data[i] < DEMAND_TARGET).mean()
            a.annotate(f"{frac:.0f}% miss", xy=(i + 1, data[i].min()), ha="center",
                      va="top", fontsize=15)

    fig.tight_layout()
    p = f"{OUT}/constraint_satisfaction.png"; fig.savefig(p, dpi=140); plt.close(fig)
    print(f"wrote {p}")


def npv_by_feasibility():
    """Boxplot version of docs/CLRM_STUDY_TOY.md 9.2's table: split each
    scenario's 100 truths by whether the applied policy *actually* satisfied
    the constraint on the real truth (see _realised_feasible()), and compare
    realised NPV between the feasible and infeasible groups, per mode.
    Deliberately not the optimizer's own decision-time feasibility flag
    (`stages[-1]["feasible"]`, ensemble-based, set before the truth is ever
    consulted) -- that's a different, confusing thing to split by here:
    plotting "predicted feasible" against "realised NPV" mixes a
    decision-time belief with an after-the-fact outcome, and the two don't
    even agree on which truths belong in which group. constraint_satisfaction()
    and feasibility_transitions() already use realised feasibility; this
    now matches them.

    Only `closed` shows the split as a real, informative signal -- it is
    the only mode that ever looks at the truth, so only for `closed` does
    "this truth was hard to satisfy the constraint on" line up with "this
    truth also has a lower achievable NPV". openloop/noassim groups with
    zero members (e.g. demanding_var, which no openloop/noassim truth ever
    fails) are simply omitted rather than drawn as an empty box.

    All four scenarios, in the standard ARMS order (unconstrained, capped,
    demanding_var, demanding_cvar) -- this is the first NPV comparison a
    reader sees, so it should be complete rather than only the scenarios
    that happen to have an infeasible group. unconstrained and capped are
    genuinely all-feasible now (0% breach with T_shut wired correctly, see
    optimize.py's min_shut/max_shut docstrings), so their panels are
    entirely green with no split to show -- that absence is itself the
    correct, informative result for those two, not a gap to fill."""
    scenarios = ARMS
    th = truths()
    fig, ax2d = plt.subplots(2, 2, figsize=(11.5, 11.5), sharey=True)
    ax = ax2d.flatten()
    feas_color, infeas_color = "#2ca02c", "#d62728"
    handles = [plt.Rectangle((0, 0), 1, 1, fc=feas_color, alpha=.45, label="feasible"),
              plt.Rectangle((0, 0), 1, 1, fc=infeas_color, alpha=.45, label="infeasible")]
    for a, arm in enumerate(scenarios):
        positions, data, colors, ns = [], [], [], []
        mode_ticks, mode_labels = [], []
        pos = 1.0
        for m in MODES:
            runs = load(m, arm)["runs"]
            npv = np.array([r["npv"] for r in runs])
            feas = _realised_feasible(arm, m, th)
            mode_positions = []
            for grp, mask, color in (("feasible", feas, feas_color), ("infeasible", ~feas, infeas_color)):
                n = int(mask.sum())
                if n > 0:
                    positions.append(pos)
                    data.append(npv[mask])
                    colors.append(color)
                    ns.append(n)
                    mode_positions.append(pos)
                pos += 1.0  # reserve the slot even if empty, so box widths stay comparable across panels
            # Center the tick on whichever box(es) actually got drawn for
            # this mode -- averaging in an empty (skipped) infeasible slot's
            # reserved position, as before, pushed the tick label past the
            # autoscaled axis edge whenever a mode had no infeasible group
            # at all (unconstrained/capped, now genuinely 0% breach), since
            # nothing was actually plotted out there to widen the axis to.
            mode_ticks.append(sum(mode_positions) / len(mode_positions))
            mode_labels.append(m)
            pos += 0.8  # gap between modes
        bp = ax[a].boxplot(data, positions=positions, widths=0.8, whis=(10, 90),
                           showfliers=True, patch_artist=True)
        for patch, c in zip(bp["boxes"], colors):
            patch.set_facecolor(c); patch.set_alpha(.45)
        for p, n, d in zip(positions, ns, data):
            ax[a].annotate(f"n={n}", xy=(p, d.max()), xytext=(0, 8), textcoords="offset points",
                           ha="center", va="bottom", fontsize=13.5)
        ax[a].set_xticks(mode_ticks)
        ax[a].set_xticklabels(mode_labels, fontsize=18)
        ax[a].set_title(ARM_LABEL[arm], fontsize=21)
        ax[a].grid(alpha=.3, axis="y")
        ax[a].margins(y=0.12)
        ax[a].set_ylabel("NPV", fontsize=19)
        ax[a].tick_params(axis="y", labelsize=15)
        ax[a].label_outer()  # only left column keeps y tick labels, only bottom row keeps x labels
    ax[-1].legend(handles=handles, fontsize=16.5, loc="lower right")
    fig.tight_layout()
    p = f"{OUT}/npv_by_feasibility.png"; fig.savefig(p, dpi=140); plt.close(fig)
    print(f"wrote {p}")


def npv_by_feasibility_column():
    """npv_by_feasibility() drawn for one journal column (76 mm). Same
    boxes and counts; short panel titles (the constraint levels are in
    the paper's text), NPV in thousands so the axis labels stay narrow,
    and the legend in one row above the panels."""
    from petlab.paperstyle import COLUMN_WIDTH_IN, LABEL_PT, TICK_PT
    short = {"unconstrained": "unconstrained", "capped": "capped",
             "demanding_var": "demanding VaR", "demanding_cvar": "demanding CVaR"}
    th = truths()
    feas_color, infeas_color = "#2ca02c", "#d62728"
    rc = {"font.size": LABEL_PT, "axes.titlesize": LABEL_PT, "axes.labelsize": LABEL_PT,
          "xtick.labelsize": TICK_PT, "ytick.labelsize": TICK_PT, "legend.fontsize": LABEL_PT}
    with plt.rc_context(rc):
        fig, ax2d = plt.subplots(2, 2, figsize=(COLUMN_WIDTH_IN, 3.7), sharey=True)
        ax = ax2d.flatten()
        for a, arm in enumerate(ARMS):
            positions, data, colors, ns, mode_ticks = [], [], [], [], []
            pos = 1.0
            for m in MODES:
                npv = np.array([r["npv"] for r in load(m, arm)["runs"]]) / 1e3
                feas = _realised_feasible(arm, m, th)
                mode_positions = []
                for mask, color in ((feas, feas_color), (~feas, infeas_color)):
                    if mask.sum() > 0:
                        positions.append(pos); data.append(npv[mask]); colors.append(color)
                        ns.append(int(mask.sum())); mode_positions.append(pos)
                    pos += 1.0
                mode_ticks.append(sum(mode_positions) / len(mode_positions))
                pos += 0.8
            bp = ax[a].boxplot(data, positions=positions, widths=0.8, whis=(10, 90), showfliers=True,
                               patch_artist=True,
                               flierprops=dict(markersize=2, markeredgewidth=0.4),
                               medianprops=dict(color="#ff7f0e", lw=0.8),
                               whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6),
                               boxprops=dict(lw=0.5))
            for patch, c in zip(bp["boxes"], colors):
                patch.set_facecolor(c); patch.set_alpha(.45)
            # Counts in one row along the top of the panel, coloured like
            # their box, clear of whiskers and outliers (headroom set below).
            trans = ax[a].get_xaxis_transform()
            for p_, n, c in zip(positions, ns, colors):
                ax[a].text(p_, 0.975, f"{n}", transform=trans, ha="center", va="top",
                           fontsize=TICK_PT, color={feas_color: "#1a661a", infeas_color: "#a31d1d"}[c])
            ax[a].set_xlim(min(positions) - 1.0, max(positions) + 1.0)
            ax[a].set_xticks(mode_ticks)
            ax[a].set_xticklabels(MODES, rotation=25, ha="right", rotation_mode="anchor")
            ax[a].set_title(short[arm], pad=3)
            ax[a].grid(alpha=.3, axis="y", lw=0.5)
            ax[a].margins(y=0.13)
            ax[a].set_ylabel(r"NPV [$\times 10^3$]")
            ax[a].label_outer()
        lo, hi = ax[0].get_ylim()  # shared y: room above the data for the counts
        ticks = [t for t in ax[0].get_yticks() if lo <= t <= hi]
        ax[0].set_ylim(lo, hi + 0.10 * (hi - lo))
        ax[0].set_yticks(ticks)  # no tick in the headroom
        handles = [plt.Rectangle((0, 0), 1, 1, fc=feas_color, alpha=.45, label="feasible"),
                   plt.Rectangle((0, 0), 1, 1, fc=infeas_color, alpha=.45, label="infeasible")]
        fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False,
                   bbox_to_anchor=(0.5, 1.0), handlelength=1.2, columnspacing=1.2)
        fig.tight_layout(pad=0.3, h_pad=0.6, w_pad=0.4, rect=(0, 0, 1, 0.94))
        p = f"{OUT}/npv_by_feasibility_column.png"; fig.savefig(p, dpi=600); plt.close(fig)
    print(f"wrote {p}")

def feasibility_transitions():
    """For each constrained arm, does moving from one mode to the next
    (structure: openloop->noassim; assimilation: noassim->closed; total:
    openloop->closed) rescue truths that were infeasible, break truths that
    were feasible, or leave things unchanged? Answers "does the constraint
    actually drive infeasible->feasible" directly and per-truth, rather than
    inferring it from aggregate miss-rate deltas (docs/CLRM_STUDY_TOY.md's
    original single-truth example answered a narrower question -- whether
    *assimilation* rescues a truth the constrained optimizer already
    couldn't -- and generalises badly since it was one hand-picked example
    out of only 1-4 crossings per arm).

    F->F and I->I ("unchanged") dominate every panel by construction (most
    truths are comfortably on one side of the target or the other regardless
    of mode) and are reported as text rather than plotted, since stacking
    them to scale would make the actually-interesting bars (rescued /
    broken) invisible slivers. `capped` has zero crossings in every
    transition -- the shut-in backup (docs/CLRM_STUDY_TOY.md 4) makes the
    water-cut cap non-binding at the feasibility level for every mode, so
    it is shown as an explicit "no crossings" annotation rather than an
    empty set of bars."""
    scenarios = ("capped", "demanding_var", "demanding_cvar")
    transitions = [("openloop", "noassim", "structure"), ("noassim", "closed", "assimilation"),
                   ("openloop", "closed", "total")]
    colors = {"rescued (I->F)": "#2ca02c", "broken (F->I)": "#d62728", "still infeasible (I->I)": "#7f7f7f"}

    th = truths()
    fig, ax = plt.subplots(len(scenarios), len(transitions),
                           figsize=(6.3 * len(transitions), 5.7 * len(scenarios)), sharey="row")
    for r, arm in enumerate(scenarios):
        f = {m: _realised_feasible(arm, m, th) for m in MODES}
        for c, (a_mode, b_mode, name) in enumerate(transitions):
            axis = ax[r][c]
            fa, fb = f[a_mode], f[b_mode]
            ff = int((fa & fb).sum())
            counts = {"rescued (I->F)": int((~fa & fb).sum()),
                     "broken (F->I)": int((fa & ~fb).sum()),
                     "still infeasible (I->I)": int((~fa & ~fb).sum())}
            bars = axis.bar(range(3), list(counts.values()),
                            color=[colors[k] for k in counts], alpha=.75)
            for b, v in zip(bars, counts.values()):
                axis.annotate(str(v), xy=(b.get_x() + b.get_width() / 2, v), xytext=(0, 3),
                             textcoords="offset points", ha="center", fontsize=15)
            axis.set_xticks(range(3))
            axis.set_xticklabels(["rescued", "broken", "still\ninfeas."], fontsize=14)
            axis.annotate(f"unchanged, feasible: {ff}/100", xy=(.5, .96), xycoords="axes fraction",
                         ha="center", va="top", fontsize=13.5, color="0.35")
            if all(v == 0 for v in counts.values()):
                axis.annotate("no crossings", xy=(.5, .5), xycoords="axes fraction",
                             ha="center", va="center", fontsize=16.5, color="0.5")
            if r == 0:
                axis.set_title(f"{name}\n({a_mode} -> {b_mode})", fontsize=18)
            if c == 0:
                axis.set_ylabel(f"{ARM_LABEL[arm]}\ncount of 100 truths", fontsize=16)
            axis.grid(alpha=.3, axis="y")
    fig.tight_layout()
    p = f"{OUT}/feasibility_transitions.png"; fig.savefig(p, dpi=140); plt.close(fig)
    print(f"wrote {p}")


def structure_vs_assimilation():
    """Scatter of the paired per-truth structure effect (x) against the
    paired per-truth assimilation effect (y), one point per truth, one
    panel per scenario -- the direct picture behind npv_cdf_paired.png's
    total-tracks-assimilation puzzle. `structure_i + assimilation_i =
    total_i` exactly for every truth (an iso-total line is any diagonal of
    slope -1 in this plane); the grey dashed line is `total = 0` (the
    closed/openloop break-even), the crimson dashed line is `total =
    mean(total)`. The cloud being wider along y than along x, and sloping
    from lower-right to upper-left (negative correlation, annotated per
    panel), is why summing the two does not add much extra spread beyond
    what assimilation alone already has: a truth where structure helps
    unusually much tends to be one where assimilation helps unusually
    little, and vice versa."""
    fig, ax = plt.subplots(1, len(ARMS), figsize=(7.2 * len(ARMS), 7.2))
    for a, arm in enumerate(ARMS):
        npv = {m: np.array([r["npv"] for r in load(m, arm)["runs"]]) for m in MODES}
        structure = npv["noassim"] - npv["openloop"]
        assimilation = npv["closed"] - npv["noassim"]
        total = structure + assimilation
        corr = np.corrcoef(structure, assimilation)[0, 1]
        ax[a].scatter(structure, assimilation, s=22, alpha=.55, color="#1f77b4", edgecolor="none")
        xlim, ylim = ax[a].get_xlim(), ax[a].get_ylim()
        xs = np.array(xlim)
        ax[a].plot(xs, 0 - xs, color="gray", ls="--", lw=1.1)
        ax[a].plot(xs, total.mean() - xs, color="crimson", ls="--", lw=1.3)
        ax[a].axhline(0, color="k", lw=.7); ax[a].axvline(0, color="k", lw=.7)
        ax[a].set_xlim(xlim); ax[a].set_ylim(ylim)
        ax[a].annotate(f"corr = {corr:+.2f}", xy=(.03, .96), xycoords="axes fraction",
                       fontsize=18, va="top")
        ax[a].set_title(ARM_LABEL[arm], fontsize=21)
        ax[a].set_xlabel("structure\n(noassim - openloop)")
        ax[a].grid(alpha=.3)
    ax[0].set_ylabel("assimilation\n(closed - noassim)")
    fig.tight_layout()
    p = f"{OUT}/structure_vs_assimilation.png"; fig.savefig(p, dpi=140); plt.close(fig)
    print(f"wrote {p}")


def npv_vs_time(arm: str, truth_idx: int = 0):
    th = truths()[truth_idx]
    fig, axs = plt.subplots(1, 2, figsize=(18, 6.9))
    for m in MODES:
        u = np.array(load(m, arm)["runs"][truth_idx]["applied_controls"])
        v = npv_cumulative(u, th, _T)
        for a, series in ((axs[0], v), (axs[1], np.gradient(v, _T))):
            a.plot(_T, series, label=m, color=COLORS[m], lw=2 if m == "closed" else 1.4,
                  ls="--" if m == "openloop" else "-")
    axs[0].set_title("cumulative discounted NPV"); axs[0].legend(fontsize=12)
    axs[1].set_title("NPV accrual rate"); axs[1].axhline(0, color="k", lw=.7)
    for a in axs:
        a.set_xlabel("months"); a.grid(alpha=.3)
    p = f"{OUT}/npv_vs_time_{arm}.png"; fig.savefig(p, dpi=140); plt.close(fig)
    print(f"wrote {p}")


def controls(truth_idx: int = 0):
    """All four scenarios' control schedules as subplots of one figure.
    openloop vs closed only -- noassim is omitted since §5.5 established it
    is statistically indistinguishable from openloop (they share a stage-0
    ensemble and structure alone changes nothing on this problem).

    The throttle line is truncated at T_shut rather than drawn across the
    full horizon: once shut in, qo=qw=0 regardless of what the throttle
    value nominally is (toy_model.py's rates()/npv() never look at it past
    that point), so plotting it as if it were still an active decision is
    actively misleading -- it can jump around post-shutdown for no visible
    reason, since nothing constrains it once it's moot. Clipping the step
    edges to T_shut collapses those post-shutdown segments to zero width,
    so the line simply stops there; the vertical dotted marker still shows
    exactly where."""
    from clrm_toy import STEP_DT, N_CONTROL_STEPS
    from toy_model import T_END as _T_END
    edges = np.arange(N_CONTROL_STEPS + 1) * STEP_DT
    fig, ax = plt.subplots(1, len(ARMS), figsize=(6.45 * len(ARMS), 7.2), sharey=True)
    for a, arm in zip(ax, ARMS):
        for m in ("openloop", "closed"):
            u_full = np.array(load(m, arm)["runs"][truth_idx]["applied_controls"])
            throttle = u_full[:N_CONTROL_STEPS]
            t_shut = float(u_full[N_CONTROL_STEPS]) if len(u_full) > N_CONTROL_STEPS else _T_END
            edges_i = np.clip(edges, None, t_shut)
            a.step(edges_i, list(throttle) + [throttle[-1]], where="post", label=m, color=COLORS[m],
                  lw=2.2 if m == "closed" else 1.5, ls="--" if m == "openloop" else "-")
            # A tolerance of one control step, not a bare epsilon: SLSQP
            # can land T_shut a hair short of T_END (e.g. 79.98 of 80) when
            # shutting in truly doesn't matter for this truth, and that's
            # visually indistinguishable from "never shuts" -- a 1e-6
            # cutoff drew a marker for it anyway, inconsistent with the
            # T_END-exactly case right next to it that correctly got none.
            if _T_END - t_shut > STEP_DT:
                active = min(int(t_shut / STEP_DT), N_CONTROL_STEPS - 1)
                a.axvline(t_shut, color=COLORS[m], lw=1.6, ls=":")
                a.plot([t_shut], [throttle[active]], marker="o", mfc="white", mec=COLORS[m],
                      mew=1.6, ms=6, zorder=5)
        a.set_title(ARM_LABEL[arm], fontsize=19.5)
        a.set_xlabel("months", fontsize=18); a.grid(alpha=.3)
        a.tick_params(axis="both", labelsize=16)
    ax[0].set_ylabel("control u", fontsize=18); ax[0].legend(fontsize=15)
    fig.tight_layout()
    p = f"{OUT}/controls.png"; fig.savefig(p, dpi=140); plt.close(fig)
    print(f"wrote {p}")


def controls_fan():
    """controls() for all 100 truths at once, not just one representative
    truth: min/max envelope + median of the throttle trajectory, one panel
    per scenario x mode. Min/max, not a P10-P90 band -- this is the full
    population of 100 truths, not a sample being used to infer something
    about a larger population, so there's no inferential uncertainty to
    summarize with percentiles; min/max shows exactly what the study
    actually produced, including its outliers, rather than trimming them.
    Same fix as controls() -- throttle is set to NaN for t > T_shut (rather
    than plotted as if it were still a live decision) before aggregating,
    so nanmin/nanmax naturally narrow the sample (and eventually the
    envelope runs out entirely) as more truths shut in, instead of moot
    post-shutdown values polluting it.

    That narrowing is *itself* the T_shut distribution, but only shows its
    edges (first and last truth to shut), not its shape -- so a T_shut
    histogram is added as a "basement" strip beneath the throttle range,
    sharing the same time axis. Deliberately not a twin y-axis (which would
    let each panel's histogram scale independently and invite comparing bar
    heights across panels as if they meant the same thing): every basement
    uses the same fixed height and normalizes to its own panel's peak count,
    so its only honest reading is shape/location, matching what the
    envelope above it already narrows into by construction."""
    from clrm_toy import STEP_DT, N_CONTROL_STEPS
    from toy_model import T_END as _T_END, U_MIN, U_MAX
    n_bins = 20
    bins = np.linspace(0.0, _T_END, n_bins + 1)
    bin_w = bins[1] - bins[0]
    basement_h = 0.4 * (U_MAX - U_MIN)   # height reserved below U_MIN for the histogram
    gap = 0.05 * (U_MAX - U_MIN)         # visual breathing room between histogram and envelope
    y_bottom = U_MIN - gap - basement_h

    fig, ax = plt.subplots(len(ARMS), len(MODES), figsize=(5.4 * len(MODES), 4.0 * len(ARMS)),
                           sharex=True, sharey=True)
    step_idx = np.clip((_T / STEP_DT).astype(int), 0, N_CONTROL_STEPS - 1)
    for row, arm in enumerate(ARMS):
        for col, mode in enumerate(MODES):
            runs = load(mode, arm)["runs"]
            u_t = np.full((len(runs), len(_T)), np.nan)
            t_shut_all = np.empty(len(runs))
            for i, r in enumerate(runs):
                u_full = np.array(r["applied_controls"])
                throttle = u_full[:N_CONTROL_STEPS]
                t_shut = float(u_full[N_CONTROL_STEPS]) if len(u_full) > N_CONTROL_STEPS else _T_END
                t_shut_all[i] = t_shut
                u_t[i] = np.where(_T < t_shut, throttle[step_idx], np.nan)
            a = ax[row][col]
            with warnings.catch_warnings():
                # All-NaN slice at t values past T_END for every truth in
                # this (scenario, mode) -- expected once every truth has
                # shut in, not a real problem (np.errstate doesn't catch
                # this one: it's raised via warnings, not numpy's fp state).
                warnings.simplefilter("ignore", category=RuntimeWarning)
                u_min = np.nanmin(u_t, axis=0)
                u_med = np.nanmedian(u_t, axis=0)
                u_max = np.nanmax(u_t, axis=0)
            a.fill_between(_T, u_min, u_max, color=COLORS[mode], alpha=.3, lw=0)
            a.plot(_T, u_med, color=COLORS[mode], lw=2.2)

            counts, _ = np.histogram(t_shut_all, bins=bins)
            heights = counts / counts.max() * basement_h if counts.max() > 0 else counts.astype(float)
            a.bar(bins[:-1], heights, width=bin_w * 0.9, bottom=y_bottom, align="edge",
                 color=COLORS[mode], alpha=.6, edgecolor="none")
            a.axhline(U_MIN - gap / 2, color="0.6", lw=.8, ls="-")

            if row == 0:
                a.set_title(mode, fontsize=19.5)
            if col == 0:
                a.set_ylabel(SCENARIO_LABEL[arm], fontsize=17)
            if row == len(ARMS) - 1:
                a.set_xlabel("months", fontsize=16)
            a.set_ylim(y_bottom, U_MAX + 0.08 * (U_MAX - U_MIN))
            a.set_yticks([U_MIN, 20, 30, 40, U_MAX])
            a.tick_params(axis="both", labelsize=14)
            a.grid(alpha=.3)
    fig.tight_layout()
    p = f"{OUT}/controls_fan.png"; fig.savefig(p, dpi=140); plt.close(fig)
    print(f"wrote {p}")


def production(arm: str, truth_idx: int = 0):
    th = truths()[truth_idx]
    fig, ax = plt.subplots(1, 3, figsize=(22.5, 6.6))
    for m in MODES:
        u = np.array(load(m, arm)["runs"][truth_idx]["applied_controls"])
        qo, qw = rates(u, th, _T)
        wct = _wct(qo, qw)
        for a, series, lab in ((ax[0], qo, "oil rate"), (ax[1], qw, "water rate"), (ax[2], wct, "water cut")):
            a.plot(_T, series, label=m if lab == "oil rate" else None, color=COLORS[m],
                  lw=2 if m == "closed" else 1.4, ls="--" if m == "openloop" else "-")
            a.set_title(lab, fontsize=15); a.set_xlabel("months"); a.grid(alpha=.3)
    ax[2].axhline(CAP_THRESHOLD, color="crimson", ls=":", lw=1.1)
    ax[0].legend(fontsize=12)
    p = f"{OUT}/production_{arm}.png"; fig.savefig(p, dpi=140); plt.close(fig)
    print(f"wrote {p}")


def ensemble_fan(arm: str, mode: str = "closed", truth_idx: int = 0, seed: int = 1):
    """SPE10's ensemble_fan_s*.png analog: P10-P90 band + mean of the
    ensemble's oil/water rate prediction at each stage, against the
    realised truth.

    This calls ``run_arm`` fresh (with ``trace``) rather than reading
    ``run_clrm_study.py``'s saved results, because that study never saved
    per-stage ensemble predictions -- only the final applied controls. The
    fresh run uses an explicit, stable seed rather than the study's
    original (which depended on Python's randomized ``hash()`` and is not
    recoverable -- see ``run_clrm_study.py``'s ``_tag`` fix), so its
    ``applied_controls`` will not exactly match the archived study's
    truth-0 entry for this arm/mode. It is illustrative of the ensemble's
    qualitative behaviour, not a re-derivation of one specific archived
    number."""
    th = truths()[truth_idx]
    cfg = ToyCLRMConfig(n_ensemble=100, n_starts=4)
    trace: list = []
    run_arm(mode, arm, th, cfg, seed=seed, trace=trace)

    rows = [("qo", "oil rate"), ("qw", "water rate"), ("wct", "water cut")]
    fig, ax = plt.subplots(len(rows), len(trace), figsize=(4.8 * len(trace), 4.2 * len(rows)),
                           squeeze=False, sharey="row", sharex=True)
    for c, tr in enumerate(trace):
        t = tr["t"]
        wct = _wct(tr["qo"], tr["qw"])
        qo_truth, qw_truth = rates(tr["u"], th, t)
        wct_truth = _wct(qo_truth, qw_truth)
        truth_series = {"qo": qo_truth, "qw": qw_truth, "wct": wct_truth}
        for r, (key, label) in enumerate(rows):
            a = ax[r][c]
            arr = {"qo": tr["qo"], "qw": tr["qw"], "wct": wct}[key]
            a.fill_between(t, np.percentile(arr, 10, axis=0), np.percentile(arr, 90, axis=0),
                          alpha=.3, color="#1f77b4", label="P10-P90" if r == 0 and c == 0 else None)
            a.plot(t, arr.mean(0), color="#1f77b4", lw=1.3, label="ens. mean" if r == 0 and c == 0 else None)
            a.plot(t, truth_series[key], color="k", lw=1.6,
                  label="realised truth" if r == 0 and c == 0 else None)
            if r == 0:
                a.set_title(f"stage {tr['stage']}", fontsize=15)
            if c == 0:
                a.set_ylabel(label, fontsize=15)
            if key == "wct":
                a.axhline(CAP_THRESHOLD, color="crimson", ls=":", lw=1)
            a.grid(alpha=.3); a.set_xlabel("months", fontsize=12)
    ax[0][0].legend(fontsize=10.5)
    fig.tight_layout()
    p = f"{OUT}/ensemble_fan_{mode}_{arm}.png"; fig.savefig(p, dpi=140); plt.close(fig)
    print(f"wrote {p}")


def npv_vs_time_fan(arm: str, truth_idx: int = 0, seed: int = 1):
    """NPV-vs-time as a fan (P10-P90 band + mean of cumulative discounted
    NPV, vs the realised truth), for openloop's single shot alongside
    closed's per-stage re-plans -- the NPV analog of ``ensemble_fan``,
    which does this for oil/water rate and water cut instead. Same caveat
    as ``ensemble_fan``: fresh instrumented runs with an explicit seed, not
    a re-derivation of the archived study's exact truth-0 policy."""
    th = truths()[truth_idx]
    cfg = ToyCLRMConfig(n_ensemble=100, n_starts=4)

    panels = []  # (label, t, npv_ens (Ne,Nt), u_policy)
    for mode in ("openloop", "closed"):
        trace: list = []
        run_arm(mode, arm, th, cfg, seed=seed, trace=trace)
        for tr in trace:
            label = "openloop" if mode == "openloop" else f"closed, stage {tr['stage']}"
            npv_ens = npv_cumulative_ensemble(tr["u"], tr["ens"], tr["t"])
            panels.append((label, tr["t"], npv_ens, tr["u"]))

    fig, ax = plt.subplots(1, len(panels), figsize=(5.1 * len(panels), 6.3), sharey=True)
    if len(panels) == 1:
        ax = [ax]
    for a, (label, t, npv_ens, u) in zip(ax, panels):
        a.fill_between(t, np.percentile(npv_ens, 10, axis=0), np.percentile(npv_ens, 90, axis=0),
                       alpha=.3, color="#1f77b4", label="P10-P90" if a is ax[0] else None)
        a.plot(t, npv_ens.mean(0), color="#1f77b4", lw=1.3, label="ens. mean" if a is ax[0] else None)
        truth_npv = npv_cumulative(u, th, t)
        a.plot(t, truth_npv, color="k", lw=1.6, label="realised truth" if a is ax[0] else None)
        a.set_title(label, fontsize=15)
        a.set_xlabel("months", fontsize=12); a.grid(alpha=.3)
    ax[0].set_ylabel("cumulative discounted NPV")
    ax[0].legend(fontsize=10.5)
    fig.tight_layout()
    p = f"{OUT}/npv_vs_time_fan_{arm}.png"; fig.savefig(p, dpi=140); plt.close(fig)
    print(f"wrote {p}")


def prior_posterior_fan(arm: str, truth_idx: int = 0, seed: int = 1):
    """Prior (stage 0) vs posterior (final stage) vs realised truth,
    openloop vs closed side by side, oil rate / water rate / water cut /
    cum. oil / NPV as rows. noassim is omitted -- §5.5 established it is
    statistically indistinguishable from openloop, so a third column would
    just repeat the first. The visual point: since both modes share a
    stage-0 ensemble (the seed no longer depends on `mode`, see
    docs/CLRM_STUDY_TOY.md 5.5), the pale prior band is the same width in
    both columns -- it is the *posterior* band that tells the story,
    shrinking only where a mode actually assimilates.

    The constraint line is drawn only on the row and scenario it actually
    applies to: water cut for `capped`, cumulative oil for
    `demanding_var`/`demanding_cvar` (this is why a cum. oil row exists
    separately from the oil-rate row -- the demanding constraint is on the
    cumulative quantity, not the rate). No line at all for `unconstrained`."""
    th = truths()[truth_idx]
    cfg = ToyCLRMConfig(n_ensemble=100, n_starts=4)
    modes = ("openloop", "closed")

    traces = {}
    for mode in modes:
        tr: list = []
        run_arm(mode, arm, th, cfg, seed=seed, trace=tr)
        traces[mode] = tr

    rows = [("qo", "oil rate"), ("qw", "water rate"), ("wct", "water cut"),
           ("cum_oil", "cum. oil"), ("npv", "cum. NPV")]
    fig, ax = plt.subplots(len(rows), len(modes), figsize=(6.9 * len(modes), 4.5 * len(rows)),
                           sharex=True, sharey="row")
    for r in range(len(rows)):
        ax[r][1].tick_params(labelleft=False)

    def series(tr, key):
        if key == "npv":
            return npv_cumulative_ensemble(tr["u"], tr["ens"], tr["t"])
        if key == "cum_oil":
            return cumulative_oil_ensemble(tr["u"], tr["ens"], tr["t"])
        if key == "wct":
            return _wct(tr["qo"], tr["qw"])
        return tr[key]

    def truth_series(tr, key):
        qo_t, qw_t = rates(tr["u"], th, tr["t"])
        if key == "npv":
            return npv_cumulative(tr["u"], th, tr["t"])
        if key == "cum_oil":
            return cumulative_oil(tr["u"], th, tr["t"])
        if key == "wct":
            return _wct(qo_t, qw_t)
        return qo_t if key == "qo" else qw_t

    # Constraint line only on the row/scenario it actually applies to --
    # previously the water-cut cap was drawn on every scenario's water-cut
    # row regardless of whether a cap was in force, which is misleading.
    show_constraint = {"wct": arm == "capped", "cum_oil": arm in ("demanding_var", "demanding_cvar")}
    constraint_value = {"wct": CAP_THRESHOLD, "cum_oil": DEMAND_TARGET}

    constraint_handle = None
    for c, mode in enumerate(modes):
        prior, post = traces[mode][0], traces[mode][-1]
        color = COLORS[mode]
        for r, (key, label) in enumerate(rows):
            a = ax[r][c]
            t_pr, t_po = prior["t"], post["t"]
            arr_pr, arr_po = series(prior, key), series(post, key)
            a.fill_between(t_pr, np.percentile(arr_pr, 10, axis=0), np.percentile(arr_pr, 90, axis=0),
                          color="0.55", alpha=.25, hatch="//", edgecolor="0.4", lw=0,
                          label="prior P10-P90" if r == 0 and c == 0 else None)
            a.fill_between(t_po, np.percentile(arr_po, 10, axis=0), np.percentile(arr_po, 90, axis=0),
                          color=color, alpha=.35, lw=0,
                          label="posterior P10-P90" if r == 0 and c == 0 else None)
            a.plot(t_po, arr_po.mean(0), color=color, lw=1.6,
                  label="posterior mean" if r == 0 and c == 0 else None)
            a.plot(t_po, truth_series(post, key), color="k", lw=1.8, zorder=5,
                  label="realised truth" if r == 0 and c == 0 else None)
            if show_constraint.get(key):
                line = a.axhline(constraint_value[key], color="crimson", ls="--", lw=2.2, zorder=6)
                constraint_handle = constraint_handle or line
            if r == 0:
                a.set_title(mode, fontsize=22.5)
            if c == 0:
                a.set_ylabel(label, fontsize=19.5)
            if r == len(rows) - 1:
                a.set_xlabel("months", fontsize=19.5)
            a.grid(alpha=.3)
    # The constraint line lives on a different subplot than ax[0][0], so its
    # handle has to be added to the legend explicitly -- ax.legend() only
    # picks up artists drawn on that same axes.
    handles, labels = ax[0][0].get_legend_handles_labels()
    if constraint_handle is not None:
        handles.append(constraint_handle); labels.append("constraint")
    ax[0][0].legend(handles, labels, fontsize=15, loc="upper left")
    fig.tight_layout()
    suffix = "" if truth_idx == 0 else f"_truth{truth_idx}"
    p = f"{OUT}/prior_posterior_{arm}{suffix}.png"; fig.savefig(p, dpi=140); plt.close(fig)
    print(f"wrote {p}")


def prior_posterior_fan_all(truth_idx: int = 0, seed: int = 1):
    """All four prior_posterior_fan() scenarios in one page-sized figure,
    rather than four separate ones -- same rows as prior_posterior_fan()
    minus cum. NPV (oil rate / water rate / water cut / cum. oil), but
    columns are now (scenario x mode) = 4 x 2 = 8, laid out side by side
    instead of one scenario per file.

    Built for skimming, not measuring: every row shares one y-axis across
    all 8 columns (only the leftmost column gets tick labels, and each
    axis is capped at 3 ticks) so the figure stays short enough to read on
    one page. That trades away being able to read exact values off most
    panels -- the point of this figure is whether a band's *coverage*
    looks right (does the posterior narrow, does it track the realised
    truth, does the prior comfortably contain the constraint or not), not
    its precise numbers; prior_posterior_<scenario>.png still exists,
    one full-size figure per scenario, for when the numbers themselves
    matter.

    No legend -- this is meant as a companion to the full per-scenario
    figures (which still carry one), read alongside them, not standalone.
    A thicker vertical rule between every pair of columns marks where one
    scenario's two mode-columns end and the next scenario begins, since
    without it the eight two-line headers blur into a single row of text
    at this size."""
    from matplotlib.ticker import MaxNLocator
    th = truths()[truth_idx]
    cfg = ToyCLRMConfig(n_ensemble=100, n_starts=4)
    modes = ("openloop", "closed")
    columns = [(arm, mode) for arm in ARMS for mode in modes]

    traces = {}
    for arm, mode in columns:
        tr: list = []
        run_arm(mode, arm, th, cfg, seed=seed, trace=tr)
        traces[(arm, mode)] = tr

    rows = [("qo", "oil rate"), ("qw", "water rate"), ("wct", "water cut"),
           ("cum_oil", "cum. oil")]
    fig, ax = plt.subplots(len(rows), len(columns), figsize=(3.0 * len(columns), 2.9 * len(rows)),
                           sharex=True, sharey="row")
    for r in range(len(rows)):
        for c in range(1, len(columns)):
            ax[r][c].tick_params(labelleft=False)
        ax[r][0].yaxis.set_major_locator(MaxNLocator(nbins=3))
        for c in range(2, len(columns), 2):
            ax[r][c].spines["left"].set_linewidth(2.4)
            ax[r][c].spines["left"].set_color("0.25")

    def series(tr, key):
        if key == "npv":
            return npv_cumulative_ensemble(tr["u"], tr["ens"], tr["t"])
        if key == "cum_oil":
            return cumulative_oil_ensemble(tr["u"], tr["ens"], tr["t"])
        if key == "wct":
            return _wct(tr["qo"], tr["qw"])
        return tr[key]

    def truth_series(tr, key):
        qo_t, qw_t = rates(tr["u"], th, tr["t"])
        if key == "npv":
            return npv_cumulative(tr["u"], th, tr["t"])
        if key == "cum_oil":
            return cumulative_oil(tr["u"], th, tr["t"])
        if key == "wct":
            return _wct(qo_t, qw_t)
        return qo_t if key == "qo" else qw_t

    show_constraint = {"wct": lambda arm: arm == "capped",
                       "cum_oil": lambda arm: arm in ("demanding_var", "demanding_cvar")}
    constraint_value = {"wct": CAP_THRESHOLD, "cum_oil": DEMAND_TARGET}

    for c, (arm, mode) in enumerate(columns):
        prior, post = traces[(arm, mode)][0], traces[(arm, mode)][-1]
        color = COLORS[mode]
        for r, (key, label) in enumerate(rows):
            a = ax[r][c]
            t_pr, t_po = prior["t"], post["t"]
            arr_pr, arr_po = series(prior, key), series(post, key)
            a.fill_between(t_pr, np.percentile(arr_pr, 10, axis=0), np.percentile(arr_pr, 90, axis=0),
                          color="0.55", alpha=.25, hatch="//", edgecolor="0.4", lw=0)
            a.fill_between(t_po, np.percentile(arr_po, 10, axis=0), np.percentile(arr_po, 90, axis=0),
                          color=color, alpha=.35, lw=0)
            a.plot(t_po, arr_po.mean(0), color=color, lw=1.8)
            a.plot(t_po, truth_series(post, key), color="k", lw=2.0, zorder=5)
            if key in show_constraint and show_constraint[key](arm):
                a.axhline(constraint_value[key], color="crimson", ls="--", lw=2.2, zorder=6)
            if r == 0:
                a.set_title(f"{SCENARIO_LABEL[arm]}\n{mode}", fontsize=18)
            if c == 0:
                a.set_ylabel(label, fontsize=21)
            if r == len(rows) - 1:
                a.set_xlabel("months", fontsize=17)
            a.tick_params(axis="both", labelsize=15)
            a.grid(alpha=.3)
    fig.tight_layout()
    p = f"{OUT}/prior_posterior_all.png"; fig.savefig(p, dpi=140); plt.close(fig)
    print(f"wrote {p}")


def npv_cdf():
    """Empirical CDF of raw NPV, one panel per scenario, one line per mode.

    Caveat, visible in the output: every mode is plotted on the shared
    across-truth NPV range (~98k-147k), so the actual mode-to-mode signal
    (a few hundred NPV) is swamped and the three curves look identical even
    in scenarios (demanding CVaR) where the modes are known to differ
    materially -- same noise-dominates-signal issue ``npv_distribution.png``
    hit first. Kept for completeness; ``npv_cdf_paired.png`` is the one that
    actually shows the effect."""
    fig, ax = plt.subplots(1, len(ARMS), figsize=(6.9 * len(ARMS), 6.9), sharey=True)
    for a, arm in enumerate(ARMS):
        for m in MODES:
            npv = np.sort([r["npv"] for r in load(m, arm)["runs"]])
            cdf = np.arange(1, len(npv) + 1) / len(npv)
            ax[a].step(npv, cdf, where="post", color=COLORS[m], label=m,
                      lw=2 if m == "closed" else 1.4, ls="--" if m == "openloop" else "-")
        ax[a].set_title(ARM_LABEL[arm], fontsize=15)
        ax[a].set_xlabel("NPV"); ax[a].grid(alpha=.3)
    ax[0].set_ylabel("cumulative probability")
    ax[0].legend(fontsize=12)
    fig.tight_layout()
    p = f"{OUT}/npv_cdf.png"; fig.savefig(p, dpi=140); plt.close(fig)
    print(f"wrote {p}")


def npv_cdf_paired():
    """Three panels, replacing an earlier per-scenario x per-effect grid
    that gave `structure` its own line in every panel -- pointless once
    §5.5 established structure is ~0 everywhere (see
    `structure_vs_assimilation.png` for the per-truth scatter proof).

    1. structure, all four scenarios overlaid on one axis -- demonstrates
       the collapse-to-zero directly, once, rather than repeating a
       degenerate line in every scenario panel.
    2. assimilation (closed - noassim), all four scenarios overlaid, all
       100 truths -- this is the comparison that actually varies by
       scenario, so it's the one worth reading scenario against scenario.
    3. the same, restricted to truths where `closed`'s final stage was
       feasible (§9) -- checks whether the effect looks different once the
       genuinely-hard-truth subpopulation (§9.2) is excluded.
    """
    SCEN_COLORS = {"unconstrained": "#888888", "capped": "#2ca02c",
                   "demanding_var": "#1f77b4", "demanding_cvar": "#d62728"}
    FS_TITLE, FS_LABEL, FS_LEGEND, FS_TICK = 21, 19.5, 17, 16.5

    fig, ax = plt.subplots(1, 3, figsize=(24.75, 7.8))

    for arm in ARMS:
        npv_open = np.array([r["npv"] for r in load("openloop", arm)["runs"]])
        npv_noas = np.array([r["npv"] for r in load("noassim", arm)["runs"]])
        d = np.sort(npv_noas - npv_open)
        cdf = np.arange(1, len(d) + 1) / len(d)
        ax[0].step(d, cdf, where="post", color=SCEN_COLORS[arm], label=ARM_LABEL[arm], lw=1.8)
    ax[0].axvline(0, color="k", lw=.8)
    ax[0].set_title("structure (noassim - openloop)", fontsize=FS_TITLE)
    ax[0].set_xlabel("NPV difference, paired per truth", fontsize=FS_LABEL)
    ax[0].set_ylabel("cumulative probability", fontsize=FS_LABEL)
    ax[0].grid(alpha=.3); ax[0].legend(fontsize=FS_LEGEND)

    for panel, feasible_only, title in (
        (1, False, "assimilation (closed - noassim): all truths"),
        (2, True, "assimilation: closed-feasible truths only"),
    ):
        for arm in ARMS:
            d_noas = load("noassim", arm)
            d_clos = load("closed", arm)
            npv_noas = np.array([r["npv"] for r in d_noas["runs"]])
            npv_clos = np.array([r["npv"] for r in d_clos["runs"]])
            mask = (np.array([r["stages"][-1]["feasible"] for r in d_clos["runs"]])
                   if feasible_only else np.ones(len(npv_clos), dtype=bool))
            if not mask.any():
                continue
            diff = np.sort(npv_clos[mask] - npv_noas[mask])
            cdf = np.arange(1, len(diff) + 1) / len(diff)
            ax[panel].step(diff, cdf, where="post", color=SCEN_COLORS[arm], label=ARM_LABEL[arm],
                          lw=2.0 if arm == "demanding_cvar" else 1.6)
        ax[panel].axvline(0, color="k", lw=.8)
        ax[panel].set_title(title, fontsize=FS_TITLE)
        ax[panel].set_xlabel("NPV difference, paired per truth", fontsize=FS_LABEL)
        ax[panel].grid(alpha=.3)
        # No legend here -- both assimilation panels share the structure
        # panel's colors/labels (ax[0]'s legend), and a legend box here
        # tends to sit right on top of the CDF curves it's meant to explain.

    for a in ax:
        a.tick_params(axis="both", labelsize=FS_TICK)
    fig.tight_layout()
    p = f"{OUT}/npv_cdf_paired.png"; fig.savefig(p, dpi=140); plt.close(fig)
    print(f"wrote {p}")



def npv_cdf_paired_column():
    """npv_cdf_paired() laid out for one journal column: the same three
    panels stacked vertically, drawn at print size (3.4 in wide) so the
    fonts come out at 7-8 pt in the paper without any scaling. The two
    assimilation panels share their x-axis; the legend sits above the
    top panel so it covers no curve."""
    SCEN_COLORS = {"unconstrained": "#888888", "capped": "#2ca02c",
                   "demanding_var": "#1f77b4", "demanding_cvar": "#d62728"}
    from petlab.paperstyle import COLUMN_WIDTH_IN, LABEL_PT, TICK_PT
    short = {"unconstrained": "unconstrained", "capped": "capped",
             "demanding_var": "demanding VaR", "demanding_cvar": "demanding CVaR"}
    rc = {"font.size": LABEL_PT, "axes.titlesize": LABEL_PT, "axes.labelsize": LABEL_PT,
          "xtick.labelsize": TICK_PT, "ytick.labelsize": TICK_PT, "legend.fontsize": LABEL_PT}
    with plt.rc_context(rc):
        fig = plt.figure(figsize=(COLUMN_WIDTH_IN, 6.2))
        gs = fig.add_gridspec(3, 1, hspace=0.55)
        ax0 = fig.add_subplot(gs[0])
        ax1 = fig.add_subplot(gs[1])
        ax2 = fig.add_subplot(gs[2], sharex=ax1)
        for arm in ARMS:
            npv_open = np.array([r["npv"] for r in load("openloop", arm)["runs"]])
            npv_noas = np.array([r["npv"] for r in load("noassim", arm)["runs"]])
            d = np.sort(npv_noas - npv_open)
            ax0.step(d, np.arange(1, len(d) + 1) / len(d), where="post",
                     color=SCEN_COLORS[arm], label=short[arm], lw=1.1)
        ax0.set_title("structure (noassim - openloop)")
        for axis, feasible_only, title in (
            (ax1, False, "assimilation (closed - noassim): all truths"),
            (ax2, True, "assimilation: closed-feasible truths only"),
        ):
            for arm in ARMS:
                d_noas = load("noassim", arm)
                d_clos = load("closed", arm)
                npv_noas = np.array([r["npv"] for r in d_noas["runs"]])
                npv_clos = np.array([r["npv"] for r in d_clos["runs"]])
                mask = (np.array([r["stages"][-1]["feasible"] for r in d_clos["runs"]])
                        if feasible_only else np.ones(len(npv_clos), dtype=bool))
                if not mask.any():
                    continue
                diff = np.sort(npv_clos[mask] - npv_noas[mask])
                axis.step(diff, np.arange(1, len(diff) + 1) / len(diff), where="post",
                          color=SCEN_COLORS[arm], lw=1.3 if arm == "demanding_cvar" else 1.0)
            axis.set_title(title)
        for axis in (ax0, ax1, ax2):
            axis.axvline(0, color="k", lw=.6)
            axis.set_ylabel("cumulative probability")
            axis.set_xlabel("NPV difference, paired per truth")
            axis.grid(alpha=.3)
            axis.xaxis.set_major_locator(plt.MaxNLocator(5))  # labels apart at column width
        handles, labels = ax0.get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False,
                   bbox_to_anchor=(0.5, 1.0), handlelength=1.5, columnspacing=1.0)
        fig.subplots_adjust(left=0.17, right=0.97, top=0.895, bottom=0.07)
        p = f"{OUT}/npv_cdf_paired_column.png"; fig.savefig(p, dpi=600); plt.close(fig)
    print(f"wrote {p}")

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    # npv_cdf() is deliberately not called here -- its own docstring notes
    # the effect it's after is swamped by across-truth noise on that plot's
    # shared axis; npv_cdf_paired() is the version that actually shows it.
    npv_distribution()
    npv_cdf_paired()
    npv_cdf_paired_column()
    constraint_satisfaction()
    npv_by_feasibility()
    feasibility_transitions()
    structure_vs_assimilation()
    structure_vs_shut_timing()
    controls()
    controls_fan()
    # capped is excluded from the single-truth deep dives below (though not
    # from the four-arm aggregate plots above): with T_shut wired correctly
    # (both min_shut and max_shut fixes), it is trivially feasible for every
    # mode -- 0% breach across openloop/noassim/closed -- so there is no
    # per-truth story left to inspect there, only the resolved aggregate one.
    for arm in ("unconstrained", "demanding_var", "demanding_cvar"):
        npv_vs_time(arm)
        production(arm)
        ensemble_fan(arm, mode="closed")
        npv_vs_time_fan(arm)
        prior_posterior_fan(arm)
    prior_posterior_fan_all()
    # Traced once, shared by both -- each is a real multi-stage optimisation
    # (n_truths x 2 modes x 4 scenarios), not a read of the archived study.
    _hm_data = _trace_history_match()
    history_match_rmse(_hm_data)
    history_match_rmse_boxplot(_hm_data)
