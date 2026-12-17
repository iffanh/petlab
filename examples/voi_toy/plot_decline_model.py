#!/usr/bin/env python3
"""How the decline-curve model works: one truth, its prior, one control.

Top row  -- the model under a single fixed control, showing where the
            parameter uncertainty enters: the prior ensemble is a fan, the
            truth is one draw from inside it.
Bottom row -- the same truth under three constant controls, showing the
            trade-off the optimiser is actually resolving: a higher control
            lifts and flattens the oil curve, but pulls water breakthrough
            forward and raises the water plateau.

Truth and prior are drawn exactly as the study draws them (`sample_prior`,
truth index 0, the ensemble seed `run_clrm_study.py` uses for truth 0), so
this figure describes the model the study actually ran.

    python3 examples/voi_toy/plot_decline_model.py
"""
from __future__ import annotations

import os
import sys
import zlib

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from toy_model import (  # noqa: E402
    C1, C2, C3, C4, C5, N_CONTROL_STEPS, PARAM_ORDER, T_END, U_MAX, U_MIN,
    npv, npv_cumulative, npv_cumulative_ensemble, rates, rates_ensemble,
    sample_prior,
)

OUT = os.path.join(HERE, "results")
NE = 100
U_SHOW = 30.0                      # the "one control" of the top row
U_SWEEP = [U_MIN, 30.0, U_MAX]     # the control sweep of the bottom row
RAMP = ["#9ecae1", "#3182bd", "#08306b"]   # sequential: u is a magnitude
ENS_C = "#7fa9c9"
TRUTH_C = "0.12"

FS_TITLE, FS_LAB, FS_TICK, FS_NOTE = 20, 18, 15, 16


def const_u(u):
    return np.full(N_CONTROL_STEPS, float(u))


def setup():
    truth = sample_prior(100, np.random.default_rng(0), width=1.0)[0]
    seed = 10_000 + 137 * 0 + (zlib.crc32(b"unconstrained") % 97)
    ens = sample_prior(NE, np.random.default_rng(seed), width=1.0)
    return truth, ens


def fan(ax, t, arr, color, label=None):
    ax.fill_between(t, np.percentile(arr, 10, axis=0), np.percentile(arr, 90, axis=0),
                    color=color, alpha=.30, lw=0, zorder=1,
                    label="prior P10-P90" if label else None)
    for row in arr[::4]:
        ax.plot(t, row, color=color, lw=.7, alpha=.45, zorder=2)


def three_controls(truth):
    """1x3: the model's response to three constant controls. No equations --
    the curves carry it."""
    t = np.linspace(0, T_END, 481)
    tbt = truth[3]
    fig, ax = plt.subplots(1, 3, figsize=(18.5, 5.9))

    for u_val, col in zip(U_SWEEP, RAMP):
        uv = const_u(u_val)
        qo_u, qw_u = rates(uv, truth, t)
        ax[0].plot(t, qo_u, color=col, lw=3.2, label=f"$u={u_val:g}$")
        ax[1].plot(t, qw_u, color=col, lw=3.2)
        ax[1].axvline(tbt * (1.0 - u_val / C3), color=col, ls=":", lw=2.0)
        ax[2].plot(t, npv_cumulative(uv, truth, t), color=col, lw=3.2)

    ax[0].set_title("higher $u$: more oil, slower decline", fontsize=FS_TITLE, pad=10)
    ax[1].set_title("higher $u$: earlier breakthrough, more water",
                    fontsize=FS_TITLE, pad=10)
    ax[2].set_title("cumulative discounted NPV", fontsize=FS_TITLE, pad=10)
    ax[0].set_ylabel("oil rate", fontsize=FS_LAB)
    ax[1].set_ylabel("water rate", fontsize=FS_LAB)
    ax[2].set_ylabel("NPV", fontsize=FS_LAB)
    ax[0].legend(fontsize=FS_NOTE, loc="upper right")
    for a_ in ax:
        a_.grid(alpha=.30)
        a_.set_xlim(0, T_END)
        a_.set_xlabel("time", fontsize=FS_LAB)
        a_.tick_params(labelsize=FS_TICK)

    fig.suptitle("The model at three constant controls", fontsize=FS_TITLE + 4, y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    p2 = os.path.join(OUT, "decline_model_controls.png")
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    print(f"wrote {p2}")


def main():
    os.makedirs(OUT, exist_ok=True)
    truth, ens = setup()
    qo_ini, a, qw_inf, tbt = truth
    t = np.linspace(0, T_END, 481)

    fig, ax = plt.subplots(2, 3, figsize=(19.5, 11.4))

    # ---------- row 1: one control, prior vs truth ----------------------
    u = const_u(U_SHOW)
    qo_e, qw_e = rates_ensemble(u, ens, t)
    qo_t, qw_t = rates(u, truth, t)
    npv_e = npv_cumulative_ensemble(u, ens, t)
    npv_t = npv_cumulative(u, truth, t)

    for a_, arr_e, arr_t, lab in (
        (ax[0, 0], qo_e, qo_t, "oil rate  $q_o$"),
        (ax[0, 1], qw_e, qw_t, "water rate  $q_w$"),
        (ax[0, 2], npv_e, npv_t, "cumulative discounted NPV"),
    ):
        fan(a_, t, arr_e, ENS_C, label=True)
        a_.plot(t, arr_t, color=TRUTH_C, lw=3.0, zorder=4, label="truth")
        a_.set_title(lab, fontsize=FS_TITLE, pad=10)

    # where the parameters enter
    ax[0, 0].annotate(r"$q_o=(q_{o,ini}+c_1u)\,e^{-t/(a+u/c_2)}$",
                      xy=(0.97, 0.93), xycoords="axes fraction", ha="right",
                      va="top", fontsize=FS_NOTE)
    tbt_eff = tbt * (1.0 - U_SHOW / C3)
    ax[0, 1].set_ylim(0, 205)
    ax[0, 1].axvline(tbt_eff, color=TRUTH_C, ls=":", lw=2.0, zorder=3)
    ax[0, 1].annotate(r"$T_{bt}=t_{bt}(1-u/c_3)$", xy=(tbt_eff - 2.0, 10),
                      fontsize=FS_NOTE, color=TRUTH_C, va="bottom", ha="right")
    ax[0, 1].axhline(qw_inf + U_SHOW, color=TRUTH_C, ls="--", lw=1.6, alpha=.7)
    ax[0, 1].annotate(r"$q_{w,\infty}+u$", xy=(1.5, qw_inf + U_SHOW - 5),
                      fontsize=FS_NOTE, color=TRUTH_C, va="top")
    ax[0, 1].annotate(r"$q_w=H(t-T_{bt})(q_{w,\infty}+u)(1-e^{-(t-T_{bt})/\tau_w})$",
                      xy=(0.5, 0.985), xycoords="axes fraction", ha="center",
                      va="top", fontsize=FS_NOTE - 2)
    ax[0, 2].annotate(r"$\int (q_oR_o-q_wR_w-uR_{inj})\,e^{-bt}\,dt$",
                      xy=(0.05, 0.93), xycoords="axes fraction", ha="left",
                      va="top", fontsize=FS_NOTE)
    ax[0, 0].legend(fontsize=FS_NOTE, loc="upper right", framealpha=.92,
                    bbox_to_anchor=(1.0, 0.80))

    # ---------- row 2: the same truth, three controls --------------------
    for j, (a_, kind) in enumerate(((ax[1, 0], "qo"), (ax[1, 1], "qw"))):
        for u_val, col in zip(U_SWEEP, RAMP):
            uv = const_u(u_val)
            qo_u, qw_u = rates(uv, truth, t)
            series = {"qo": qo_u, "qw": qw_u}[kind]
            a_.plot(t, series, color=col, lw=3.0,
                    label=f"$u={u_val:g}$" if j == 0 else None)
            if kind == "qw":
                a_.axvline(tbt * (1.0 - u_val / C3), color=col, ls=":", lw=2.0)

    u_grid = np.linspace(U_MIN, U_MAX, 81)
    npv_u = np.array([npv(const_u(uu), truth) for uu in u_grid])
    ax[1, 2].plot(u_grid, npv_u, color="0.30", lw=3.0, zorder=2)
    i_best = int(np.argmax(npv_u))
    ax[1, 2].plot([u_grid[i_best]], [npv_u[i_best]], "o", ms=13,
                  mfc="#d62728", mec="white", mew=2.0, zorder=4)
    ax[1, 2].annotate(f"best constant $u={u_grid[i_best]:.0f}$",
                      xy=(u_grid[i_best], npv_u[i_best]),
                      xytext=(0.5, 0.28), textcoords="axes fraction",
                      ha="center", fontsize=FS_NOTE, color="#d62728",
                      arrowprops=dict(arrowstyle="->", lw=2.0, color="#d62728",
                                      connectionstyle="arc3,rad=0.2"))
    for u_val, col in zip(U_SWEEP, RAMP):
        ax[1, 2].plot([u_val], [npv(const_u(u_val), truth)], "o", ms=11,
                      mfc=col, mec="white", mew=1.6, zorder=3)
    ax[1, 0].set_title("higher $u$: more oil, slower decline", fontsize=FS_TITLE, pad=10)
    ax[1, 1].set_title("higher $u$: earlier breakthrough, more water",
                       fontsize=FS_TITLE, pad=10)
    ax[1, 2].set_title("the trade-off, priced", fontsize=FS_TITLE, pad=10)
    ax[1, 2].set_xlabel("constant control $u$", fontsize=FS_LAB)
    ax[1, 2].set_xlim(U_MIN - 1.5, U_MAX + 1.5)
    ax[1, 2].margins(y=0.10)
    ax[1, 0].legend(fontsize=FS_NOTE, loc="upper right")

    for row in ax:
        for a_ in row:
            a_.grid(alpha=.30)
            a_.tick_params(labelsize=FS_TICK)
            if a_ is not ax[1, 2]:
                a_.set_xlim(0, T_END)
                a_.set_xlabel("time", fontsize=FS_LAB)
    for a_ in (ax[0, 0], ax[1, 0]):
        a_.set_ylabel("oil rate", fontsize=FS_LAB)
    for a_ in (ax[0, 1], ax[1, 1]):
        a_.set_ylabel("water rate", fontsize=FS_LAB)
    ax[0, 2].set_ylabel("NPV", fontsize=FS_LAB)
    ax[1, 2].set_ylabel("NPV at $T$", fontsize=FS_LAB)

    fig.text(0.5, 0.975, f"one truth and its {NE}-member prior, at constant $u={U_SHOW:g}$",
             ha="center", va="top", fontsize=FS_TITLE + 1)
    fig.text(0.5, 0.488, "the same truth, at three constant controls",
             ha="center", va="top", fontsize=FS_TITLE + 1)
    fig.tight_layout(rect=[0, 0, 1, 0.955], h_pad=5.0)

    p = os.path.join(OUT, "decline_model_illustration.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    print(f"wrote {p}")
    print(f"truth: " + ", ".join(f"{k}={v:.2f}" for k, v in zip(PARAM_ORDER, truth)))
    print(f"  T_bt at u={U_SHOW:g}: {tbt_eff:.1f}   "
          f"tau_w: {C4*a - U_SHOW/C5:.1f}   plateau: {qw_inf + U_SHOW:.1f}")

    three_controls(truth)


if __name__ == "__main__":
    main()
