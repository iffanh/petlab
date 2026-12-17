#!/usr/bin/env python3
"""Conceptual MPC illustration: open-loop vs no-assimilation vs closed-loop.

Deliberately generic -- no SPE10, no toy-model numbers. A schematic of what
the three modes actually do differently inside the receding-horizon frame:

  open-loop : optimise once over the whole horizon, commit all of it, never
              revisit. One decision, no feedback of any kind.
  noassim   : re-optimise the still-free controls at every stage, warm from
              the current best plan, but always against the *same*
              unconditioned prior. The ensemble is never told what actually
              happened, so its spread is identical at every stage -- it does
              not tighten and it does not pin itself to the realised state.
              Only the plan changes.
  closed    : re-optimise at every stage *and* assimilate the measurements
              collected since the last one first, so the ensemble tightens
              around what was actually observed and the forecast beyond
              "now" opens from a much narrower base.

openloop and noassim therefore share the same *spread* at every stage -- no
information ever reaches either of them. Their bands still differ, because
the same prior re-simulated under a different control plan predicts a
different trajectory: the band's centre is tied to the plan here (`_tilt`),
so what moves it is the decision, never the data. That distinction is the
whole point of the pair.

Which makes the standard decomposition readable straight off the figure:

    noassim - openloop  =  value of the re-planning structure alone
    closed  - noassim   =  value of the information

    python3 examples/plot_mpc_illustration.py
"""
from __future__ import annotations

import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "docs/figures"

# House palette, matching examples/voi_toy/plot_clrm_study.py
COLORS = {"openloop": "#ff7f0e", "noassim": "#1f77b4", "closed": "#d62728"}
MODES = ["openloop", "noassim", "closed"]
TITLE = {
    "openloop": "openloop",
    "noassim": "noassim",
    "closed": "closedloop",
}
SUBTITLE = {
    "openloop": "plan once",
    "noassim": "re-optimize each stage",
    "closed": "re-optimize and assimilate each stage",
}

T_END = 8.0
N_STAGES = 4
STAGE = T_END / N_STAGES
GREY = "0.45"
PAST_FILL = "0.93"

# Forecast cone. `SIGMA` is the half-width at the horizon end, `BIAS` the
# drift of the cone centre off the truth. openloop and noassim never
# condition on anything, so both are the prior, constant at every stage --
# identical panels, by construction. Only closed tightens.
SIG_PRIOR, BIAS_PRIOR = 0.26, 0.10
# closed still has a real band at every stage -- assimilation narrows the
# ensemble and re-centres it, it never collapses it onto the truth. At the
# last stage it is still ~45% of the prior's width, not a line.
SIGMA = {
    "openloop": [SIG_PRIOR] * 4,
    "noassim": [SIG_PRIOR] * 4,
    "closed": [0.26, 0.195, 0.150, 0.118],
}
BIAS = {
    "openloop": [BIAS_PRIOR] * 4,
    "noassim": [BIAS_PRIOR] * 4,
    "closed": [0.10, 0.068, 0.048, 0.034],   # shrinks, never reaches zero
}
# closed only: half-width coefficient over the window the data already
# constrains -- narrower than the prior there, but still a band.
TIGHT = 0.115

# Control plan decided at each stage, for stages p..3 (None = already past).
# Stage 0 is deliberately identical for all three: nobody has data yet and
# they share one prior, so they must agree there. Everything downstream is
# where they come apart.
PLANS = {
    "openloop": [[0.80, 0.60, 0.45, 0.35]] * 4,          # frozen at stage 0
    "noassim": [[0.80, 0.60, 0.45, 0.35],                # re-solved, no data
                [None, 0.72, 0.55, 0.42],
                [None, None, 0.66, 0.50],
                [None, None, None, 0.58]],
    "closed": [[0.80, 0.60, 0.45, 0.35],                 # re-solved on data
               [None, 0.48, 0.40, 0.34],
               [None, None, 0.60, 0.50],
               [None, None, None, 0.74]],
}
# how strongly a deviation from openloop's plan moves the predicted band
TILT_GAIN = 0.14


def truth(t):
    return 0.92 * np.exp(-0.20 * t) + 0.06


def applied_control(mode, p):
    """Control actually applied during stage q, for q <= p (decided at q)."""
    return [PLANS[mode][q][q] for q in range(p + 1)]


def current_plan(mode, p):
    """The full control vector in force at stage p: the steps already
    committed at earlier stages, then the plan just decided for the rest."""
    return [PLANS[mode][q][q] if q < p else PLANS[mode][p][q]
            for q in range(N_STAGES)]


def _tilt(mode, p, tt):
    """How far the predicted trajectory is displaced by this mode's plan
    differing from openloop's, as the running integral of the control
    deviation. This is the only thing that moves openloop's and noassim's
    bands apart -- neither of them ever conditions on data."""
    u_cur, u_ref = current_plan(mode, p), PLANS["openloop"][0]
    out = np.zeros_like(tt)
    for q in range(N_STAGES):
        t0, t1 = q * STAGE, (q + 1) * STAGE
        out += (u_cur[q] - u_ref[q]) * (np.clip(tt, t0, t1) - t0)
    return TILT_GAIN * out


def draw_cell(ax_y, ax_u, mode, p):
    c = COLORS[mode]
    t_now = p * STAGE
    tt = np.linspace(0, T_END, 400)
    y_true = truth(tt)

    # --- past ---------------------------------------------------------
    for a in (ax_y, ax_u):
        a.axvspan(0, t_now, color=PAST_FILL, zorder=0)
        a.axvline(t_now, color="0.25", lw=1.6, ls=(0, (4, 2)), zorder=5)

    past = tt <= t_now
    ax_y.plot(tt[past], y_true[past], color="0.15", lw=2.4, zorder=4,
              solid_capstyle="round")

    # --- the ensemble the optimiser is planning against -----------------
    # openloop/noassim: the prior, spanning the whole horizon from t=0 and
    # never conditioned on anything, so it is the *same* band at every stage
    # -- it neither narrows nor re-anchors on the realised state. closed:
    # tight behind "now" where the data constrains it, opening ahead of it.
    sig, bias = SIGMA[mode][p], BIAS[mode][p]
    tilt = _tilt(mode, p, tt)
    if mode == "closed":
        half = TIGHT * (tt / T_END)
        h_now = TIGHT * (t_now / T_END)
        fwd = tt > t_now
        if T_END > t_now:
            half[fwd] = h_now + (sig - h_now) * (tt[fwd] - t_now) / (T_END - t_now)
        # behind "now" the data pulls it toward what actually happened --
        # closer, not onto it
        w = np.where(tt <= t_now, 0.4, 1.0)
        centre = truth(tt) + (bias * (tt / T_END) + tilt) * w
    else:
        half = sig * (tt / T_END)
        centre = truth(tt) + bias * (tt / T_END) + tilt

    ax_y.fill_between(tt, centre - half, centre + half, color=c, alpha=.28,
                      lw=0, zorder=2)
    ax_y.plot(tt, centre, color=c, lw=2.0, zorder=3)

    # --- measurements --------------------------------------------------
    m_t = np.arange(0.5, t_now + 1e-9, 0.5)
    if len(m_t):
        m_y = truth(m_t)
        if mode == "closed":
            ax_y.plot(m_t, m_y, "o", ms=7, mfc=c, mec="white", mew=1.2, zorder=6)
        else:
            ax_y.plot(m_t, m_y, "o", ms=7, mfc="none", mec=GREY, mew=1.6, zorder=6)

    # --- control plan ---------------------------------------------------
    plan = PLANS[mode][p]
    for q in range(N_STAGES):
        u = plan[q]
        if u is None:                      # already applied, decided earlier
            u = PLANS[mode][q][q]
            style = dict(color="0.35", lw=3.0, ls="-", alpha=.9)
        elif q == p:                       # the move committed right now
            style = dict(color=c, lw=4.2, ls="-")
        elif mode == "openloop":           # committed at stage 0 too
            style = dict(color=c, lw=4.2, ls="-", alpha=.55 if p > 0 else 1.0)
        else:                              # tentative, will be revised
            style = dict(color=c, lw=2.2, ls=(0, (3, 2)), alpha=.6)
        ax_u.plot([q * STAGE, (q + 1) * STAGE], [u, u], zorder=4, **style)

    ax_y.set_ylim(-0.02, 1.30)
    ax_u.set_ylim(0.16, 1.06)
    for a in (ax_y, ax_u):
        a.set_xlim(0, T_END)
        a.grid(alpha=.25, zorder=0)
        a.tick_params(labelbottom=False, labelleft=False, length=0)
        for side in ("top", "right"):
            a.spines[side].set_visible(False)


def main():
    os.makedirs(OUT, exist_ok=True)
    fig = plt.figure(figsize=(18.5, 14.8))
    outer = fig.add_gridspec(N_STAGES, 3, hspace=0.30, wspace=0.12,
                             left=0.100, right=0.985, top=0.888, bottom=0.175)

    for col, mode in enumerate(MODES):
        for p in range(N_STAGES):
            sub = outer[p, col].subgridspec(2, 1, height_ratios=[3, 1.15],
                                            hspace=0.08)
            ax_y = fig.add_subplot(sub[0])
            ax_u = fig.add_subplot(sub[1])
            draw_cell(ax_y, ax_u, mode, p)

            if p == 0:
                xc = ax_y.get_position().x0 + ax_y.get_position().width / 2
                fig.text(xc, 0.955, TITLE[mode], fontsize=26, ha="center",
                         va="bottom")
                fig.text(xc, 0.906, SUBTITLE[mode], fontsize=20, ha="center",
                         va="bottom")
            if col == 0:
                ax_y.text(-0.13, 0.5, f"stage {p}", transform=ax_y.transAxes,
                          fontsize=23, rotation=90, va="center", ha="center")
                ax_y.text(-0.055, 0.5, "output", transform=ax_y.transAxes,
                          fontsize=17, color=GREY, rotation=90,
                          va="center", ha="center")
                ax_u.text(-0.055, 0.5, "control", transform=ax_u.transAxes,
                          fontsize=17, color=GREY, rotation=90,
                          va="center", ha="center")
            if p == N_STAGES - 1:
                ax_u.tick_params(labelbottom=True, length=4, labelsize=18)
                ax_u.set_xticks([q * STAGE for q in range(N_STAGES + 1)])
                ax_u.set_xticklabels([f"$T_{q}$" for q in range(N_STAGES + 1)])
                ax_u.set_xlabel("time", fontsize=19, labelpad=5)

            # the annotations that carry the mechanism, placed once each
            if mode == "openloop" and p == 1:
                ax_y.annotate("same prior,\nplan never revised",
                              xy=(5.1, 1.05), fontsize=17, color=GREY,
                              ha="center", va="center", linespacing=1.4)
                ax_u.annotate("all committed at $T_0$", xy=(4.5, 0.95),
                              fontsize=17, color=GREY, ha="center", va="center")
            if mode == "noassim" and p == 1:
                ax_y.annotate("same prior,\nplan re-solved each stage",
                              xy=(5.1, 1.05), fontsize=17, color=GREY,
                              ha="center", va="center", linespacing=1.4)

    # ---- key ------------------------------------------------------------
    key = fig.add_axes([0.100, 0.020, 0.885, 0.125]); key.axis("off")
    items = [
        ("line", "0.15", "-", 2.4, "realised output"),
        ("band", "0.45", None, None, "forecast spread"),
        ("past", PAST_FILL, None, None, "elapsed / committed"),
        ("committed", None, None, None, "committed now"),
        ("open", GREY, None, None, "measurement, ignored"),
        ("fill", "0.45", None, None, "measurement, used"),
        ("line", "0.35", "-", 3.0, "applied earlier"),
        ("line", "0.45", (0, (3, 2)), 2.2, "tentative plan"),
    ]
    xs = [0.00, 0.26, 0.52, 0.76]
    for i, (kind, col, ls, lw, label) in enumerate(items):
        x = xs[i % 4]
        y = 0.72 if i < 4 else 0.24
        if kind == "line":
            key.plot([x, x + 0.032], [y, y], color=col, ls=ls, lw=lw,
                     solid_capstyle="round")
        elif kind == "committed":
            # coloured in the plot, whichever mode -- show all three
            for j, m in enumerate(MODES):
                x0 = x + j * 0.0107
                key.plot([x0, x0 + 0.0107], [y, y], color=COLORS[m], lw=4.2,
                         solid_capstyle="butt")
        elif kind == "band":
            # a wedge, so it reads as a forecast cone and not as a flat span
            key.fill_between([x, x + 0.032], [y - 0.02, y - 0.15],
                             [y + 0.02, y + 0.15], color=col, alpha=.32, lw=0)
        elif kind == "past":
            key.fill_between([x, x + 0.032], y - 0.14, y + 0.14, color=col, lw=0)
        elif kind == "open":
            key.plot([x + 0.016], [y], "o", ms=11, mfc="none", mec=col, mew=2.0)
        else:
            key.plot([x + 0.016], [y], "o", ms=11, mfc=col, mec="white", mew=1.4)
        key.text(x + 0.050, y, label, fontsize=18, va="center")
    key.set_xlim(0, 1); key.set_ylim(0, 1)

    p = f"{OUT}/mpc_illustration.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    print(f"wrote {p}")


if __name__ == "__main__":
    main()
