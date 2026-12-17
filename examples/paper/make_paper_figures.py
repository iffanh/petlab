#!/usr/bin/env python3
"""Build the paper's figures at print size, with one set of text sizes.

Runs the study's own plotting functions unchanged and restyles their
output with petlab.paperstyle: each figure is drawn at the width it has in
the paper (Springer two-column template: text 160 mm, column 76 mm), so
LaTeX includes it at scale 1 and all figures share 7 pt tick labels and
8 pt labels, titles and legends.

    python3 examples/paper/make_paper_figures.py            # everything this machine has data for
    python3 examples/paper/make_paper_figures.py --skip-trace

The toy history-matching figure (fig05) re-runs the traced toy study
(40 truths x 2 modes x 4 scenarios); --skip-trace leaves it out.
The SPE10 figures that read ensemble output (fig06-fig08, fig11-fig14)
need the simulation distillate (ARCHIVE.md sec. 4) under
simulations/clrm/study/; without it they are skipped.

Output: docs/paper_figures/<paper file name>, ready to copy into the
paper repository.
"""
from __future__ import annotations

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "examples"))
sys.path.insert(0, os.path.join(ROOT, "examples", "voi_toy"))
sys.path.insert(0, os.path.join(ROOT, "examples", "optimization", "spe10"))

from petlab.paperstyle import COLUMN_WIDTH_IN as COL, LABEL_PT, TEXT_WIDTH_IN as TEXT, paper_figures  # noqa: E402

OUT = os.path.join(ROOT, "docs", "paper_figures")
DISTILLATE = os.path.join(ROOT, "simulations", "clrm", "study")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-trace", action="store_true", help="leave out fig05 (re-runs the toy study)")
    ap.add_argument("--only", nargs="*", help="paper file names to build (default: all)")
    args = ap.parse_args()
    os.chdir(ROOT)

    def want(name):
        return not args.only or name in args.only

    # Figure 2 of the paper: the three SMPC modes. Hand-placed layout.
    import plot_mpc_illustration as mpc
    def mpc_layout(fig):
        # The key is the last axes added; at print size the "time" labels
        # grow relative to the figure, so the key moves down to clear them.
        fig.axes[-1].set_position([0.100, 0.0, 0.885, 0.10])

    if want("mpc_illustration.png"):
        with paper_figures({"mpc_illustration.png": ("mpc_illustration.png", TEXT, {"relayout": mpc_layout})}, OUT):
            mpc.main()

    # Toy example.
    import plot_clrm_study as toy
    def toy_profiles_layout(fig):
        # Eight columns titled "<scenario>\n<mode>" do not fit side by side
        # at print size: keep the mode above each column and put the
        # scenario once above each pair.
        top = [ax for ax in fig.axes if ax.get_title()]
        pairs = {}
        for ax in top:
            scen, mode = ax.get_title().split("\n")
            ax.set_title(mode, fontsize=LABEL_PT, pad=3)
            pairs.setdefault(scen, []).append(ax)
        fig.tight_layout(pad=0.3, h_pad=0.5, rect=(0, 0, 1, 0.955))
        for scen, axs in pairs.items():
            x0 = min(a.get_position().x0 for a in axs)
            x1 = max(a.get_position().x1 for a in axs)
            fig.text((x0 + x1) / 2, 0.995, scen, ha="center", va="top", fontsize=LABEL_PT)

    # (source file, paper file, width, function, relayout). The two
    # *_column functions are already drawn at print size with their own
    # layout, so they keep it.
    toy_figs = [
        ("npv_by_feasibility_column.png", "fig01_npv_by_feasibility.png", COL, toy.npv_by_feasibility_column, False),
        ("npv_cdf_paired_column.png", "fig02_npv_difference_cdf.png", COL, toy.npv_cdf_paired_column, False),
        ("controls_fan.png", "fig03_toy_controls.png", 0.8 * TEXT, toy.controls_fan, True),
        ("prior_posterior_all.png", "fig04_toy_profiles.png", TEXT, toy.prior_posterior_fan_all, toy_profiles_layout),
    ]
    heights = {"fig04_toy_profiles.png": 3.6}
    for src, name, width, fn, relayout in toy_figs:
        if want(name):
            with paper_figures({src: (name, width, {"relayout": relayout, "height_in": heights.get(name)})}, OUT):
                fn()
    if want("fig05_toy_param_rmse.png") and not args.skip_trace:
        with paper_figures({"history_match_rmse_boxplot.png": ("fig05_toy_param_rmse.png", 0.62 * TEXT)}, OUT):
            toy.history_match_rmse_boxplot(toy._trace_history_match())

    # Modified SPE10. Figures 9 and 10 of the paper's SPE10 section read
    # only archive/results/, so they always build.
    import plot_paper_figures as spe

    def legend_on_top(fig, ncol=5, top=0.94):
        # A legend inside one small panel is larger than the panel at print
        # size: move it to one row above all panels.
        for ax in fig.axes:
            leg = ax.get_legend()
            if leg is not None:
                handles, labels = ax.get_legend_handles_labels()
                leg.remove()
                fig.legend(handles, labels, loc="upper center", ncol=ncol, frameon=False,
                           bbox_to_anchor=(0.5, 1.0), fontsize=LABEL_PT, handlelength=2.0,
                           columnspacing=1.2)
        fig.tight_layout(pad=0.3, h_pad=0.4, w_pad=0.4, rect=(0, 0, 1, top))

    for src, name, width, opts, fn in [
        ("paper_structure_vs_assimilation_column.png", "fig09_paper_structure_vs_assimilation.png", COL,
         {"relayout": False}, spe.fig_structure_assim_column),
        ("paper_controls.png", "fig10_paper_controls.png", TEXT,
         {"relayout": legend_on_top, "height_in": 5.0}, spe.fig_controls),
    ]:
        if want(name):
            with paper_figures({src: (name, width, opts)}, OUT):
                fn()

    if not os.path.isdir(DISTILLATE):
        print("simulation distillate not found: skipping fig06-fig08 and fig11-fig14 (see ARCHIVE.md sec. 4)")
        return
    for src, name, width, fn in [
        ("paper_npv.png", "fig07_paper_npv.png", TEXT, spe.fig_npv),
        ("paper_infeasibility_mechanism.png", "fig08_paper_infeasibility_mechanism.png", 0.85 * TEXT,
         spe.fig_infeasibility_mechanism),
        ("paper_hm_rmse.png", "fig13_paper_hm_rmse.png", COL, spe.fig_hm_rmse),
    ]:
        if want(name):
            with paper_figures({src: (name, width)}, OUT):
                fn()
    validity = {"": ("fig11_paper_hm_validity_unconstrained.png", "unconstrained"),
                "f": ("fig12_paper_hm_validity_cvar.png", "demanding (CVaR)")}
    for arm, (name, label) in validity.items():
        if want(name):
            src = f"paper_hm_validity_{label.replace(' ', '_').replace('(', '').replace(')', '')}.png"
            with paper_figures({src: (name, TEXT)}, OUT):
                spe.fig_prior_posterior_validity(arm, label)
    print("fig06 and fig14 (permeability maps) come from plot_perm_maps.py; not yet wired in")


if __name__ == "__main__":
    main()
