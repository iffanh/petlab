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

from petlab.paperstyle import COLUMN_WIDTH_IN as COL, LABEL_PT, TICK_PT, TEXT_WIDTH_IN as TEXT, paper_figures  # noqa: E402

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
        # At print size the text grows relative to the figure:
        # - columns pulled in from the right and apart, so the widest
        #   subtitle stays inside the figure and T4 clears the next T0;
        # - column titles re-centred on the moved columns;
        # - in-panel notes at tick size, flush right and clear of the T1
        #   line; "all committed at T0" goes in the gap below its control
        #   panel, which is too short to hold text;
        # - the key spans the full width (more room per entry) and moves
        #   down to clear the "time" labels.
        import matplotlib.patheffects as pe
        key = fig.axes[-1]
        panels = fig.axes[:-1]
        outer = panels[0].get_subplotspec().get_topmost_subplotspec().get_gridspec()
        outer.update(left=0.085, right=0.955, wspace=0.17)
        for a in panels:
            a.set_position(a.get_subplotspec().get_position(fig))
        cols = sorted({round(a.get_position().x0, 4) for a in panels})
        width = panels[0].get_position().width
        heads = sorted((t for t in fig.texts if t.get_position()[1] > 0.85), key=lambda t: t.get_position()[0])
        by_y = {}
        for t in heads:
            by_y.setdefault(round(t.get_position()[1], 3), []).append(t)
        for row in by_y.values():
            for t, x0 in zip(sorted(row, key=lambda t: t.get_position()[0]), cols):
                t.set_x(x0 + width / 2)
        for a in panels:
            for t in a.texts:
                if t.get_rotation() == 0:  # notes, not the rotated row labels
                    t.set_fontsize(TICK_PT)
                if "committed at" in t.get_text():  # in the gap below its panel
                    t.xyann = (1.0, -0.06)
                    t.anncoords = "axes fraction"
                    t.set_ha("right"); t.set_va("top")
                if t.get_text().startswith("same prior"):  # clear of the T1 line
                    t.xyann = (0.995, 1.0)
                    t.anncoords = "axes fraction"
                    t.set_ha("right"); t.set_va("top")
                    t.set_multialignment("right"); t.set_linespacing(1.1)
                    t.set_path_effects([pe.withStroke(linewidth=2, foreground="white")])
        key.set_position([0.02, 0.0, 0.96, 0.10])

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
    def param_rmse_layout(fig):
        # 4x4 small multiples: colour (legend on top) says prior/posterior,
        # so the x tick labels go; scenario names wrap onto two lines.
        from matplotlib.patches import Patch
        from matplotlib.ticker import MaxNLocator
        axes = fig.axes
        colors = [p.get_facecolor() for p in axes[0].patches[:2]]
        for a in axes:
            a.set_xticks([])
            a.yaxis.set_major_locator(MaxNLocator(3))
            a.set_ylabel(a.get_ylabel().replace(" ", "\n"), fontsize=LABEL_PT)
        fig.legend([Patch(facecolor=c, edgecolor="0.3", linewidth=0.5) for c in colors],
                   ["prior (stage 0)", "posterior (final stage)"], loc="upper center", ncol=2,
                   frameon=False, fontsize=LABEL_PT, bbox_to_anchor=(0.5, 1.0), handlelength=1.4,
                   handletextpad=0.5, columnspacing=1.5)
        fig.tight_layout(pad=0.3, h_pad=0.5, w_pad=0.5, rect=(0, 0, 1, 0.93))

    if want("fig05_toy_param_rmse.png") and not args.skip_trace:
        # The trace re-runs the toy study (~30 min); keep it for re-plotting.
        import pickle
        cache = os.path.join(ROOT, "examples", "voi_toy", "results", "history_match_trace.pkl")
        if os.path.exists(cache):
            with open(cache, "rb") as fh:
                trace = pickle.load(fh)
        else:
            trace = toy._trace_history_match()
            with open(cache, "wb") as fh:
                pickle.dump(trace, fh)
        with paper_figures({"history_match_rmse_boxplot.png":
                            ("fig05_toy_param_rmse.png", 0.8 * TEXT,
                             {"relayout": param_rmse_layout, "height_in": 4.0})}, OUT):
            toy.history_match_rmse_boxplot(trace)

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
    def top_legend_layout(fig, ncol, top, shared_ylabel=None, legend_y=1.0, join_titles=True):
        # Panel legend -> one row above the panels; one-line titles; for
        # small multiples with a common quantity, a single y label.
        for ax in fig.axes:
            title = ax.get_title()
            ax.set_title(title.replace("\n", " ") if join_titles else title, fontsize=LABEL_PT, pad=3)
            if " [" in ax.get_ylabel():  # quantity over unit
                ax.set_ylabel(ax.get_ylabel().replace(" [", "\n["), fontsize=LABEL_PT)
            leg = ax.get_legend()
            if leg is not None:
                handles = list(leg.legend_handles)
                labels = [t.get_text() for t in leg.get_texts()]
                leg.remove()
                fig.legend(handles, labels, loc="upper center", ncol=ncol, frameon=False,
                           fontsize=LABEL_PT, bbox_to_anchor=(0.5, legend_y), handlelength=1.6,
                           handletextpad=0.5, columnspacing=1.2)
            if shared_ylabel:
                ax.set_ylabel("")
            ss = ax.get_subplotspec()
            if ss is not None and not ss.is_last_row():
                ax.set_xlabel("")
        left = 0
        if shared_ylabel:
            fig.supylabel(shared_ylabel, fontsize=LABEL_PT, x=0.01)
            left = 0.05
        fig.tight_layout(pad=0.3, h_pad=0.6, w_pad=0.6, rect=(left, 0, 1, top))

    def validity_layout(fig):
        fig._suptitle.set_y(1.0)
        fig._suptitle.set_va("top")
        top_legend_layout(fig, ncol=3, top=0.915, legend_y=0.965)

    def one_line_titles(fig):
        for ax in fig.axes:
            ax.set_title(ax.get_title().replace("\n", " "), fontsize=LABEL_PT)
        fig.tight_layout(pad=0.3)

    def mechanism_layout(fig):
        # Legend in one row above the axes; seed names a fixed distance
        # below the VaR/CVaR tick labels.
        from matplotlib.transforms import ScaledTranslation
        ax = fig.axes[0]
        leg = ax.get_legend()
        handles, labels = list(leg.legend_handles), [t.get_text() for t in leg.get_texts()]
        leg.remove()
        fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, fontsize=LABEL_PT,
                   bbox_to_anchor=(0.5, 1.0), handlelength=1.6, handletextpad=0.5, columnspacing=1.5)
        shift = ScaledTranslation(0, -13 / 72, fig.dpi_scale_trans)
        for t in ax.texts:
            t.set_y(0)
            t.set_transform(ax.get_xaxis_transform() + shift)
            t.set_va("top")
            t.set_fontsize(LABEL_PT)
        fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.92))

    for src, name, width, opts, fn in [
        ("paper_npv.png", "fig07_paper_npv.png", TEXT, {"relayout": one_line_titles}, spe.fig_npv),
        ("paper_infeasibility_mechanism.png", "fig08_paper_infeasibility_mechanism.png", 0.85 * TEXT,
         {"relayout": mechanism_layout, "height_in": 2.6}, spe.fig_infeasibility_mechanism),
        ("paper_hm_rmse.png", "fig13_paper_hm_rmse.png", COL,
         {"relayout": lambda f: top_legend_layout(f, 2, 0.87, "member-mean PERMX RMSE to truth [log mD]",
                                                      join_titles=False),
          "height_in": 3.6}, spe.fig_hm_rmse),
    ]:
        if want(name):
            with paper_figures({src: (name, width, opts)}, OUT):
                fn()
    validity = {"": ("fig11_paper_hm_validity_unconstrained.png", "unconstrained"),
                "f": ("fig12_paper_hm_validity_cvar.png", "demanding (CVaR)")}
    for arm, (name, label) in validity.items():
        if want(name):
            src = f"paper_hm_validity_{label.replace(' ', '_').replace('(', '').replace(')', '')}.png"
            with paper_figures({src: (name, TEXT, {"relayout": validity_layout, "height_in": 3.7})}, OUT):
                spe.fig_prior_posterior_validity(arm, label)

    import plot_perm_maps as perm

    def maps_layout(fig, bottom, right=0.86, w_pad=0.4):
        # Maps on a grid, one colorbar on the right spanning them, the well
        # legend below. tight_layout ignores the hand-placed colorbar axes.
        import matplotlib.patheffects as pe
        cax = [a for a in fig.axes if a.get_subplotspec() is None]
        maps = [a for a in fig.axes if a.get_subplotspec() is not None]
        for a in maps:  # well names: tick size, lighter halo than on screen
            for t in a.texts:
                t.set_fontsize(TICK_PT); t.set_fontweight("normal")
                t.set_path_effects([pe.withStroke(linewidth=1.2, foreground="white")])
        for leg in list(fig.legends):
            handles, labels = maps[0].get_legend_handles_labels()
            leg.remove()
            fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False,
                       fontsize=LABEL_PT, handletextpad=0.3, columnspacing=1.5,
                       borderaxespad=0.1)
        fig.tight_layout(pad=0.3, h_pad=0.6, w_pad=w_pad, rect=(0, bottom, right, 1))
        y0 = min(a.get_position().y0 for a in maps)
        y1 = max(a.get_position().y1 for a in maps)
        x1 = max(a.get_position().x1 for a in maps)
        for c in cax:
            c.set_position([x1 + 0.02, y0, 0.025, y1 - y0])
        for leg in fig.legends:
            leg.set_bbox_to_anchor((x1 / 2, 0), transform=fig.transFigure)

    def posteriors_layout(fig):
        # Panels are ~1 in wide at print size: well names (given in fig06)
        # would collide, so keep the markers only. Seeds label the columns,
        # scenarios the rows.
        grid_axes = [a for a in fig.axes if a.get_subplotspec() is not None]
        rows = {}
        for a in grid_axes:
            ss = a.get_subplotspec()
            rows.setdefault(ss.rowspan.start, []).append(a)
        for r, axs in sorted(rows.items()):
            axs.sort(key=lambda a: a.get_subplotspec().colspan.start)
            scen = axs[1].get_title().split("\n")[0]
            for c, a in enumerate(axs):
                for t in list(a.texts):
                    t.remove()
                seed = a.get_title().split("\n")[-1]
                a.set_title(seed if r == 0 else "", fontsize=LABEL_PT, pad=3)
            axs[0].set_ylabel(scen, fontsize=LABEL_PT, labelpad=3)
        maps_layout(fig, 0.045, right=0.84, w_pad=1.0)

    maps = [("v3_perm_truth_prior.png", "fig06_perm_truth_prior.png", 0.8 * TEXT,
             {"relayout": lambda f: maps_layout(f, 0.11)}),
            ("v3_perm_posteriors.png", "fig14_perm_posteriors.png", 0.62 * TEXT,
             {"relayout": posteriors_layout, "height_in": 5.0})]
    mapping = {src: (name, width, opts) for src, name, width, opts in maps if want(name)}
    if mapping:
        with paper_figures(mapping, OUT):
            perm.make("v3")


if __name__ == "__main__":
    main()
