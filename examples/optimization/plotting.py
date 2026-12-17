"""Reusable CLRM diagnostic plots -- not SPE10-specific (lives in
``examples/optimization/``, a level above any one dataset's folder, for
exactly this reason). Every function here takes plain numpy arrays/dicts
plus labels; only the *data loading* (grid shape or scalar parameters,
deck/control-name parsing, well names, output_dir layout) is dataset-
specific, and that lives in each dataset's own ``run_and_plot.py``
(``examples/optimization/{egg,spe1,spe10}/run_and_plot.py``).
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt


def plot_field_progress(
    field_name: str,
    stage_means: list[np.ndarray],
    truth: np.ndarray,
    stage_labels: list[str],
    out_path: str,
    log_scale: bool = True,
    cmap: str = "viridis",
) -> None:
    """One row of heatmaps: the ensemble-mean field at each CLRM stage
    (``stage_means``, each a 2D array, same shape as ``truth``), followed by
    the truth field itself -- all on a shared color scale so the panels are
    directly comparable. ``log_scale`` (on by default, since this is meant
    for permeability-like fields) displays log10 of the values but labels
    the colorbar in the original units.
    """

    panels = list(stage_means) + [truth]
    labels = list(stage_labels) + ["Truth"]

    plotted = [np.log10(p) for p in panels] if log_scale else panels
    vmin = min(p.min() for p in plotted)
    vmax = max(p.max() for p in plotted)

    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(2.8 * n, 3.2), constrained_layout=True)
    if n == 1:
        axes = [axes]

    for ax, data, label in zip(axes, plotted, labels):
        im = ax.imshow(data.T, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(label, fontsize=10)
        ax.set_xlabel("I")
        ax.set_ylabel("J")

    cbar_label = f"log10({field_name})" if log_scale else field_name
    fig.colorbar(im, ax=axes, shrink=0.8, label=cbar_label)
    fig.suptitle(f"Ensemble-mean {field_name} vs. truth across CLRM stages")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_production_fan_charts(
    keys: list[str],
    stage_labels: list[str],
    stage_data: list[dict[str, tuple[np.ndarray, np.ndarray]]],
    truth_data: dict[str, tuple[np.ndarray, np.ndarray]] | list[dict[str, tuple[np.ndarray, np.ndarray]]],
    out_path: str,
    percentiles: tuple[float, float] = (10, 90),
    title: str = "Ensemble production fan charts across CLRM stages",
) -> None:
    """A ``len(keys)`` x ``len(stage_labels)`` grid of fan charts: for each
    summary vector (a row) and each CLRM stage (a column), the ensemble's
    percentile band + mean over time, against the truth's own curve.

    ``stage_data[i][key]`` is ``(years, ensemble_array)`` with
    ``ensemble_array`` shape ``(Ne, len(years))`` -- i.e. every realization
    already resampled onto the same time axis (see ``resample`` in
    ``petlab.io``, used the same way ES-MDA's own history-match step
    truncates/aligns production data).

    ``truth_data`` is either a single ``{key: (years, values)}`` dict,
    reused for every column (the common case: every column's ensemble ran
    under a *different* control, but all get compared against the same
    already-realized truth) -- or a list of one such dict per column, for
    when each column's truth was *also* simulated under that column's own,
    different control (e.g. comparing "controls optimized against the
    prior" vs. "controls optimized against the final posterior," where the
    truth run itself differs between the two).
    """

    if isinstance(truth_data, dict):
        truth_data = [truth_data] * len(stage_labels)

    n_keys, n_stages = len(keys), len(stage_labels)
    fig, axes = plt.subplots(n_keys, n_stages, figsize=(3.2 * n_stages, 2.6 * n_keys), sharex="col", squeeze=False)

    for row, key in enumerate(keys):
        for col, (label, data) in enumerate(zip(stage_labels, stage_data)):
            ax = axes[row][col]
            years, ens = data[key]
            lo, hi = np.percentile(ens, percentiles, axis=0)
            ax.fill_between(years, lo, hi, alpha=0.3, color="tab:blue", label=f"P{percentiles[0]:g}-P{percentiles[1]:g}")
            ax.plot(years, ens.mean(axis=0), color="tab:blue", lw=1.3, label="ensemble mean")

            t_years, t_vals = truth_data[col][key]
            ax.plot(t_years, t_vals, color="black", lw=1.3, ls="--", label="truth")

            if row == 0:
                ax.set_title(label, fontsize=10)
            if col == 0:
                ax.set_ylabel(key)
            if row == n_keys - 1:
                ax.set_xlabel("years")

    axes[0][0].legend(fontsize=7, loc="best")
    # A long title on a narrow (few-column) figure overflows both edges at
    # the default fontsize -- shrink it and let matplotlib wrap.
    fig.suptitle(title, fontsize=min(12, 10 + n_stages), wrap=True)
    # tight_layout doesn't reserve space for suptitle on its own -- fine
    # with the usual few rows, but a tall grid (many keys) pushes row 0's
    # titles right up into it. Scale the top margin down with row count so
    # the reserved band stays roughly constant in absolute figure-inches.
    fig.tight_layout(rect=(0.0, 0.0, 1.0, min(0.97, 1.0 - 0.35 / (2.6 * n_keys))))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_control_schedule(
    well_names: list[str],
    stage_boundaries: list[float],
    plans: list[dict[str, np.ndarray]],
    applied: dict[str, np.ndarray],
    out_path: str,
) -> None:
    """One subplot per well: a step-plot of its control value across the
    receding horizon's time segments, one line per CLRM stage showing that
    stage's *plan* (frozen-so-far + best-guessed-future -- the ``x_best``
    CLRM optimized at that point, before later stages revise the
    not-yet-frozen part), colored from light (early stage) to dark (late
    stage), plus the final *applied* schedule (bold black) -- the actual
    decision once every segment got frozen. Watching earlier stages' guessed
    future segments converge onto the applied line *is* the receding-horizon
    idea: each re-optimization only has to get the immediate future right.

    ``stage_boundaries``: cumulative years marking the end of each horizon
    segment (e.g. ``[1.6, 3.2, 4.8, 6.4, 8.0]``).
    ``plans[p][well]``: array of length ``len(stage_boundaries)`` -- the
    full-horizon plan for that well as of CLRM stage ``p`` (0-indexed).
    ``applied[well]``: same shape -- the final, fully-realized schedule.
    """

    n_wells = len(well_names)
    time_edges = np.concatenate([[0.0], stage_boundaries])
    cmap = plt.get_cmap("viridis")

    fig, axes = plt.subplots(1, n_wells, figsize=(3.0 * n_wells, 3.2), squeeze=False, constrained_layout=True)
    axes = axes[0]

    for ax, well in zip(axes, well_names):
        for p, plan in enumerate(plans):
            values = plan[well]
            color = cmap(p / max(1, len(plans) - 1))
            ax.step(time_edges, np.concatenate([values[:1], values]), where="pre", color=color, alpha=0.7, lw=1.2, label=f"plan @ stage {p + 1}")

        values = applied[well]
        ax.step(time_edges, np.concatenate([values[:1], values]), where="pre", color="black", lw=2.0, label="applied")

        ax.set_title(well, fontsize=10)
        ax.set_xlabel("years")

    axes[0].set_ylabel("control value")
    axes[-1].legend(fontsize=6, loc="best")
    fig.suptitle("Well control schedule: evolving plan vs. applied")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_npv_trajectory(
    stage_labels: list[str],
    stage_data: list[tuple[np.ndarray, np.ndarray]],
    truth_data: tuple[np.ndarray, np.ndarray] | list[tuple[np.ndarray, np.ndarray]],
    out_path: str,
    percentiles: tuple[float, float] = (10, 90),
    title: str = "NPV trajectory across CLRM stages",
) -> None:
    """One fan chart per CLRM stage of *cumulative discounted* NPV over
    time (``petlab.objective.calculate_npv``'s own per-timestep trajectory,
    not just its final value) -- ensemble spread + mean against the truth's
    own NPV trajectory.

    ``stage_data[i]`` is ``(years, npv_array)`` with ``npv_array`` shape
    ``(Ne, len(years))`` (one row per realization, already on a shared
    time axis -- ``calculate_npv``'s own output shape, transposed).

    ``truth_data`` is either a single ``(years, values)`` trajectory, reused
    for every column, or a list of one per column -- see
    ``plot_production_fan_charts`` for when the latter matters (each
    column's ensemble *and* truth were simulated under a different
    control).
    """

    if isinstance(truth_data, tuple):
        truth_data = [truth_data] * len(stage_labels)

    n_stages = len(stage_labels)
    fig, axes = plt.subplots(1, n_stages, figsize=(3.2 * n_stages, 3.0), squeeze=False)
    axes = axes[0]

    for ax, label, (years, npv), (t_years, t_vals) in zip(axes, stage_labels, stage_data, truth_data):
        lo, hi = np.percentile(npv, percentiles, axis=0)
        ax.fill_between(years, lo, hi, alpha=0.3, color="tab:green", label=f"P{percentiles[0]:g}-P{percentiles[1]:g}")
        ax.plot(years, npv.mean(axis=0), color="tab:green", lw=1.3, label="ensemble mean")

        ax.plot(t_years, t_vals, color="black", lw=1.3, ls="--", label="truth")

        ax.set_title(label, fontsize=10)
        ax.set_xlabel("years")
        ax.set_ylabel("NPV")

    axes[0].legend(fontsize=7, loc="best")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_optimizer_trace(
    stage_labels: list[str],
    stage_traces: list[list[float]],
    out_path: str,
    ylabel: str,
    title: str,
    higher_is_better: bool = True,
) -> None:
    """One subplot per CLRM stage: the optimizer's per-evaluation trace
    (``StageDiagnostics.optimizer_history``'s ``"f"`` for objective-vs-
    iteration, or ``"vartheta"`` for the trust-region-filter method's
    feasibility measure -- see that field's docstring on why "vartheta"
    isn't literally "the" constraint value when there are no
    equality/inequality constraints configured, as in the shipped Egg/
    SPE1/SPE10 demos). A stage with an empty trace (``optimizer_history``
    wasn't recorded before this was added -- an older saved
    ``clrm_result.json`` -- or the run had 0 free controls left) is
    skipped with a note instead of a blank/broken subplot.
    """

    n_stages = len(stage_labels)
    fig, axes = plt.subplots(1, n_stages, figsize=(3.2 * n_stages, 3.0), squeeze=False)
    axes = axes[0]

    for ax, label, trace in zip(axes, stage_labels, stage_traces):
        if not trace:
            ax.text(0.5, 0.5, "no data\n(re-run needed)", ha="center", va="center", fontsize=8, transform=ax.transAxes)
        else:
            # Some evaluations (e.g. filter-rejected DFTR steps) don't record
            # every history field -- those show up as None and become gaps
            # (NaN) in the line rather than crashing or being silently dropped.
            raw = [np.nan if v is None else v for v in trace]
            values = [-v for v in raw] if higher_is_better else raw
            ax.plot(range(1, len(values) + 1), values, color="tab:purple", lw=1.2, marker="o", markersize=2)
        ax.set_title(label, fontsize=10)
        ax.set_xlabel("evaluation #")

    axes[0].set_ylabel(ylabel)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_property_bar_chart(
    param_names: list[str],
    stage_labels: list[str],
    stage_values: list[dict[str, np.ndarray]],
    truth_values: dict[str, float],
    out_path: str,
) -> None:
    """One subplot per scalar parameter: a bar per CLRM stage (ensemble
    mean, error bar = +/- 1 std across the ensemble) plus a horizontal
    line marking the true value -- the scalar-parameter equivalent of
    ``plot_field_progress`` for a full field (SPE1's 4 scalars vs. Egg/
    SPE10's PERMX/Y/Z fields).

    ``stage_values[i][param]``: 1D array, one value per realization, at
    CLRM stage ``i`` (``stage_labels[0]`` is conventionally "Prior", the
    pre-ES-MDA ensemble). ``truth_values[param]``: the single true value.
    """

    n_params = len(param_names)
    fig, axes = plt.subplots(1, n_params, figsize=(3.0 * n_params, 3.2), squeeze=False)
    axes = axes[0]

    x = np.arange(len(stage_labels))
    for ax, param in zip(axes, param_names):
        means = [stage_values[i][param].mean() for i in range(len(stage_labels))]
        stds = [stage_values[i][param].std() for i in range(len(stage_labels))]
        ax.bar(x, means, yerr=stds, capsize=3, color="tab:blue", alpha=0.7)
        ax.axhline(truth_values[param], color="black", ls="--", lw=1.3, label="truth")

        ax.set_title(param, fontsize=10)
        ax.set_xticks(x)
        ax.set_xticklabels(stage_labels, rotation=45, ha="right", fontsize=8)

    axes[0].legend(fontsize=7, loc="best")
    fig.suptitle("Ensemble parameter values vs. truth across CLRM stages")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
