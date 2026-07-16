"""Reusable CLRM diagnostic plots -- not SPE10-specific. Both functions take
plain numpy arrays plus labels, so the same two functions should work for
Egg/SPE1 CLRM runs too (different grid shape, different keys/field names),
not just SPE10 -- only the *data loading* (grid shape, deck parsing, well
names) is dataset-specific, and that lives in each example's own
``run_and_plot.py``.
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
    truth_data: dict[str, tuple[np.ndarray, np.ndarray]],
    out_path: str,
    percentiles: tuple[float, float] = (10, 90),
) -> None:
    """A ``len(keys)`` x ``len(stage_labels)`` grid of fan charts: for each
    summary vector (a row) and each CLRM stage (a column), the ensemble's
    percentile band + mean over time, against the truth's own curve.

    ``stage_data[i][key]`` is ``(years, ensemble_array)`` with
    ``ensemble_array`` shape ``(Ne, len(years))`` -- i.e. every realization
    already resampled onto the same time axis (see ``resample`` in
    ``petlab.io``, used the same way ES-MDA's own history-match step
    truncates/aligns production data). ``truth_data[key]`` is
    ``(years, values)``.
    """

    n_keys, n_stages = len(keys), len(stage_labels)
    fig, axes = plt.subplots(n_keys, n_stages, figsize=(3.2 * n_stages, 2.6 * n_keys), sharex="col", squeeze=False)

    for row, key in enumerate(keys):
        for col, (label, data) in enumerate(zip(stage_labels, stage_data)):
            ax = axes[row][col]
            years, ens = data[key]
            lo, hi = np.percentile(ens, percentiles, axis=0)
            ax.fill_between(years, lo, hi, alpha=0.3, color="tab:blue", label=f"P{percentiles[0]:g}-P{percentiles[1]:g}")
            ax.plot(years, ens.mean(axis=0), color="tab:blue", lw=1.3, label="ensemble mean")

            t_years, t_vals = truth_data[key]
            ax.plot(t_years, t_vals, color="black", lw=1.3, ls="--", label="truth")

            if row == 0:
                ax.set_title(label, fontsize=10)
            if col == 0:
                ax.set_ylabel(key)
            if row == n_keys - 1:
                ax.set_xlabel("years")

    axes[0][0].legend(fontsize=7, loc="best")
    fig.suptitle("Ensemble production fan charts across CLRM stages")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
