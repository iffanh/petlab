#!/usr/bin/env python3
"""Run the SPE10 CLRM demo (data/SPE10_CLRM/SPE10_CLRM.json) and produce two
diagnostic figures under this folder's ``figs/``:

1. ``permx_progress.png``   -- ensemble-mean PERMX at each CLRM stage vs. the
   held-out truth's actual PERMX field (data we'd never have in a real
   deployment, only available here because this is a synthetic-truth demo).
2. ``production_fan_charts.png`` -- ensemble production (FOPR/FWIR) spread
   vs. the truth's own production, at each stage.

Usage: ``python3 examples/optimization/spe10/run_and_plot.py [simulator_path]``
(defaults to ``/usr/bin/flow``). Pass ``--skip-run`` to re-plot an
already-completed run (e.g. after tweaking ``FAN_KEYS`` below) without
re-simulating everything.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from plotting import plot_field_progress, plot_production_fan_charts  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "src"))
from petlab import clrm  # noqa: E402
from petlab.config import CLRMConfig  # noqa: E402
from petlab.io import resample  # noqa: E402

CONFIG_PATH = "data/SPE10_CLRM/SPE10_CLRM.json"
GRID_SHAPE = (60, 60)  # (nx, ny) -- DIMENS 60 60 1
FIELD_NAME = "$PERMXARR"
TRUTH_PERMX_PATH = "data/SPE10_CLRM/realizations/PERMX_100.INC"
FAN_KEYS = ["FOPR", "FWIR"]
FIGS_DIR = os.path.join(os.path.dirname(__file__), "figs")


def _extract_deck_array(path: str, keyword: str) -> np.ndarray:
    """Pull one ``KEYWORD <values> /`` block's values out of a plain-text
    Eclipse deck (same convention used throughout ``petlab.deck``)."""
    with open(path) as f:
        text = f.read()
    idx = text.index(keyword)
    rest = text[idx + len(keyword):]
    end = rest.index("/")
    return np.array([float(t) for t in rest[:end].split()])


def _deck_stem(config) -> str:
    return Path(config.root).stem


def _permx_progress(config: CLRMConfig) -> tuple[list[np.ndarray], np.ndarray, list[str]]:
    prior = config.prior
    stem = _deck_stem(prior)
    case_numbers = list(range(1, prior.ne + 1))

    prior_arrays = [
        _extract_deck_array(f"{config.output_dir}/stage_0/BASE_{prior.name}/{stem}_{c}/{stem}_{c}.DATA", "\nPERMX\n")
        for c in case_numbers
    ]
    stage_means = [np.mean(prior_arrays, axis=0).reshape(GRID_SHAPE, order="F")]
    labels = ["Prior"]

    prefix = FIELD_NAME.lstrip("$")
    for stage_idx in range(len(config.stages)):
        arrs = [np.load(f"{config.output_dir}/stage_{stage_idx}/posterior/{prefix}_{c}.npy") for c in case_numbers]
        # _save_posterior already exponentiates PERM-like fields back to
        # physical space before saving -- no further np.exp needed here.
        stage_means.append(np.mean(arrs, axis=0).reshape(GRID_SHAPE, order="F"))
        labels.append(f"Stage {stage_idx + 1}")

    truth = _extract_deck_array(TRUTH_PERMX_PATH, "PERMX\n").reshape(GRID_SHAPE, order="F")
    return stage_means, truth, labels


def _load_summary(summary_dir: str, name: str, key: str) -> tuple[np.ndarray, np.ndarray]:
    years = np.load(f"{summary_dir}/{name}/YEARS.npy")
    values = np.load(f"{summary_dir}/{name}/{key}.npy")
    return years, values


def _fan_chart_data(config: CLRMConfig) -> tuple[list[dict], dict, list[str]]:
    prior = config.prior
    stem = _deck_stem(prior)
    case_numbers = list(range(1, prior.ne + 1))
    truth_name = f"{_deck_stem(config.truth)}_{config.truth_case_number}"

    stage_data = []
    labels = []
    for stage_idx in range(len(config.stages)):
        truth_dir = f"{config.output_dir}/stage_{stage_idx}/truth/results/summary"
        ens_dir = f"{config.output_dir}/stage_{stage_idx}/ensemble/results/summary"

        truth_years, _ = _load_summary(truth_dir, truth_name, FAN_KEYS[0])
        data = {}
        for key in FAN_KEYS:
            ens_values = []
            for c in case_numbers:
                real_years, real_values = _load_summary(ens_dir, f"{stem}_{c}", key)
                ens_values.append(resample(truth_years, real_years, real_values))
            data[key] = (truth_years, np.array(ens_values))
        stage_data.append(data)
        labels.append(f"Stage {stage_idx + 1}")

    # Truth curves from the *final* stage's truth run (the fully-applied
    # control sequence), same as `clrm.py`'s own `final_truth_objective`.
    last_stage = len(config.stages) - 1
    truth_dir = f"{config.output_dir}/stage_{last_stage}/truth/results/summary"
    truth_data = {key: _load_summary(truth_dir, truth_name, key) for key in FAN_KEYS}

    return stage_data, truth_data, labels


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("simulator", nargs="?", default="/usr/bin/flow")
    parser.add_argument("--skip-run", action="store_true", help="re-plot an already-completed run without re-simulating")
    args = parser.parse_args()

    config = CLRMConfig.from_json(CONFIG_PATH)

    if not args.skip_run:
        result = clrm.run(config, args.simulator)
        print(f"CLRM run '{result.name}' finished after {len(result.stages)} stage(s)")

    os.makedirs(FIGS_DIR, exist_ok=True)

    stage_means, truth, labels = _permx_progress(config)
    plot_field_progress(
        field_name="PERMX [mD]",
        stage_means=stage_means,
        truth=truth,
        stage_labels=labels,
        out_path=os.path.join(FIGS_DIR, "permx_progress.png"),
    )
    print(f"Wrote {FIGS_DIR}/permx_progress.png")

    stage_data, truth_data, labels = _fan_chart_data(config)
    plot_production_fan_charts(
        keys=FAN_KEYS,
        stage_labels=labels,
        stage_data=stage_data,
        truth_data=truth_data,
        out_path=os.path.join(FIGS_DIR, "production_fan_charts.png"),
    )
    print(f"Wrote {FIGS_DIR}/production_fan_charts.png")


if __name__ == "__main__":
    main()
