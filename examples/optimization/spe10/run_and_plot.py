#!/usr/bin/env python3
"""Run the SPE10 CLRM demo (data/SPE10_CLRM/SPE10_CLRM.json) and produce
diagnostic figures under this folder's ``figs/``:

1. ``permx_progress.png``   -- ensemble-mean PERMX at each CLRM stage vs. the
   held-out truth's actual PERMX field (data we'd never have in a real
   deployment, only available here because this is a synthetic-truth demo).
2. ``production_fan_charts.png`` -- field-level ensemble production
   (FOPR/FWIR) spread vs. the truth's own production, at each stage,
   *including* a "Prior" column: the original (pre-ES-MDA) ensemble
   simulated with the default (un-optimized) controls -- the "if we'd done
   nothing yet" baseline.
3. ``production_fan_charts_per_well.png`` -- the same idea, per well
   (WOPR for each producer, WBHP for the injector) instead of field totals
   -- useful since a field-level match can hide individual wells that are
   badly off (or vice versa: a well average can look fine while offsetting
   errors cancel out).
4. ``control_schedule.png`` -- for each well, the evolving control schedule:
   one line per CLRM stage showing that stage's plan (frozen-so-far +
   best-guessed-future), plus the final applied schedule.
5. ``npv_trajectory.png`` -- ensemble NPV-over-time fan chart vs. the
   truth's own NPV trajectory, per stage.
6. ``objective_vs_iteration.png`` / ``constraint_vs_iteration.png`` -- the
   optimizer's per-evaluation trace within each stage. Needs
   ``StageDiagnostics.optimizer_history``, which older saved
   ``clrm_result.json`` files (from before that field existed) don't have
   -- those stages show "no data" instead of a trace. Note the shipped
   config has no equality/inequality constraints, so "constraint" here is
   DFTR's aggregate feasibility measure (vartheta), not a per-constraint
   value -- see ``StageDiagnostics.optimizer_history``'s docstring.

Usage: ``python3 examples/optimization/spe10/run_and_plot.py [simulator_path]``
(defaults to ``/usr/bin/flow``). Pass ``--skip-run`` to re-plot an
already-completed run (e.g. after tweaking ``FAN_KEYS``/``PER_WELL_FAN_KEYS``
below) without re-running the (expensive) CLRM loop -- the small
prior-baseline simulation for figures 2-3 still runs either way, since it's
not part of a saved ``clrm_result.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from plotting import (  # noqa: E402
    plot_control_schedule,
    plot_field_progress,
    plot_npv_trajectory,
    plot_optimizer_trace,
    plot_production_fan_charts,
)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "src"))
from petlab import clrm, ensemble, objective  # noqa: E402
from petlab.config import CLRMConfig  # noqa: E402
from petlab.io import resample  # noqa: E402
from petlab.objective import calculate_npv, get_unit  # noqa: E402

CONFIG_PATH = "data/SPE10_CLRM/SPE10_CLRM.json"
GRID_SHAPE = (60, 60)  # (nx, ny) -- DIMENS 60 60 1
FIELD_NAME = "$PERMXARR"
TRUTH_PERMX_PATH = "data/SPE10_CLRM/realizations/PERMX_100.INC"
FAN_KEYS = ["FOPR", "FWIR"]
PER_WELL_FAN_KEYS = ["WOPR:PROD1", "WOPR:PROD2", "WOPR:PROD3", "WOPR:PROD4", "WBHP:INJ1"]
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


def _fan_chart_data(config: CLRMConfig, keys: list[str]) -> tuple[list[dict], dict, list[str]]:
    prior = config.prior
    stem = _deck_stem(prior)
    case_numbers = list(range(1, prior.ne + 1))
    truth_name = f"{_deck_stem(config.truth)}_{config.truth_case_number}"

    stage_data = []
    labels = []
    for stage_idx in range(len(config.stages)):
        truth_dir = f"{config.output_dir}/stage_{stage_idx}/truth/results/summary"
        ens_dir = f"{config.output_dir}/stage_{stage_idx}/ensemble/results/summary"

        truth_years, _ = _load_summary(truth_dir, truth_name, keys[0])
        data = {}
        for key in keys:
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
    truth_data = {key: _load_summary(truth_dir, truth_name, key) for key in keys}

    return stage_data, truth_data, labels


def _simulate_prior_baseline(config: CLRMConfig, simulator_path: str) -> str:
    """Simulate the *original* (pre-ES-MDA) prior ensemble with the default
    (un-optimized) controls -- not part of `clrm.run`'s own output, since
    CLRM only ever evaluates the prior ensemble at an optimized control
    vector. This is the "if we'd done nothing yet" baseline the production
    fan chart's other columns implicitly improve on. Returns the simfolder
    path so callers can pull whichever summary keys they need out of it
    without re-simulating (see `_prior_fan_chart_data`)."""

    prior = config.prior
    stem = _deck_stem(prior)
    case_numbers = list(range(1, prior.ne + 1))

    base_dir = f"{config.output_dir}/stage_0/BASE_{prior.name}"
    baseline_study = ensemble.Study(
        name=f"{prior.name}_baseline",
        config=prior,
        case_numbers=case_numbers,
        base_realizations={f"{stem}_{c}": f"{base_dir}/{stem}_{c}/{stem}_{c}.DATA" for c in case_numbers},
    )

    x0 = np.array([c.default for c in prior.controls])
    simfolder = f"{config.output_dir}/baseline/ensemble"
    objective.evaluate(x0, prior, baseline_study, simulator_path, simfolder)
    return simfolder


def _prior_fan_chart_data(config: CLRMConfig, keys: list[str], simfolder: str) -> dict:
    """Pull ``keys`` out of an already-simulated prior baseline (see
    `_simulate_prior_baseline`)."""

    prior = config.prior
    stem = _deck_stem(prior)
    case_numbers = list(range(1, prior.ne + 1))

    summary_dir = f"{simfolder}/results/summary"
    ref_years, _ = _load_summary(summary_dir, f"{stem}_1", keys[0])
    data = {}
    for key in keys:
        ens_values = []
        for c in case_numbers:
            real_years, real_values = _load_summary(summary_dir, f"{stem}_{c}", key)
            ens_values.append(resample(ref_years, real_years, real_values))
        data[key] = (ref_years, np.array(ens_values))
    return data


_CONTROL_NAME_RE = re.compile(r"^\$(PROD\d+BHP|INJ\d+BHP)(\d+)$")


def _control_schedule_data(config: CLRMConfig) -> tuple[list[str], list[float], list[dict[str, np.ndarray]], dict[str, np.ndarray]]:
    """Parse SPE10_CLRM's `$PRODnBHP{stage}`/`$INJnBHP{stage}` control
    naming convention to regroup the flat 25-control vectors CLRM records
    (`x_best` per stage, `applied_controls` at the end) into one time
    series per well. Dataset-specific (Egg/SPE1 use different control
    names), unlike `plotting.plot_control_schedule` itself."""

    with open(f"{config.output_dir}/clrm_result.json") as f:
        result = json.load(f)

    control_names = [c.name for c in config.prior.controls]
    matches = [_CONTROL_NAME_RE.match(n) for n in control_names]
    if any(m is None for m in matches):
        raise ValueError(f"Control name(s) don't match the expected $WELLBHP{{stage}} pattern: {control_names}")

    wells = sorted({m.group(1) for m in matches})
    n_stages = len(config.stages)

    def to_per_well(x: list[float]) -> dict[str, np.ndarray]:
        per_well = {w: np.zeros(n_stages) for w in wells}
        for m, v in zip(matches, x):
            per_well[m.group(1)][int(m.group(2)) - 1] = v
        return per_well

    plans = [to_per_well(s["x_best"]) for s in result["stages"]]
    applied = to_per_well(result["applied_controls"])
    boundaries = [s.checkpoint_years for s in config.stages]
    return wells, boundaries, plans, applied


_NPV_KEYS = ["YEARS", "FOPR", "FWPR", "FGPR", "FGIR", "FWIR"]


def _summary_paths(summary_dir: str, names: list[str]) -> dict[str, dict[str, str]]:
    """Build the ``{name: {key: path}}`` dict ``petlab.objective.calculate_npv``
    expects, for whichever of ``_NPV_KEYS`` actually got extracted (missing
    keys contribute zero cashflow -- see ``calculate_npv``'s docstring)."""

    paths: dict[str, dict[str, str]] = {}
    for name in names:
        paths[name] = {}
        for key in _NPV_KEYS:
            p = f"{summary_dir}/{name}/{key}.npy"
            if os.path.isfile(p):
                paths[name][key] = p
    return paths


def _npv_trajectory_data(config: CLRMConfig) -> tuple[list[tuple[np.ndarray, np.ndarray]], tuple[np.ndarray, np.ndarray]]:
    """Per-stage ensemble NPV-over-time (``calculate_npv``'s own
    per-timestep trajectory, not just its final value) vs. the truth's own
    -- from each stage's already-simulated summary output, no
    re-simulation needed."""

    prior = config.prior
    stem = _deck_stem(prior)
    names = [f"{stem}_{c}" for c in range(1, prior.ne + 1)]
    truth_name = f"{_deck_stem(config.truth)}_{config.truth_case_number}"

    unit = get_unit(f"{config.output_dir}/stage_0/BASE_{prior.name}/{names[0]}/{names[0]}.DATA")

    stage_data = []
    for stage_idx in range(len(config.stages)):
        ens_dir = f"{config.output_dir}/stage_{stage_idx}/ensemble/results/summary"
        npv = calculate_npv(_summary_paths(ens_dir, names), [True] * len(names), unit)  # (tN, Ne)
        years = np.load(f"{ens_dir}/{names[0]}/YEARS.npy")[: npv.shape[0]]
        stage_data.append((years, npv.T))  # -> (Ne, tN)

    last_stage = len(config.stages) - 1
    truth_dir = f"{config.output_dir}/stage_{last_stage}/truth/results/summary"
    truth_npv = calculate_npv(_summary_paths(truth_dir, [truth_name]), [True], unit)  # (tN, 1)
    truth_years = np.load(f"{truth_dir}/{truth_name}/YEARS.npy")[: truth_npv.shape[0]]

    return stage_data, (truth_years, truth_npv[:, 0])


def _optimizer_trace_data(config: CLRMConfig, key: str) -> tuple[list[str], list[list[float]]]:
    """Per-stage optimizer evaluation trace for ``key`` (``"f"`` for
    objective, ``"vartheta"`` for DFTR's feasibility measure) from
    ``StageDiagnostics.optimizer_history``, saved in ``clrm_result.json``.
    An older saved run (from before that field existed) has an empty
    history per stage -- returned as ``[]``, which ``plot_optimizer_trace``
    shows as "no data" instead of crashing."""

    with open(f"{config.output_dir}/clrm_result.json") as f:
        result = json.load(f)

    labels = [f"Stage {s['stage'] + 1}" for s in result["stages"]]
    traces = [s.get("optimizer_history", {}).get(key, []) for s in result["stages"]]
    return labels, traces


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

    baseline_simfolder = _simulate_prior_baseline(config, args.simulator)

    stage_data, truth_data, labels = _fan_chart_data(config, FAN_KEYS)
    prior_data = _prior_fan_chart_data(config, FAN_KEYS, baseline_simfolder)
    plot_production_fan_charts(
        keys=FAN_KEYS,
        stage_labels=["Prior"] + labels,
        stage_data=[prior_data] + stage_data,
        truth_data=truth_data,
        out_path=os.path.join(FIGS_DIR, "production_fan_charts.png"),
    )
    print(f"Wrote {FIGS_DIR}/production_fan_charts.png")

    well_stage_data, well_truth_data, well_labels = _fan_chart_data(config, PER_WELL_FAN_KEYS)
    well_prior_data = _prior_fan_chart_data(config, PER_WELL_FAN_KEYS, baseline_simfolder)
    plot_production_fan_charts(
        keys=PER_WELL_FAN_KEYS,
        stage_labels=["Prior"] + well_labels,
        stage_data=[well_prior_data] + well_stage_data,
        truth_data=well_truth_data,
        out_path=os.path.join(FIGS_DIR, "production_fan_charts_per_well.png"),
    )
    print(f"Wrote {FIGS_DIR}/production_fan_charts_per_well.png")

    wells, boundaries, plans, applied = _control_schedule_data(config)
    plot_control_schedule(
        well_names=wells,
        stage_boundaries=boundaries,
        plans=plans,
        applied=applied,
        out_path=os.path.join(FIGS_DIR, "control_schedule.png"),
    )
    print(f"Wrote {FIGS_DIR}/control_schedule.png")

    npv_stage_data, npv_truth_data = _npv_trajectory_data(config)
    plot_npv_trajectory(
        stage_labels=[f"Stage {i + 1}" for i in range(len(config.stages))],
        stage_data=npv_stage_data,
        truth_data=npv_truth_data,
        out_path=os.path.join(FIGS_DIR, "npv_trajectory.png"),
    )
    print(f"Wrote {FIGS_DIR}/npv_trajectory.png")

    obj_labels, obj_traces = _optimizer_trace_data(config, "f")
    plot_optimizer_trace(
        stage_labels=obj_labels,
        stage_traces=obj_traces,
        out_path=os.path.join(FIGS_DIR, "objective_vs_iteration.png"),
        ylabel="objective (NPV)",
        title="Objective vs. evaluation # across CLRM stages",
        higher_is_better=True,
    )
    print(f"Wrote {FIGS_DIR}/objective_vs_iteration.png")

    con_labels, con_traces = _optimizer_trace_data(config, "vartheta")
    plot_optimizer_trace(
        stage_labels=con_labels,
        stage_traces=con_traces,
        out_path=os.path.join(FIGS_DIR, "constraint_vs_iteration.png"),
        ylabel="vartheta (feasibility measure)",
        title="Constraint (DFTR vartheta) vs. evaluation # across CLRM stages",
        higher_is_better=False,
    )
    print(f"Wrote {FIGS_DIR}/constraint_vs_iteration.png")


if __name__ == "__main__":
    main()
