#!/usr/bin/env python3
"""Post-analysis for an already-completed SPE1 CLRM run
(data/SPE1_Ensemble/SPE1_CLRM.json -> simulations/clrm/spe1_demo/). Unlike
the SPE10 script, this one never re-runs CLRM -- it only reads back
``clrm_result.json`` and the saved per-stage simulation output. Produces,
under this folder's ``figs/``:

1. ``control_schedule.png`` -- for each well (PROD/INJ), the evolving
   control schedule: one line per CLRM stage showing that stage's plan
   (frozen-so-far + best-guessed-future), plus the final applied schedule.
2. ``property_bar_chart.png`` -- the 4 scalar parameters ($POROSITY/
   $PERMX1/$PERMX2/$PERMX3), ensemble mean +/- std at each stage (Prior +
   post-ES-MDA per stage) vs. the true scalar value.
3. ``production_fan_charts_per_well.png`` -- per-well production (WOPR and
   WGOR for PROD, WBHP for INJ) ensemble spread vs. the truth's own
   production, at each stage, including a "Prior" column (original
   ensemble at default controls).
4. ``production_fan_charts_prior_vs_final.png`` -- the "value of closing
   the loop" at the per-well production level: "Optimized Prior" (ensemble
   *and* truth both simulated under the control vector optimized once
   against the uninformed prior, stage 0) vs. "Optimized Stage N" (both
   simulated under the final, fully-decided control vector) -- unlike (3),
   each column here has its *own* truth curve, since the truth run itself
   differs between the two control vectors.
5. ``npv_trajectory.png`` -- ensemble NPV-over-time fan chart vs. the
   truth's own NPV trajectory, per stage. SPE1's deck only extracts FOPR
   at the field level (no FWPR/FGPR/FGIR/FWIR), so NPV here is oil revenue
   only -- see ``calculate_npv``'s docstring on missing keys defaulting to
   zero cashflow.
6. ``npv_trajectory_prior_vs_final.png`` -- same "Optimized Prior" vs.
   "Optimized Stage N" comparison as (4), for NPV.
7. ``objective_vs_iteration.png`` / ``constraint_vs_iteration.png`` -- the
   optimizer's per-evaluation trace within each stage. If
   ``optimization.constraints`` in the config is non-empty (e.g. a max
   water-cut limit), "constraint" is DFTR's aggregate feasibility measure
   (vartheta) over *all* configured constraints together, not a
   per-constraint value.

At the end, prints the open-loop (controls optimized once against the
prior, applied to truth) vs. closed-loop (CLRM's actual final result) NPV
on the truth model -- the scalar version of what (4)/(6) show as curves.

Usage: ``python3 examples/optimization/spe1/run_and_plot.py [simulator_path]``
(defaults to ``/usr/bin/flow``, only used for the Prior-baseline simulation
in figure 3).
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
    plot_npv_trajectory,
    plot_optimizer_trace,
    plot_production_fan_charts,
    plot_property_bar_chart,
)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "src"))
from petlab import ensemble, objective  # noqa: E402
from petlab.config import CLRMConfig  # noqa: E402
from petlab.io import resample  # noqa: E402
from petlab.objective import calculate_npv, get_unit, npv_reference_years  # noqa: E402

CONFIG_PATH = "data/SPE1_Ensemble/SPE1_CLRM.json"
PARAM_NAMES = ["$POROSITY", "$PERMX1", "$PERMX2", "$PERMX3"]
PER_WELL_FAN_KEYS = ["WOPR:PROD", "WBHP:INJ", "WGOR:PROD"]
FIGS_DIR = os.path.join(os.path.dirname(__file__), "figs")


def _deck_stem(config) -> str:
    return Path(config.root).stem


def _load_summary(summary_dir: str, name: str, key: str) -> tuple[np.ndarray, np.ndarray]:
    years = np.load(f"{summary_dir}/{name}/YEARS.npy")
    values = np.load(f"{summary_dir}/{name}/{key}.npy")
    return years, values


def _property_bar_chart_data(config: CLRMConfig) -> tuple[list[str], list[dict[str, np.ndarray]], dict[str, float]]:
    """Prior samples come from each realization's persisted
    ``sampled_parameters/{param}.npy`` (see ``Study.create``); posterior
    samples per stage come from ``stage_N/posterior/{param}_{c}.npy`` (same
    convention ``_permx_progress`` uses in the SPE10 script, just for
    scalars instead of a full field)."""

    prior = config.prior
    stem = _deck_stem(prior)
    case_numbers = list(range(1, prior.ne + 1))
    param_keys = [p.lstrip("$") for p in PARAM_NAMES]

    prior_values = {
        p: np.array([
            np.load(f"{config.output_dir}/stage_0/BASE_{prior.name}/{stem}_{c}/sampled_parameters/{p}.npy")[0]
            for c in case_numbers
        ])
        for p in param_keys
    }

    stage_values = [prior_values]
    labels = ["Prior"]
    for stage_idx in range(len(config.stages)):
        stage_values.append({
            p: np.array([np.load(f"{config.output_dir}/stage_{stage_idx}/posterior/{p}_{c}.npy")[0] for c in case_numbers])
            for p in param_keys
        })
        labels.append(f"Stage {stage_idx + 1}")

    truth_dist = {p.name.lstrip("$"): p.distribution["parameters"]["value"] for p in config.truth.parameters}

    return labels, stage_values, truth_dist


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

    last_stage = len(config.stages) - 1
    truth_dir = f"{config.output_dir}/stage_{last_stage}/truth/results/summary"
    truth_data = {key: _load_summary(truth_dir, truth_name, key) for key in keys}

    return stage_data, truth_data, labels


def _prior_vs_final_fan_chart_data(config: CLRMConfig, keys: list[str]) -> tuple[list[str], list[dict], list[dict]]:
    """Unlike ``_fan_chart_data`` (which reuses the *final* stage's truth
    run as the comparison line for every column), this pulls each of the
    two columns' *own* truth run -- stage 0's ensemble+truth were both
    simulated under the control vector optimized against the (uninformed)
    prior alone; the last stage's under the final, fully-decided control
    vector -- so this is the "value of closing the loop" comparison at the
    per-well production level, not just the summary NPV number
    ``_print_open_vs_closed_loop_npv`` reports."""

    prior = config.prior
    stem = _deck_stem(prior)
    case_numbers = list(range(1, prior.ne + 1))
    truth_name = f"{_deck_stem(config.truth)}_{config.truth_case_number}"

    def _load(stage_idx: int) -> tuple[dict, dict]:
        truth_dir = f"{config.output_dir}/stage_{stage_idx}/truth/results/summary"
        ens_dir = f"{config.output_dir}/stage_{stage_idx}/ensemble/results/summary"
        truth_years, _ = _load_summary(truth_dir, truth_name, keys[0])

        ens = {}
        for key in keys:
            ens_values = []
            for c in case_numbers:
                real_years, real_values = _load_summary(ens_dir, f"{stem}_{c}", key)
                ens_values.append(resample(truth_years, real_years, real_values))
            ens[key] = (truth_years, np.array(ens_values))

        truth = {key: _load_summary(truth_dir, truth_name, key) for key in keys}
        return ens, truth

    last_stage = len(config.stages) - 1
    prior_ens, prior_truth = _load(0)
    final_ens, final_truth = _load(last_stage)

    labels = ["Optimized Prior", f"Optimized Stage {last_stage + 1}"]
    return labels, [prior_ens, final_ens], [prior_truth, final_truth]


def _simulate_prior_baseline(config: CLRMConfig, simulator_path: str) -> str:
    """Same idea as SPE10's script: simulate the original (pre-ES-MDA)
    prior ensemble at default controls -- the "if we'd done nothing yet"
    baseline, not part of `clrm.run`'s own saved output."""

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


_CONTROL_NAME_RE = re.compile(r"^\$(PRODRATE|INJRATE)(\d+)$")
_WELL_NAME = {"PRODRATE": "PROD", "INJRATE": "INJ"}


def _control_schedule_data(config: CLRMConfig) -> tuple[list[str], list[float], list[dict[str, np.ndarray]], dict[str, np.ndarray]]:
    """Parse SPE1_CLRM's `$PRODRATE{stage}`/`$INJRATE{stage}` control
    naming convention (unlike SPE10's `$PRODnBHP{stage}`/`$INJnBHP{stage}`,
    there's only one producer and one injector, so no well-index group)."""

    with open(f"{config.output_dir}/clrm_result.json") as f:
        result = json.load(f)

    control_names = [c.name for c in config.prior.controls]
    matches = [_CONTROL_NAME_RE.match(n) for n in control_names]
    if any(m is None for m in matches):
        raise ValueError(f"Control name(s) don't match the expected $PRODRATE{{stage}}/$INJRATE{{stage}} pattern: {control_names}")

    wells = sorted({_WELL_NAME[m.group(1)] for m in matches})
    n_stages = len(config.stages)

    def to_per_well(x: list[float]) -> dict[str, np.ndarray]:
        per_well = {w: np.zeros(n_stages) for w in wells}
        for m, v in zip(matches, x):
            per_well[_WELL_NAME[m.group(1)]][int(m.group(2)) - 1] = v
        return per_well

    plans = [to_per_well(s["x_best"]) for s in result["stages"]]
    applied = to_per_well(result["applied_controls"])
    boundaries = [s.checkpoint_years for s in config.stages]
    return wells, boundaries, plans, applied


_NPV_KEYS = ["YEARS", "FOPR", "FWPR", "FGPR", "FGIR", "FWIR"]


def _summary_paths(summary_dir: str, names: list[str]) -> dict[str, dict[str, str]]:
    paths: dict[str, dict[str, str]] = {}
    for name in names:
        paths[name] = {}
        for key in _NPV_KEYS:
            p = f"{summary_dir}/{name}/{key}.npy"
            if os.path.isfile(p):
                paths[name][key] = p
    return paths


def _npv_trajectory_data(config: CLRMConfig) -> tuple[list[tuple[np.ndarray, np.ndarray]], tuple[np.ndarray, np.ndarray]]:
    """Per-stage ensemble *cumulative* NPV-over-time -- ``calculate_npv``
    itself returns per-report-period discounted cashflow increments (not a
    running total), so it's cumsum'd here along the time axis; this is the
    same convention ``objective_value`` uses to turn those increments into
    "the" NPV (its final entry equals the last cumsum value)."""

    prior = config.prior
    stem = _deck_stem(prior)
    names = [f"{stem}_{c}" for c in range(1, prior.ne + 1)]
    truth_name = f"{_deck_stem(config.truth)}_{config.truth_case_number}"

    unit = get_unit(f"{config.output_dir}/stage_0/BASE_{prior.name}/{names[0]}/{names[0]}.DATA")

    stage_data = []
    for stage_idx in range(len(config.stages)):
        ens_dir = f"{config.output_dir}/stage_{stage_idx}/ensemble/results/summary"
        ens_paths = _summary_paths(ens_dir, names)
        npv = calculate_npv(ens_paths, [True] * len(names), unit)  # (tN, Ne)
        years = npv_reference_years(ens_paths)
        stage_data.append((years, np.cumsum(npv, axis=0).T))  # -> (Ne, tN)

    last_stage = len(config.stages) - 1
    truth_dir = f"{config.output_dir}/stage_{last_stage}/truth/results/summary"
    truth_paths = _summary_paths(truth_dir, [truth_name])
    truth_npv = calculate_npv(truth_paths, [True], unit)  # (tN, 1)
    truth_years = npv_reference_years(truth_paths)

    return stage_data, (truth_years, np.cumsum(truth_npv[:, 0]))


def _prior_vs_final_npv_data(config: CLRMConfig) -> tuple[list[str], list[tuple], list[tuple]]:
    """Same "each column gets its own truth run" idea as
    ``_prior_vs_final_fan_chart_data``, for cumulative NPV instead of raw
    production."""

    prior = config.prior
    stem = _deck_stem(prior)
    names = [f"{stem}_{c}" for c in range(1, prior.ne + 1)]
    truth_name = f"{_deck_stem(config.truth)}_{config.truth_case_number}"
    unit = get_unit(f"{config.output_dir}/stage_0/BASE_{prior.name}/{names[0]}/{names[0]}.DATA")

    def _load(stage_idx: int) -> tuple[tuple, tuple]:
        ens_dir = f"{config.output_dir}/stage_{stage_idx}/ensemble/results/summary"
        ens_paths = _summary_paths(ens_dir, names)
        npv = calculate_npv(ens_paths, [True] * len(names), unit)  # (tN, Ne)
        years = npv_reference_years(ens_paths)
        ens_traj = (years, np.cumsum(npv, axis=0).T)  # -> (Ne, tN)

        truth_dir = f"{config.output_dir}/stage_{stage_idx}/truth/results/summary"
        truth_paths = _summary_paths(truth_dir, [truth_name])
        truth_npv = calculate_npv(truth_paths, [True], unit)  # (tN, 1)
        truth_years = npv_reference_years(truth_paths)
        truth_traj = (truth_years, np.cumsum(truth_npv[:, 0]))
        return ens_traj, truth_traj

    last_stage = len(config.stages) - 1
    prior_ens, prior_truth = _load(0)
    final_ens, final_truth = _load(last_stage)

    labels = ["Optimized Prior", f"Optimized Stage {last_stage + 1}"]
    return labels, [prior_ens, final_ens], [prior_truth, final_truth]


def _optimizer_trace_data(config: CLRMConfig, key: str) -> tuple[list[str], list[list[float]]]:
    with open(f"{config.output_dir}/clrm_result.json") as f:
        result = json.load(f)

    labels = [f"Stage {s['stage'] + 1}" for s in result["stages"]]
    traces = [s.get("optimizer_history", {}).get(key, []) for s in result["stages"]]
    return labels, traces


def _print_termination_status(config: CLRMConfig) -> None:
    """A short ``objective_vs_iteration`` trace doesn't necessarily mean the
    optimizer was starved of budget -- see ``OptimizerResult.termination_status``.
    Prints each stage's real evaluation count vs. its recorded-trace length
    and why DFTR actually stopped."""

    with open(f"{config.output_dir}/clrm_result.json") as f:
        result = json.load(f)

    print("Optimizer termination per stage:")
    for s in result["stages"]:
        n_recorded = len(s.get("optimizer_history", {}).get("f", []))
        status = s.get("termination_status", "") or "(not recorded)"
        print(f"  Stage {s['stage'] + 1}: {s['n_evaluations']} simulator evaluations, {n_recorded} recorded iterations -- {status}")


def _print_open_vs_closed_loop_npv(config: CLRMConfig) -> None:
    """The value-of-closing-the-loop comparison: stage 0 optimizes *all*
    controls jointly (nothing frozen yet), against the current, uninformed
    prior -- so its ``truth_objective_so_far`` is exactly "optimize once
    against prior belief only, commit that whole-horizon plan, apply it to
    the real reservoir" (an open-loop baseline), directly comparable to
    ``final_truth_objective`` (the actual closed-loop CLRM result: same
    truth model, but controls progressively re-optimized against each
    stage's history-matched ensemble)."""

    with open(f"{config.output_dir}/clrm_result.json") as f:
        result = json.load(f)

    open_loop = result["stages"][0]["truth_objective_so_far"]
    closed_loop = result["final_truth_objective"]
    gain = closed_loop - open_loop
    print(
        f"Open-loop (prior-optimized only) NPV on truth: {open_loop:.4e}\n"
        f"Closed-loop (CLRM, final) NPV on truth:         {closed_loop:.4e}\n"
        f"Value of closing the loop:                      {gain:+.4e} ({100 * gain / abs(open_loop):+.2f}%)"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("simulator", nargs="?", default="/usr/bin/flow")
    args = parser.parse_args()

    config = CLRMConfig.from_json(CONFIG_PATH)
    os.makedirs(FIGS_DIR, exist_ok=True)

    wells, boundaries, plans, applied = _control_schedule_data(config)
    plot_control_schedule(
        well_names=wells,
        stage_boundaries=boundaries,
        plans=plans,
        applied=applied,
        out_path=os.path.join(FIGS_DIR, "control_schedule.png"),
    )
    print(f"Wrote {FIGS_DIR}/control_schedule.png")

    prop_labels, prop_values, prop_truth = _property_bar_chart_data(config)
    plot_property_bar_chart(
        param_names=[p.lstrip("$") for p in PARAM_NAMES],
        stage_labels=prop_labels,
        stage_values=prop_values,
        truth_values=prop_truth,
        out_path=os.path.join(FIGS_DIR, "property_bar_chart.png"),
    )
    print(f"Wrote {FIGS_DIR}/property_bar_chart.png")

    baseline_simfolder = _simulate_prior_baseline(config, args.simulator)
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

    cmp_labels, cmp_ens, cmp_truth = _prior_vs_final_fan_chart_data(config, PER_WELL_FAN_KEYS)
    plot_production_fan_charts(
        keys=PER_WELL_FAN_KEYS,
        stage_labels=cmp_labels,
        stage_data=cmp_ens,
        truth_data=cmp_truth,
        out_path=os.path.join(FIGS_DIR, "production_fan_charts_prior_vs_final.png"),
        title="Optimized-prior vs. optimized-final-stage: production per well",
    )
    print(f"Wrote {FIGS_DIR}/production_fan_charts_prior_vs_final.png")

    npv_stage_data, npv_truth_data = _npv_trajectory_data(config)
    plot_npv_trajectory(
        stage_labels=[f"Stage {i + 1}" for i in range(len(config.stages))],
        stage_data=npv_stage_data,
        truth_data=npv_truth_data,
        out_path=os.path.join(FIGS_DIR, "npv_trajectory.png"),
    )
    print(f"Wrote {FIGS_DIR}/npv_trajectory.png")

    npv_cmp_labels, npv_cmp_ens, npv_cmp_truth = _prior_vs_final_npv_data(config)
    plot_npv_trajectory(
        stage_labels=npv_cmp_labels,
        stage_data=npv_cmp_ens,
        truth_data=npv_cmp_truth,
        out_path=os.path.join(FIGS_DIR, "npv_trajectory_prior_vs_final.png"),
        title="Optimized-prior vs. optimized-final-stage: NPV trajectory",
    )
    print(f"Wrote {FIGS_DIR}/npv_trajectory_prior_vs_final.png")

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

    _print_termination_status(config)
    _print_open_vs_closed_loop_npv(config)


if __name__ == "__main__":
    main()
