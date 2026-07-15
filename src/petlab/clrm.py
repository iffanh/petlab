"""The closed-loop (optimize -> apply to truth -> history-match -> repeat)
receding-horizon driver -- the actual CLRM/MPC feature this package exists
for (thesis Ch. 7).

Per stage:

1. **Optimize** the *remaining* horizon's controls (DFTR by default) against
   the current ensemble, freeze this stage's slice of the result.
2. **Apply to truth**: run those controls (frozen so far + best-guess for
   the rest) on the held-out truth realization.
3. **Truncate & history-match**: truncate the truth's production data to
   this stage's checkpoint, then run ES-MDA (PLSR-reduced --
   ``historymatch.esmda.update_plsr``) on the ensemble's uncertain
   parameters against it.
4. **Regenerate** the ensemble's decks with the posterior parameter values
   (``IncrementalValue``, reading the ``.npy`` files this step writes)
   instead of however they were sampled originally, becoming the "current
   ensemble" for the next stage.

``config.updated_parameters`` names one or more ``ParameterSpec``s to run
ES-MDA on. Each one's *sampled value* (recorded by ``ensemble.create`` in
``Study.sampled_parameters``, whether it's a single scalar -- e.g. SPE1's
``$PERMX1``/``$POROSITY`` -- or a full field -- e.g. Egg's ``$PERMFILE``) is
used directly; there's no need to re-extract anything from simulator output,
since the deck's input values don't change during simulation. Anything
named "PERM" is log-transformed before the update and exponentiated back
after, matching the convention used everywhere else in this repo.

Re-simulation strategy: every stage reruns every realization (ensemble and
truth) from t=0 with the full control history so far, rather than an
Eclipse-RESTART warm start -- simpler and robust; see ``docs/CLRM.md``.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field, replace as dc_replace
from pathlib import Path

import numpy as np

from petlab import ensemble, objective, optimization
from petlab.config import CLRMConfig, EnsembleConfig, ParameterSpec
from petlab.historymatch.esmda import update_plsr
from petlab.io import resample, save_to_json


@dataclass
class StageDiagnostics:
    stage: int
    checkpoint_years: float
    x_best: list[float]
    predicted_objective: float
    truth_objective_so_far: float
    parameter_rmse_before: dict[str, float]
    parameter_rmse_after: dict[str, float]
    n_evaluations: int


@dataclass
class CLRMResult:
    name: str
    output_dir: str
    stages: list[StageDiagnostics] = field(default_factory=list)
    final_truth_objective: float | None = None
    applied_controls: list[float] = field(default_factory=list)


def _expand(x_free: np.ndarray, free_indices: list[int], frozen: dict[int, float], n_controls: int) -> np.ndarray:
    full = np.empty(n_controls)
    for i, v in frozen.items():
        full[i] = v
    for pos, i in enumerate(free_indices):
        full[i] = x_free[pos]
    return full


def _make_stage_evaluator(config: EnsembleConfig, study: ensemble.Study, simulator_path: str, simfolder_path: str, free_indices: list[int], frozen: dict[int, float]):
    n_controls = len(config.controls)
    cache: dict[tuple, objective.EvaluationResult] = {}

    def cached(x_free) -> objective.EvaluationResult:
        key = tuple(float(v) for v in x_free)
        if key not in cache:
            full_x = _expand(np.array(key), free_indices, frozen, n_controls)
            cache[key] = objective.evaluate(full_x, config, study, simulator_path, simfolder_path)
        return cache[key]

    n_eq, n_ineq = objective.count_constraints(config)
    cf = lambda x: cached(x).objective
    eqs = [(lambda x, i=i: cached(x).equalities[i]) for i in range(n_eq)]
    ineqs = [(lambda x, i=i: cached(x).inequalities[i]) for i in range(n_ineq)]
    return cf, eqs, ineqs


def _is_log_transformed(param_name: str) -> bool:
    """Matches the convention used everywhere else in this repo
    (``hm_ensemble.get_static3d``'s ``if 'PERM' in model``): permeability-like
    parameters are updated in log space, everything else in linear space."""
    return "PERM" in param_name.upper()


def _updated_parameter_matrix(study: ensemble.Study, param_names: list[str]) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Build the (Ne, Nc_total) ES-MDA parameter matrix by horizontally
    concatenating each named parameter's *sampled* value (as recorded by
    ``ensemble.create``, not re-extracted from simulator output) across
    realizations. Each parameter may be a scalar (one column) or a full
    field (many columns). Returns the matrix and, per parameter, the
    ``(start, stop)`` column range it occupies -- needed to split the
    posterior back apart afterwards."""

    names = list(study.sampled_parameters.keys())
    columns = []
    ranges = []
    offset = 0
    for p in param_names:
        values = np.array([np.atleast_1d(study.sampled_parameters[n][p]) for n in names], dtype=float)
        if _is_log_transformed(p):
            values = np.log(values)
        columns.append(values)
        ranges.append((offset, offset + values.shape[1]))
        offset += values.shape[1]

    return np.concatenate(columns, axis=1), ranges


def _save_posterior(m_post: np.ndarray, ranges: list[tuple[int, int]], param_names: list[str], case_numbers: list[int], posterior_dir: str) -> dict[str, str]:
    """Split ``m_post`` back into one block per parameter, undo the
    log-transform where it was applied, and save one ``.npy`` per
    (parameter, realization). Returns ``{param_name: npy_prefix}`` --
    ``f"{prefix}{case_number}.npy"`` is where that realization's posterior
    value for that parameter lives."""

    Path(posterior_dir).mkdir(parents=True, exist_ok=True)
    prefixes = {}
    for p, (lo, hi) in zip(param_names, ranges):
        block = m_post[:, lo:hi]
        if _is_log_transformed(p):
            block = np.exp(block)
        prefix = os.path.join(posterior_dir, f"{p.lstrip('$')}_")
        for row, case_number in zip(block, case_numbers):
            np.save(f"{prefix}{case_number}.npy", row)
        prefixes[p] = prefix

    return prefixes


def _parameter_rmse(matrix: np.ndarray, ranges: list[tuple[int, int]], param_names: list[str], truth_row: np.ndarray) -> dict[str, float]:
    """Per-parameter RMSE between the ensemble mean and the (known, since
    this is a synthetic-truth experiment) truth value -- a diagnostic only,
    not something a real deployment could compute against a real reservoir."""

    ensemble_mean = np.mean(matrix, axis=0)
    return {
        p: float(np.sqrt(np.mean((ensemble_mean[lo:hi] - truth_row[lo:hi]) ** 2)))
        for p, (lo, hi) in zip(param_names, ranges)
    }


def _with_posterior_parameters(config: EnsembleConfig, param_names: list[str], prefixes: dict[str, str]) -> EnsembleConfig:
    """Return a copy of ``config`` whose named parameters now read the
    ES-MDA posterior ``.npy`` files instead of however they were sampled for
    this generation (``SingleValue``, ``IncrementalArray``, ...)."""

    new_params = []
    for p in config.parameters:
        if p.name in prefixes:
            new_params.append(ParameterSpec(name=p.name, type="IncrementalValue", distribution={"parameters": {"prefix": prefixes[p.name], "suffix": ".npy"}}))
        else:
            new_params.append(p)
    return dc_replace(config, parameters=new_params)


def _truncate_and_build_hm_data(prior_study: ensemble.Study, truth_study: ensemble.Study, checkpoint_years: float) -> tuple[np.ndarray, np.ndarray]:
    """Truncate the truth model's production data to ``checkpoint_years``
    and resample every prior-ensemble member's own production data onto
    that same truncated time axis. Returns ``(sim_array, hist_vector)``."""

    truth_name = next(iter(truth_study.summary))
    truth_years = np.load(truth_study.summary[truth_name]["YEARS"])
    mask = truth_years <= checkpoint_years + 1e-9
    truncated_years = truth_years[mask]

    match_keys = sorted(k for k in truth_study.summary[truth_name] if k != "YEARS")

    hist_vector: list[float] = []
    sim_columns = []
    for key in match_keys:
        hist_vector.extend(np.load(truth_study.summary[truth_name][key])[mask])

        column = []
        for real_name in prior_study.summary:
            real_years = np.load(prior_study.summary[real_name]["YEARS"])
            real_values = np.load(prior_study.summary[real_name][key])
            column.append(resample(truncated_years, real_years, real_values))
        sim_columns.append(np.array(column))  # (Ne, len(truncated_years))

    sim_array = np.concatenate(sim_columns, axis=1)  # (Ne, n_keys * len(truncated_years))
    return sim_array, np.array(hist_vector)


def run(config: CLRMConfig, simulator_path: str) -> CLRMResult:
    """Run the full closed-loop schedule described by ``config``."""

    Path(config.output_dir).mkdir(parents=True, exist_ok=True)
    result = CLRMResult(name=config.name, output_dir=config.output_dir)

    prior_config = config.prior
    truth_config = config.truth

    # Each generation's base decks get their own directory: `ensemble.create`
    # writes to `{storage_dir}/BASE_{config.name}/...`, and `config.name`
    # doesn't change between generations (only `parameters` does, via
    # `_with_posterior_parameters`), so reusing one `storage_dir` across
    # stages would silently alias stage N's file *paths* onto stage N+1's
    # (different-content) decks -- and `ensemble.simulate`'s cache is keyed
    # on those paths, not file content, so it would then return stale
    # results from an earlier generation.
    prior_study = ensemble.create(prior_config, storage_dir=os.path.join(config.output_dir, "stage_0"))
    truth_study = ensemble.create(truth_config, storage_dir=os.path.join(config.output_dir, "truth"), case_numbers=[config.truth_case_number])

    n_controls = len(prior_config.controls)
    frozen: dict[int, float] = {}

    for stage_idx, stage in enumerate(config.stages):
        free_indices = [i for i in range(n_controls) if i not in frozen]

        controls = prior_config.controls
        x0 = [controls[i].default for i in free_indices]
        lb = [controls[i].lb for i in free_indices]
        ub = [controls[i].ub for i in free_indices]

        simfolder = os.path.join(config.output_dir, f"stage_{stage_idx}", "ensemble")
        cf, eqs, ineqs = _make_stage_evaluator(prior_config, prior_study, simulator_path, simfolder, free_indices, frozen)

        opt_result = optimization.optimize(cf, eqs, ineqs, x0, lb, ub, prior_config.optimization)
        full_best_x = _expand(np.array(opt_result.x_best), free_indices, frozen, n_controls)

        # Make sure the study's recorded simulation/extraction matches the
        # reported best point exactly (the optimizer's last function call
        # isn't always at its own best point).
        eval_at_best = objective.evaluate(full_best_x, prior_config, prior_study, simulator_path, simfolder)

        # Freeze this stage's own slice of the decision for good; future
        # stages will only re-optimize what's left.
        for i in stage.control_indices:
            frozen[i] = float(full_best_x[i])

        # Apply the (frozen-so-far + best-guessed-future) control to the
        # truth model and truncate its production data to this checkpoint.
        truth_simfolder = os.path.join(config.output_dir, f"stage_{stage_idx}", "truth")
        truth_eval = objective.evaluate(full_best_x, truth_config, truth_study, simulator_path, truth_simfolder)

        m_prior, ranges = _updated_parameter_matrix(prior_study, config.updated_parameters)
        truth_row, _ = _updated_parameter_matrix(truth_study, config.updated_parameters)
        truth_row = truth_row[0]
        rmse_before = _parameter_rmse(m_prior, ranges, config.updated_parameters, truth_row)

        sim_array, hist_vector = _truncate_and_build_hm_data(prior_study, truth_study, stage.checkpoint_years)
        m_post = update_plsr(m_prior, sim_array, hist_vector, ncomponent=prior_config.historymatching.ncomponent, alpha=1.0)
        rmse_after = _parameter_rmse(m_post, ranges, config.updated_parameters, truth_row)

        posterior_dir = os.path.join(config.output_dir, f"stage_{stage_idx}", "posterior")
        prefixes = _save_posterior(m_post, ranges, config.updated_parameters, prior_study.case_numbers, posterior_dir)

        result.stages.append(
            StageDiagnostics(
                stage=stage_idx,
                checkpoint_years=stage.checkpoint_years,
                x_best=list(full_best_x),
                predicted_objective=-eval_at_best.objective,
                truth_objective_so_far=-truth_eval.objective,
                parameter_rmse_before=rmse_before,
                parameter_rmse_after=rmse_after,
                n_evaluations=opt_result.n_evaluations,
            )
        )

        # Next stage's ensemble: same wells/schedule, posterior parameters,
        # written to its own stage_{n+1} directory (see the comment above
        # the first `ensemble.create` call for why that matters).
        next_config = _with_posterior_parameters(prior_config, config.updated_parameters, prefixes)
        next_storage_dir = os.path.join(config.output_dir, f"stage_{stage_idx + 1}")
        prior_study = ensemble.create(next_config, storage_dir=next_storage_dir, case_numbers=prior_study.case_numbers)
        prior_config = next_config

    result.applied_controls = [frozen[i] for i in range(n_controls)]
    final_simfolder = os.path.join(config.output_dir, "final", "truth")
    final_truth_eval = objective.evaluate(np.array(result.applied_controls), config.truth, truth_study, simulator_path, final_simfolder)
    result.final_truth_objective = -final_truth_eval.objective

    save_to_json(os.path.join(config.output_dir, "clrm_result.json"), {
        "name": result.name,
        "final_truth_objective": result.final_truth_objective,
        "applied_controls": result.applied_controls,
        "stages": [asdict(s) for s in result.stages],
    })

    return result
