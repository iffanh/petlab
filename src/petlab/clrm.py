"""The closed-loop (optimize -> apply to truth -> history-match -> repeat)
receding-horizon driver -- the actual CLRM/MPC feature this package exists
for (thesis Ch. 7).

Per stage:

1. **Optimize** the *remaining* horizon's controls (DFTR by default) against
   the current ensemble, freeze this stage's slice of the result.
2. **Apply to truth**: run those controls (frozen so far + best-guess for
   the rest) on the held-out truth realization.
3. **Truncate & history-match**: truncate the truth's production data to
   this stage's checkpoint (cumulative from t=0, not just this stage's new
   increment -- each stage re-conditions the *already-updated* ensemble on
   the *full* history to date, by design), then run ES-MDA on the
   ensemble's uncertain parameters against it -- PLSR-reduced
   (``historymatch.esmda.update_plsr_schedule``) by default, or a direct
   local-analysis update (``update_local_analysis_schedule``, where each
   cell is conditioned only on the production data from wells within
   ``HistoryMatchConfig.localization_radius`` of it, well/cell locations
   parsed from the deck via ``petlab.geometry``) if that radius is set --
   PLSR and localization are two different standard regularizers for the
   same ``Ne << Nc`` problem, not normally combined. ``HistoryMatchConfig.inflation_decay``
   lets later stages inflate less, since they start from a more-informed
   ensemble than stage 0 did.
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

from petlab import ensemble, geometry, objective, optimization
from petlab.config import CLRMConfig, EnsembleConfig, ParameterSpec
from petlab.historymatch.data import build_parameter_matrix, save_parameter_blocks
from petlab.historymatch.esmda import update_local_analysis_schedule, update_plsr_schedule
from petlab.io import read_json, resample, save_to_json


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
    optimizer_history: dict[str, list] = field(default_factory=dict)
    """Whatever the optimizer backend's ``OptimizerResult.history`` recorded
    per evaluation (DFTR: ``f`` (objective), ``x`` (control vector),
    ``vartheta`` (the trust-region-filter method's aggregate feasibility/
    constraint-violation measure -- not the same as per-constraint values;
    with no equality/inequality constraints configured, as in the shipped
    Egg/SPE1/SPE10 demos, this is a filter-method internal, not "the"
    constraint value), ``iteration_type``) -- saved for exactly one reason:
    plotting objective/constraint-vs-iteration, which needs the *trace*
    across evaluations, not just the final best point ``x_best`` already
    captures."""
    localization_radius: float | None = None
    """The localization radius actually used for this stage's assimilation
    -- recorded per stage because ``HistoryMatchConfig.localization_radius``
    may be a schedule that widens as the run progresses. ``None`` when
    localization is off (the PLSR path)."""
    termination_status: str = ""
    """See ``OptimizerResult.termination_status``. A short trace (few
    entries in ``optimizer_history``) despite a much larger ``n_evaluations``
    usually means this is ``"Infeasible stationary point (restoration
    failed)"`` -- DFTR gave up navigating a hard constraint, not "ran out of
    budget" (``"Budget exceeded"``/``"Maximum iterations"`` would say so
    explicitly)."""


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


def _parameter_rmse(matrix: np.ndarray, ranges: list[tuple[int, int]], param_names: list[str], truth_row: np.ndarray) -> dict[str, float]:
    """Per-parameter RMSE between the ensemble mean and the (known, since
    this is a synthetic-truth experiment) truth value -- a diagnostic only,
    not something a real deployment could compute against a real reservoir."""

    ensemble_mean = np.mean(matrix, axis=0)
    return {
        p: float(np.sqrt(np.mean((ensemble_mean[lo:hi] - truth_row[lo:hi]) ** 2)))
        for p, (lo, hi) in zip(param_names, ranges)
    }


def _print_stage_progress(s: StageDiagnostics) -> None:
    """Print this stage's diagnostics as soon as it finishes, not just in a
    final summary loop once every stage is done (``cli.py``'s ``cmd_clrm``
    does that too, for a compact end-of-run recap) -- lets anyone tailing a
    long-running CLRM's stdout (e.g. a background job) see per-stage
    progress and termination_status as it happens, since a full run across
    several stages can take well over an hour."""

    rmse = ", ".join(
        f"{name}: {s.parameter_rmse_before[name]:.3g} -> {s.parameter_rmse_after[name]:.3g}"
        for name in s.parameter_rmse_before
    )
    radius = f" radius={s.localization_radius:g}" if s.localization_radius is not None else ""
    print(
        f"[stage {s.stage}, t<={s.checkpoint_years:.2f}y] predicted={s.predicted_objective:.4g} "
        f"truth_so_far={s.truth_objective_so_far:.4g} n_evaluations={s.n_evaluations} "
        f"termination={s.termination_status or '(n/a)'}{radius} RMSE: {rmse}",
        flush=True,
    )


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


def _observation_times(truncated_years: np.ndarray, max_times: int | None) -> np.ndarray:
    """Which of this stage's timesteps to actually assimilate: all of them
    by default, or ``max_times`` evenly spaced and anchored at the *last*
    one (see ``HistoryMatchConfig.max_observation_times``). Anchoring at the
    end keeps the most recent data -- the part the next stage's controls
    have to react to -- rather than whatever happens to land on a stride."""

    if max_times is None or truncated_years.size <= max_times:
        return np.arange(truncated_years.size)
    return np.unique(np.linspace(0, truncated_years.size - 1, max_times).round().astype(int))


def _truncate_and_build_hm_data(prior_study: ensemble.Study, truth_study: ensemble.Study, checkpoint_years: float, objectives: dict[str, str], max_observation_times: int | None = None) -> tuple[np.ndarray, np.ndarray, list[str | None]]:
    """Truncate the truth model's production data to ``checkpoint_years``
    and resample every prior-ensemble member's own production data onto
    that same truncated time axis. Returns ``(sim_array, hist_vector,
    obs_well_names)`` -- ``obs_well_names`` names, per *column* of
    ``sim_array``/``hist_vector``, which well that observation belongs to
    (parsed off the summary key, e.g. ``"WOPR:PROD1"`` -> ``"PROD1"``), or
    ``None`` for a field-aggregate key with no single well (e.g.
    ``"FOPR"``) -- only used for distance-based covariance localization
    (``HistoryMatchConfig.localization_radius``); ignored otherwise.

    ``objectives`` is ``HistoryMatchConfig.objectives``, and selects *which*
    summary vectors are assimilated. Only its keys matter here (its values
    are paths, a leftover of the standalone ``hm_ensemble.py`` CLI, which
    read the truth data from disk rather than from a truth study in the
    same process). An empty ``objectives`` falls back to every extracted
    summary vector.

    Honouring it matters for more than tidiness: ``vectors.summary``
    deliberately extracts more than is history-matched against (the extra
    vectors drive NPV and the diagnostic plots), and the field-level
    aggregates among them -- ``FOPR``, ``FWPT``, ... -- belong to no
    well, so distance localization cannot place them and would have to
    feed them to *every* cell. On the SPE10 CLRM case that was 54 of 100
    surviving observations, which by itself kept each cell's local solve
    far larger than a 16-member ensemble can support.
    """

    truth_name = next(iter(truth_study.summary))
    truth_years = np.load(truth_study.summary[truth_name]["YEARS"])
    mask = truth_years <= checkpoint_years + 1e-9
    truncated_years = truth_years[mask][_observation_times(truth_years[mask], max_observation_times)]

    available = {k for k in truth_study.summary[truth_name] if k != "YEARS"}
    match_keys = sorted(available & set(objectives)) if objectives else sorted(available)

    hist_vector: list[float] = []
    sim_columns = []
    obs_well_names: list[str | None] = []
    for key in match_keys:
        # the truth is sampled on `truncated_years` the same way the
        # ensemble is, so a thinned time axis stays aligned between them
        hist_vector.extend(resample(truncated_years, truth_years, np.load(truth_study.summary[truth_name][key])))
        well = key.split(":")[1] if ":" in key else None
        obs_well_names.extend([well] * len(truncated_years))

        column = []
        for real_name in prior_study.summary:
            real_years = np.load(prior_study.summary[real_name]["YEARS"])
            real_values = np.load(prior_study.summary[real_name][key])
            column.append(resample(truncated_years, real_years, real_values))
        sim_columns.append(np.array(column))  # (Ne, len(truncated_years))

    sim_array = np.concatenate(sim_columns, axis=1)  # (Ne, n_keys * len(truncated_years))
    return sim_array, np.array(hist_vector), obs_well_names


def _stage_rng(seed: int | None, stage_idx: int) -> np.random.Generator:
    """This stage's generator for ES-MDA's observation perturbation.

    Derived from ``(seed, stage_idx)`` rather than drawn sequentially from a
    single generator, so that resuming at stage N from a checkpoint gives
    that stage exactly the draws it would have had in an uninterrupted run --
    a sequential generator would instead depend on how many stages happened
    to run in this process. ``seed=None`` means fresh entropy per stage, the
    original (irreproducible) behaviour."""

    if seed is None:
        return np.random.default_rng()
    return np.random.default_rng([seed, stage_idx])


def _stage_localization_radius(radius: float | list[float] | None, stage_idx: int) -> float | None:
    """This stage's localization radius. A list is a per-stage schedule
    (see ``HistoryMatchConfig.localization_radius``); stages past its end
    reuse the last entry, so it may be shorter than the stage count."""

    if isinstance(radius, (list, tuple)):
        return float(radius[min(stage_idx, len(radius) - 1)])
    return radius


def _build_local_analysis_groups(prior_config: EnsembleConfig, param_names: list[str], ranges: list[tuple[int, int]], obs_well_names: list[str | None], radius: float) -> list:
    """Build this stage's local-analysis groups: parses well/cell locations
    directly from the deck (``prior_config.root``), so this works for any
    dataset with a standard Eclipse-style ``WELSPECS`` + ``DX``/``DY``
    grid, not just SPE10. A parameter whose column width doesn't match the
    deck's cell count (i.e. a scalar, not a field) gets no location, and so
    is updated against every observation -- see
    ``geometry.build_local_analysis_groups``'s docstring."""

    deck_path = prior_config.root
    nx, ny, nz = geometry.get_dimens(deck_path)
    cell_xy = geometry.cell_xy_centers(deck_path)
    well_locations = geometry.get_well_locations(deck_path)

    param_locations = {name: (cell_xy if (hi - lo) == nx * ny * nz else None) for name, (lo, hi) in zip(param_names, ranges)}
    obs_locations = [geometry.well_xy(deck_path, w) if w in well_locations else None for w in obs_well_names]

    return geometry.build_local_analysis_groups(param_names, ranges, param_locations, obs_locations, cutoff=radius)


def _checkpoint_path(output_dir: str) -> str:
    return os.path.join(output_dir, "checkpoint.json")


def _save_checkpoint(config: CLRMConfig, stage_idx: int, frozen: dict[int, float], stages: list[StageDiagnostics], prefixes: dict[str, str], case_numbers: list[int], last_best: np.ndarray | None = None) -> None:
    """Record everything needed to restart at ``stage_idx + 1``.

    A CLRM run is hours of simulator time and the stages are strictly
    sequential, so losing the process (a killed terminal, a machine
    reboot) otherwise means starting over. Everything expensive is already
    on disk -- each stage writes its posterior ``.npy`` files, from which
    the next stage's ensemble is rebuilt deterministically -- so the
    checkpoint only has to carry the small bookkeeping that lives in
    memory: which controls have been frozen, the per-stage diagnostics
    collected so far, and where the latest posterior was written.
    """
    save_to_json(_checkpoint_path(config.output_dir), {
        "name": config.name,
        "completed_stage": stage_idx,
        "frozen": {str(k): v for k, v in frozen.items()},
        "stages": [asdict(s) for s in stages],
        "posterior_prefixes": prefixes,
        "case_numbers": list(case_numbers),
        "last_best": None if last_best is None else [float(v) for v in last_best],
    })


def _load_checkpoint(config: CLRMConfig) -> dict | None:
    """The checkpoint for *this* config, or ``None`` if there isn't a
    usable one. A checkpoint written by a differently-named config is
    ignored rather than resumed from -- the output directory would match
    but the ensemble it describes would not."""

    path = _checkpoint_path(config.output_dir)
    if not os.path.exists(path):
        return None
    state = read_json(path)
    if state.get("name") != config.name:
        print(f"ignoring checkpoint in {config.output_dir}: written by {state.get('name')!r}, not {config.name!r}", flush=True)
        return None
    if state["completed_stage"] + 1 >= len(config.stages):
        print(f"checkpoint in {config.output_dir} is already past the last stage -- starting over", flush=True)
        return None
    return state


def run(config: CLRMConfig, simulator_path: str, resume: bool = True) -> CLRMResult:
    """Run the full closed-loop schedule described by ``config``.

    ``resume`` (default) picks up from ``checkpoint.json`` in
    ``config.output_dir`` if one is there, re-running only the stages that
    never finished. Pass ``resume=False`` to ignore it and start from
    stage 0."""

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
    truth_study = ensemble.create(truth_config, storage_dir=os.path.join(config.output_dir, "truth"), case_numbers=[config.truth_case_number])

    n_controls = len(prior_config.controls)
    frozen: dict[int, float] = {}
    last_best: np.ndarray | None = None
    start_stage = 0

    state = _load_checkpoint(config) if resume else None
    if state is None:
        prior_study = ensemble.create(prior_config, storage_dir=os.path.join(config.output_dir, "stage_0"))
    else:
        # Rebuild the ensemble the interrupted run would have gone on to
        # use: the same posterior-backed config it wrote, re-created into
        # the same stage directory (`ensemble.create` is deterministic
        # given those posterior files, so this reproduces it exactly).
        start_stage = state["completed_stage"] + 1
        frozen = {int(k): v for k, v in state["frozen"].items()}
        result.stages = [StageDiagnostics(**s) for s in state["stages"]]
        last_best = np.array(state["last_best"]) if state.get("last_best") is not None else None
        prior_config = _with_posterior_parameters(prior_config, config.updated_parameters, state["posterior_prefixes"])
        prior_study = ensemble.create(prior_config, storage_dir=os.path.join(config.output_dir, f"stage_{start_stage}"), case_numbers=state["case_numbers"])
        print(f"resuming '{config.name}' from stage {start_stage} (stages 0-{start_stage - 1} already done)", flush=True)

    for stage_idx, stage in list(enumerate(config.stages))[start_stage:]:
        free_indices = [i for i in range(n_controls) if i not in frozen]

        controls = prior_config.controls
        # Warm start from the previous stage's solution, not the deck
        # defaults. A receding-horizon controller re-solves a problem it has
        # already largely solved -- the horizon shifted and the model may have
        # moved, but the remaining controls were chosen once already. Cold
        # starting throws that away, and it does so where it hurts most: DFTR
        # spends n+2 evaluations building its interpolation model before it
        # optimizes anything, so a stage with 25 free controls and a budget of
        # 40 has only ~13 evaluations of actual search to rediscover ground it
        # had already covered.
        x0 = [(last_best[i] if last_best is not None else controls[i].default) for i in free_indices]
        lb = [controls[i].lb for i in free_indices]
        ub = [controls[i].ub for i in free_indices]

        simfolder = os.path.join(config.output_dir, f"stage_{stage_idx}", "ensemble")
        cf, eqs, ineqs = _make_stage_evaluator(prior_config, prior_study, simulator_path, simfolder, free_indices, frozen)

        opt_result = optimization.optimize(cf, eqs, ineqs, x0, lb, ub, prior_config.optimization)
        full_best_x = _expand(np.array(opt_result.x_best), free_indices, frozen, n_controls)

        # Make sure the study's recorded simulation/extraction matches the
        # reported best point exactly (the optimizer's last function call
        # isn't always at its own best point).
        #
        # The cache has to be dropped first, or this silently does nothing.
        # `ensemble.simulate` is memoized and returns *paths*, while every
        # evaluation in a stage writes into the same folder -- so if the
        # optimizer already visited `full_best_x`, this call is a cache hit
        # that re-runs nothing, and the following `ensemble.extract` then
        # reads whatever the optimizer's *last* (different) point left on
        # disk. Measured on a perfect-information run, where the ensemble is
        # the truth and prediction must equal realization exactly: the three
        # cases whose deck did not match `x_best` reported NPV gaps of
        # -0.73%, +0.05% and -0.04%, and the one that did match reported
        # 0.00%. That corrupts `predicted_objective`, and more importantly it
        # feeds history matching a `sim_array` simulated at controls the
        # truth was never run at.
        ensemble.simulate.cache_clear()
        eval_at_best = objective.evaluate(full_best_x, prior_config, prior_study, simulator_path, simfolder)
        last_best = full_best_x

        # Freeze this stage's own slice of the decision for good; future
        # stages will only re-optimize what's left.
        for i in stage.control_indices:
            frozen[i] = float(full_best_x[i])

        # Apply the (frozen-so-far + best-guessed-future) control to the
        # truth model and truncate its production data to this checkpoint.
        truth_simfolder = os.path.join(config.output_dir, f"stage_{stage_idx}", "truth")
        truth_eval = objective.evaluate(full_best_x, truth_config, truth_study, simulator_path, truth_simfolder)

        m_prior, ranges = build_parameter_matrix(prior_study, config.updated_parameters)
        truth_row, _ = build_parameter_matrix(truth_study, config.updated_parameters)
        truth_row = truth_row[0]
        rmse_before = _parameter_rmse(m_prior, ranges, config.updated_parameters, truth_row)

        sim_array, hist_vector, obs_well_names = _truncate_and_build_hm_data(
            prior_study, truth_study, stage.checkpoint_years,
            prior_config.historymatching.objectives,
            prior_config.historymatching.max_observation_times,
        )
        stage_inflation = prior_config.historymatching.inflation * (prior_config.historymatching.inflation_decay ** stage_idx)
        radius = _stage_localization_radius(prior_config.historymatching.localization_radius, stage_idx)
        if not prior_config.historymatching.assimilate:
            # control case: re-optimize each stage, but never update the
            # ensemble from the truth (see HistoryMatchConfig.assimilate)
            m_post = m_prior
            radius = None
        elif radius is not None:
            groups = _build_local_analysis_groups(prior_config, config.updated_parameters, ranges, obs_well_names, radius)
            m_post = update_local_analysis_schedule(
                m_prior, sim_array, hist_vector, groups,
                alphas=prior_config.historymatching.alphas,
                inflation=stage_inflation,
                observation_error=prior_config.historymatching.observation_error,
                rng=_stage_rng(prior_config.historymatching.seed, stage_idx),
            )
        else:
            m_post = update_plsr_schedule(
                m_prior, sim_array, hist_vector,
                ncomponent=prior_config.historymatching.ncomponent,
                alphas=prior_config.historymatching.alphas,
                inflation=stage_inflation,
                observation_error=prior_config.historymatching.observation_error,
                rng=_stage_rng(prior_config.historymatching.seed, stage_idx),
            )
        rmse_after = _parameter_rmse(m_post, ranges, config.updated_parameters, truth_row)

        posterior_dir = os.path.join(config.output_dir, f"stage_{stage_idx}", "posterior")
        prefixes = save_parameter_blocks(m_post, ranges, config.updated_parameters, prior_study.case_numbers, posterior_dir)

        stage_diag = StageDiagnostics(
            stage=stage_idx,
            checkpoint_years=stage.checkpoint_years,
            x_best=list(full_best_x),
            predicted_objective=-eval_at_best.objective,
            truth_objective_so_far=-truth_eval.objective,
            parameter_rmse_before=rmse_before,
            parameter_rmse_after=rmse_after,
            n_evaluations=opt_result.n_evaluations,
            optimizer_history=opt_result.history,
            localization_radius=radius,
            termination_status=opt_result.termination_status,
        )
        result.stages.append(stage_diag)
        _print_stage_progress(stage_diag)

        # Next stage's ensemble: same wells/schedule, posterior parameters,
        # written to its own stage_{n+1} directory (see the comment above
        # the first `ensemble.create` call for why that matters).
        next_config = _with_posterior_parameters(prior_config, config.updated_parameters, prefixes)
        next_storage_dir = os.path.join(config.output_dir, f"stage_{stage_idx + 1}")
        prior_study = ensemble.create(next_config, storage_dir=next_storage_dir, case_numbers=prior_study.case_numbers)
        prior_config = next_config

        # Written only now, after the posterior exists on disk and the next
        # ensemble has been built from it, so a checkpoint always describes
        # a stage that fully completed.
        _save_checkpoint(config, stage_idx, frozen, result.stages, prefixes, prior_study.case_numbers, last_best)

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
