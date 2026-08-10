"""End-to-end test of the CLRM stage loop's control flow (optimize -> apply
to truth -> truncate -> history-match -> regenerate), without a real
simulator.

``ensemble.create``/``objective.evaluate``/``optimization.optimize`` are the
only three places :mod:`petlab.clrm` touches a real simulator binary, so
those three are replaced with a small stub "reservoir": permeability drives
a synthetic, deterministic production response
(``rate * mean(permx) / 100``, an analytic stand-in for a real decline
curve -- *not* a physical model). Everything else -- the stage/freeze
bookkeeping, ES-MDA (with PLSR reduction) itself, truncating truth data to
each checkpoint, regenerating decks from a posterior field -- runs for real.
"""

from pathlib import Path

import numpy as np
import pytest

from petlab.io import read_json, save_to_json
from petlab import clrm, ensemble, objective, optimization
from petlab.config import (
    CLRMConfig,
    CLRMStageConfig,
    ControlSpec,
    EnsembleConfig,
    HistoryMatchConfig,
    OptimizationConfig,
    ParameterSpec,
    VectorsConfig,
)

TRUE_PERMX_MEAN = 300.0
PRIOR_PERMX_MEAN = 150.0  # deliberately biased prior, so ES-MDA has something to correct
N_CELLS = 30


def _make_config(name: str, ne: int) -> EnsembleConfig:
    return EnsembleConfig(
        name=name,
        ne=ne,
        root="dummy.DATA",
        parameters=[ParameterSpec(name="$PERMFILE", type="IncrementalArray", distribution={"parameters": {"prefix": "unused_", "suffix": ".INC"}})],
        controls=[ControlSpec(name=f"$C{i}", default=1.0, kind="float", lb=0.0, ub=2.0) for i in range(4)],
        n_parallel=1,
        vectors=VectorsConfig(summary=["FOPR"]),
        historymatching=HistoryMatchConfig(ncomponent=2),
        optimization=OptimizationConfig(optimizer="DFTR", cost_function="NPV", max_iter=1, constraints={}),
    )


def _fake_create(storage_root: Path):
    call_count = {"n": 0}

    def fake_create(config, storage_dir, case_numbers=None):
        call_count["n"] += 1
        case_numbers = list(case_numbers) if case_numbers is not None else list(range(1, config.ne + 1))
        study = ensemble.Study(name=config.name, config=config, case_numbers=case_numbers)

        rng = np.random.default_rng(1000 + call_count["n"])
        permx_param = next(p for p in config.parameters if p.name == "$PERMFILE")

        for case_number in case_numbers:
            name = f"{config.name}_{case_number}"
            study.base_realizations[name] = str(Path(storage_dir) / f"{name}.DATA")

            if permx_param.type == "IncrementalValue":
                # a real ES-MDA posterior, written by clrm.py itself
                p = permx_param.distribution["parameters"]
                permx = np.load(f"{p['prefix']}{case_number}{p['suffix']}")
            elif "truth" in config.name:
                permx = np.full(N_CELLS, TRUE_PERMX_MEAN)
            else:
                permx = np.clip(rng.normal(loc=PRIOR_PERMX_MEAN, scale=20.0, size=N_CELLS), 1.0, None)

            study.sampled_parameters[name] = {"$PERMFILE": permx}

        return study

    return fake_create


def _fake_evaluate(x, config, study, simulator_path, simfolder_path):
    names = list(study.sampled_parameters.keys())
    years = np.array([0.5, 1.0, 1.5, 2.0])

    for name in names:
        mean_permx = float(np.mean(study.sampled_parameters[name]["$PERMFILE"]))
        total_rate = float(np.sum(x))
        fopr = total_rate * mean_permx / 100.0 * years  # a synthetic, monotone-in-time response

        real_dir = Path(simfolder_path) / name
        real_dir.mkdir(parents=True, exist_ok=True)
        years_path, fopr_path = real_dir / "YEARS.npy", real_dir / "FOPR.npy"
        np.save(years_path, years)
        np.save(fopr_path, fopr)
        study.summary[name] = {"YEARS": str(years_path), "FOPR": str(fopr_path)}

    is_success = [True] * len(names)
    total_fopr = np.mean([np.load(study.summary[n]["FOPR"])[-1] for n in names])
    return objective.EvaluationResult(objective=-float(total_fopr), equalities=[], inequalities=[], is_success=is_success, summary=study.summary)


def _fake_optimize(cf, eqs, ineqs, x0, lb, ub, config):
    f = cf(x0)  # exercise the evaluator once, just like a real (trivial) optimizer would
    return optimization.base.OptimizerResult(x_best=list(x0), f_best=f, n_evaluations=1, history={})


def test_clrm_stage_loop_reduces_permx_mismatch(tmp_path, monkeypatch):
    monkeypatch.setattr(ensemble, "create", _fake_create(tmp_path))
    monkeypatch.setattr(objective, "evaluate", _fake_evaluate)
    monkeypatch.setattr(optimization, "optimize", _fake_optimize)

    prior = _make_config("stub_prior", ne=8)
    truth = _make_config("stub_truth", ne=1)

    config = CLRMConfig(
        name="stub_clrm",
        prior=prior,
        truth=truth,
        truth_case_number=100,
        stages=[
            CLRMStageConfig(checkpoint_years=1.0, control_indices=[0, 1]),
            CLRMStageConfig(checkpoint_years=2.0, control_indices=[2, 3]),
        ],
        updated_parameters=["$PERMFILE"],
        output_dir=str(tmp_path / "clrm_out"),
    )

    result = clrm.run(config, simulator_path="stub")

    assert len(result.stages) == 2
    assert len(result.applied_controls) == 4
    assert np.isfinite(result.final_truth_objective)

    for stage in result.stages:
        assert np.isfinite(stage.predicted_objective)
        assert np.isfinite(stage.truth_objective_so_far)
        assert stage.parameter_rmse_before["$PERMFILE"] > 0  # prior is deliberately biased away from truth

    # ES-MDA should have pulled the (biased) prior mean permeability toward
    # the truth's, at least on average across the two stages.
    improved = [s.parameter_rmse_after["$PERMFILE"] < s.parameter_rmse_before["$PERMFILE"] for s in result.stages]
    assert sum(improved) >= 1

    assert Path(config.output_dir, "clrm_result.json").is_file()


def test_stage_localization_radius_schedule_holds_last_entry():
    """A list is a per-stage schedule that may widen as more of the field
    gets swept; stages past its end reuse the last entry, so the list is
    allowed to be shorter than the stage count."""

    schedule = [500.0, 750.0, 1000.0, 1250.0]
    got = [clrm._stage_localization_radius(schedule, i) for i in range(6)]
    assert got == [500.0, 750.0, 1000.0, 1250.0, 1250.0, 1250.0]


def test_stage_localization_radius_scalar_and_none_are_stage_independent():
    assert [clrm._stage_localization_radius(500.0, i) for i in range(3)] == [500.0, 500.0, 500.0]
    assert [clrm._stage_localization_radius(None, i) for i in range(3)] == [None, None, None]


def test_observation_times_keeps_everything_by_default():
    years = np.linspace(0.0, 5.0, 21)
    np.testing.assert_array_equal(clrm._observation_times(years, None), np.arange(21))
    # a cap larger than what's available is also a no-op
    np.testing.assert_array_equal(clrm._observation_times(years, 50), np.arange(21))


def test_observation_times_thins_evenly_and_keeps_the_latest():
    """The cap must always retain the most recent timestep -- that's the
    data the next stage's controls have to react to."""

    years = np.linspace(0.0, 5.0, 21)
    idx = clrm._observation_times(years, 4)

    assert len(idx) == 4
    assert idx[0] == 0 and idx[-1] == 20  # anchored at both ends
    assert np.all(np.diff(idx) > 0)


def _resumable_config(tmp_path):
    return CLRMConfig(
        name="stub_clrm",
        prior=_make_config("stub_prior", ne=8),
        truth=_make_config("stub_truth", ne=1),
        truth_case_number=100,
        stages=[
            CLRMStageConfig(checkpoint_years=1.0, control_indices=[0, 1]),
            CLRMStageConfig(checkpoint_years=2.0, control_indices=[2, 3]),
        ],
        updated_parameters=["$PERMFILE"],
        output_dir=str(tmp_path / "clrm_out"),
    )


def test_clrm_writes_a_checkpoint_after_each_stage(tmp_path, monkeypatch):
    np.random.seed(0)  # ESMDA.update perturbs observations from the global RNG
    monkeypatch.setattr(ensemble, "create", _fake_create(tmp_path))
    monkeypatch.setattr(objective, "evaluate", _fake_evaluate)
    monkeypatch.setattr(optimization, "optimize", _fake_optimize)

    config = _resumable_config(tmp_path)
    clrm.run(config, simulator_path="stub")

    state = read_json(clrm._checkpoint_path(config.output_dir))
    assert state["completed_stage"] == 1
    assert state["name"] == "stub_clrm"
    assert len(state["stages"]) == 2
    assert set(state["frozen"]) == {"0", "1", "2", "3"}


def test_clrm_resumes_from_checkpoint_without_redoing_finished_stages(tmp_path, monkeypatch):
    """A genuinely interrupted run must pick up where it stopped -- CLRM
    stages are hours of simulator time each, so re-running finished ones is
    the whole cost of a crash.

    The interruption is real (the optimizer raises part-way through stage 1)
    rather than a hand-written checkpoint: the checkpoint records the latest
    posterior prefixes, so an inconsistent one assembled by hand would
    rebuild the ensemble from the wrong stage and prove nothing.
    """

    np.random.seed(0)  # ESMDA.update perturbs observations from the global RNG
    monkeypatch.setattr(ensemble, "create", _fake_create(tmp_path))
    monkeypatch.setattr(objective, "evaluate", _fake_evaluate)

    config = _resumable_config(tmp_path)

    calls: list[int] = []

    def optimize_then_die(*a, **kw):
        calls.append(1)
        if len(calls) == 2:  # stage 1, first attempt
            raise RuntimeError("simulated crash")
        return _fake_optimize(*a, **kw)

    monkeypatch.setattr(optimization, "optimize", optimize_then_die)
    with pytest.raises(RuntimeError, match="simulated crash"):
        clrm.run(config, simulator_path="stub")

    # stage 0 finished and was checkpointed; stage 1 never did
    state = read_json(clrm._checkpoint_path(config.output_dir))
    assert state["completed_stage"] == 0
    assert len(state["stages"]) == 1
    assert not Path(config.output_dir, "clrm_result.json").exists()

    monkeypatch.setattr(optimization, "optimize", _fake_optimize)
    resumed = clrm.run(config, simulator_path="stub")

    assert len(calls) == 2                  # stage 0 was NOT optimized again
    assert len(resumed.stages) == 2         # yet it is still reported
    assert resumed.stages[0].stage == 0
    assert len(resumed.applied_controls) == 4
    assert np.isfinite(resumed.final_truth_objective)


def test_clrm_restart_ignores_an_existing_checkpoint(tmp_path, monkeypatch):
    np.random.seed(0)  # ESMDA.update perturbs observations from the global RNG
    monkeypatch.setattr(ensemble, "create", _fake_create(tmp_path))
    monkeypatch.setattr(objective, "evaluate", _fake_evaluate)
    monkeypatch.setattr(optimization, "optimize", _fake_optimize)

    config = _resumable_config(tmp_path)
    clrm.run(config, simulator_path="stub")

    optimized: list[int] = []
    real_optimize = optimization.optimize

    def counting_optimize(*a, **kw):
        optimized.append(1)
        return real_optimize(*a, **kw)

    monkeypatch.setattr(optimization, "optimize", counting_optimize)
    clrm.run(config, simulator_path="stub", resume=False)

    assert len(optimized) == 2  # both stages re-run


def test_clrm_ignores_a_checkpoint_from_a_different_config(tmp_path, monkeypatch):
    """Same output directory, different study -- resuming would splice one
    run's frozen controls onto another's ensemble."""

    np.random.seed(0)  # ESMDA.update perturbs observations from the global RNG

    monkeypatch.setattr(ensemble, "create", _fake_create(tmp_path))
    monkeypatch.setattr(objective, "evaluate", _fake_evaluate)
    monkeypatch.setattr(optimization, "optimize", _fake_optimize)

    config = _resumable_config(tmp_path)
    clrm.run(config, simulator_path="stub")

    state = read_json(clrm._checkpoint_path(config.output_dir))
    state["name"] = "some_other_study"
    state["completed_stage"] = 0
    save_to_json(clrm._checkpoint_path(config.output_dir), state)

    assert clrm._load_checkpoint(config) is None
