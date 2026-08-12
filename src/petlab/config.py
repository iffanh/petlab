"""Typed configuration objects for petlab.

These replace the loose nested dicts that used to be passed around between
``create_ensemble.py`` / ``run_ensemble.py`` / ``extract_ensemble.py`` /
``optimize_ensemble.py`` / ``hm_ensemble.py``. Everything is still backed by
the same JSON config files used today (see ``data/**/*.json``) -- these
classes only give that JSON a typed, documented shape and a single place
(``from_dict``) that knows how to read it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict
from typing import Any

from petlab.io import read_json, save_to_json


@dataclass
class ParameterSpec:
    """An uncertain parameter that is sampled once per ensemble member and
    substituted into the deck template.

    ``type`` is one of ``SingleValue``, ``RandomField``, ``IncrementalText``,
    ``IncrementalValue`` -- see ``petlab.deck`` for what each does.
    """

    name: str
    type: str
    distribution: dict[str, Any]

    @classmethod
    def from_dict(cls, d: dict) -> "ParameterSpec":
        return cls(name=d["Name"], type=d["Type"], distribution=d["Distribution"])

    def to_dict(self) -> dict:
        return {"Name": self.name, "Type": self.type, "Distribution": self.distribution}


@dataclass
class ControlSpec:
    """A decision variable substituted into the deck (well control)."""

    name: str
    default: float
    kind: str = "float"  # "float" | "int" -- named `kind` to avoid shadowing builtins
    lb: float = -math.inf
    ub: float = math.inf

    @classmethod
    def from_dict(cls, d: dict) -> "ControlSpec":
        return cls(
            name=d["Name"],
            default=d["Default"],
            kind=d.get("type", "float"),
            lb=d.get("lb", -math.inf),
            ub=d.get("ub", math.inf),
        )

    def to_dict(self) -> dict:
        return {"Name": self.name, "Default": self.default, "type": self.kind, "lb": self.lb, "ub": self.ub}


@dataclass
class VectorsConfig:
    """Which simulator output vectors to extract after each run."""

    summary: list[str] = field(default_factory=list)
    static3d: list[str] = field(default_factory=list)
    dynamic3d: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: dict | None) -> "VectorsConfig":
        d = d or {}
        return cls(
            summary=list(d.get("summary", [])),
            static3d=list(d.get("static3d", [])),
            dynamic3d=list(d.get("dynamic3d", [])),
        )

    def to_dict(self) -> dict:
        return {"summary": self.summary, "static3d": self.static3d, "dynamic3d": self.dynamic3d}


@dataclass
class HistoryMatchConfig:
    """History-matching settings. Default method is ESMDA (with PLSR
    dimensionality reduction baked in when the parameter matrix is wide --
    see ``petlab.historymatch.esmda``)."""

    method: str = "ESMDA"
    updatepath: str = ""
    model3d: list[str] = field(default_factory=list)
    timestep: str = ""
    objectives: dict[str, str] = field(default_factory=dict)
    ncomponent: int = 10
    alphas: list[float] = field(default_factory=lambda: [9.333, 7.0, 4.0, 2.0])
    polynomial_order: int = 3
    inflation: float = 2.0
    inflation_decay: float = 1.0
    """Multiplies ``inflation`` by ``inflation_decay ** stage_idx`` in each
    CLRM stage (``petlab.clrm.run``, stage 0 uses the full ``inflation``
    unchanged). ``1.0`` (default) disables this -- every stage uses the same
    ``inflation``, matching the original behavior. Only meaningful for
    ``petlab.clrm``, which re-conditions each stage's *already-updated*
    ensemble on the *cumulative* (not incremental) truth data to date -- a
    deliberate CLRM design choice, not a bug -- so a constant per-stage
    ``inflation`` re-injects the same spread at every stage regardless of
    how much has already been assimilated.

    Despite the name, a value ``> 1.0`` is the more useful direction here,
    and measurement supports it: tracking spread against actual error
    across a five-stage SPE10 run gave a ratio of 1.11, 1.04, 0.78, 0.62,
    0.51 -- well calibrated early, increasingly over-confident later.
    Later stages assimilate a longer history, so their update bites harder
    and needs *more* inflation to stay calibrated, not less. Set this above
    1.0 to track that; a value ``< 1.0`` does the opposite and will tend to
    drive late stages toward collapse.

    Note it is applied after *every* MDA step, so the per-stage effect is
    ``(inflation * decay ** stage_idx) ** len(alphas)`` -- a nominal 3.0
    with four alphas is an 81x expansion, which in practice just pushes the
    whole ensemble onto the bounds ``clip_to_prior_range`` imposes."""
    assimilate: bool = True
    """Set ``False`` to run the closed loop *without* history matching: each
    stage still re-optimizes the remaining controls on the current ensemble,
    but the ensemble is never updated from the truth's production.

    This is the control case for attributing value. A closed-loop run does
    two things at once -- it re-optimizes on a receding horizon *and* it
    assimilates -- and it also spends about five times the optimizer budget
    that a single open-loop optimization does. Comparing closed-loop against
    open-loop alone therefore cannot say which of those produced the gain.
    With ``assimilate=False`` the only thing removed is the assimilation, so
    the difference against a full run isolates it."""

    seed: int | None = None
    """Seeds ES-MDA's observation perturbation, making a study reproducible.
    ``None`` (default) draws fresh entropy, i.e. a different answer every
    run -- which is what it did unconditionally before, and it is the
    dominant source of run-to-run variation: across seven otherwise-identical
    SPE10 studies it alone moved the value of closing the loop between +3.2%
    and +10.7% while every ensemble-health metric stayed put.

    ``petlab.clrm`` derives each stage's generator from ``(seed, stage_idx)``
    rather than drawing sequentially from one generator, so a run resumed
    from a checkpoint reproduces the same draws as an uninterrupted one.

    For a consistency study, vary this and hold everything else fixed: each
    seed is one sample of the distribution CLRM outcomes are drawn from.
    Holding it fixed across *different* configurations also pairs them,
    which removes this variance from the comparison."""

    max_observation_times: int | None = None
    """Cap on how many timesteps of each summary vector are assimilated per
    CLRM stage, evenly spaced and anchored at the checkpoint (so the most
    recent data is always kept). ``None`` (default) assimilates every
    timestep in the window.

    This exists to keep the number of observations each cell is conditioned
    on within what the ensemble can actually support. An ``Ne``-member
    ensemble estimates its response covariance at rank ``Ne - 1``; once a
    local solve sees more observations than that, it consumes every degree
    of freedom the ensemble has and the posterior collapses. The count grows
    on *two* axes -- a wider ``localization_radius`` brings in more wells,
    and later stages assimilate a longer history -- so on SPE10 the
    observations seen by a single cell grew from 9 at stage 0 to 81 by
    stage 3 against ``Ne - 1 = 15``, and the ensemble duly collapsed to 90%
    zero-spread. Capping the time axis lets the radius widen (which is
    physically right -- the swept region really does grow) without the
    observation count running away with it."""

    observation_error: float = 0.05
    """Assumed measurement error on each history-matching observation, as a
    fraction of that observation's own magnitude (``0.05`` = 5%). Feeds
    ``historymatch.esmda.observation_error_variance``, which builds the
    ``cd`` every ES-MDA path uses.

    This must reflect how much the *data* is trusted, independent of how
    much the ensemble happens to disagree about it. Deriving it from the
    ensemble's own spread (as this code previously did, via
    ``cd = 1/variance``) inverts that: the observations the ensemble is
    least certain about end up assigned the least measurement error, so
    ES-MDA fits them exactly and collapses the posterior."""

    localization_radius: float | list[float] | None = None
    """A list widens (or narrows) the radius per CLRM stage -- e.g.
    ``[500, 750, 1000, 1250]`` starts tight, when only the near-well cells
    have been swept and there is little data to constrain anything further
    out, and opens up as later stages accumulate enough production history
    to say something about cells further from each well. A stage past the
    end of the list reuses the last entry, so the list may be shorter than
    the stage count (four values across five stages ends
    ``..., 1250, 1250``). A single number applies to every stage.

    If set, ``petlab.clrm`` uses
    ``historymatch.esmda.update_local_analysis_schedule`` instead of the
    default ``update_plsr_schedule``: a direct (no PLSR dimensionality
    reduction) ES-MDA update regularized by distance-based localization
    instead. Each grid cell is conditioned **only** on production data from
    wells within this distance of it, with a Gaspari-Cohn taper (see
    ``petlab.geometry``) fading that influence smoothly to zero at the
    radius. Units match the deck's own (e.g. meters for a METRIC deck).

    Restricting *which* observations each cell sees -- rather than merely
    down-weighting a still-global solve -- is what makes this usable at
    ``Ne << Nc``: the response covariance is only ever formed over one
    neighbourhood's observations, so it stays within the rank a small
    ensemble can actually estimate.

    Well/cell locations are parsed automatically from the deck
    (``WELSPECS``, ``DX``/``DY``); a parameter or observation with no
    derivable location (e.g. a scalar parameter, or a field-aggregate
    observation like FOPR with no single well) is treated as in-range of
    everything, not an error. ``None`` (default) disables this --
    unchanged, PLSR-based behavior."""

    @classmethod
    def from_dict(cls, d: dict | None) -> "HistoryMatchConfig":
        d = d or {}
        return cls(
            method=d.get("method", "ESMDA"),
            updatepath=d.get("updatepath", ""),
            model3d=list(d.get("model3d", [])),
            timestep=d.get("timestep", ""),
            objectives=dict(d.get("objectives", {})),
            ncomponent=d.get("ncomponent", 10),
            alphas=list(d.get("alphas", [9.333, 7.0, 4.0, 2.0])),
            polynomial_order=d.get("polynomial_order", 3),
            inflation=d.get("inflation", 2.0),
            inflation_decay=d.get("inflation_decay", 1.0),
            assimilate=d.get("assimilate", True),
            seed=d.get("seed"),
            max_observation_times=d.get("max_observation_times"),
            observation_error=d.get("observation_error", 0.05),
            localization_radius=d.get("localization_radius"),
        )

    def to_dict(self) -> dict:
        return {
            "method": self.method,
            "updatepath": self.updatepath,
            "model3d": self.model3d,
            "timestep": self.timestep,
            "objectives": self.objectives,
            "ncomponent": self.ncomponent,
            "alphas": self.alphas,
            "polynomial_order": self.polynomial_order,
            "inflation": self.inflation,
            "inflation_decay": self.inflation_decay,
            "assimilate": self.assimilate,
            "seed": self.seed,
            "max_observation_times": self.max_observation_times,
            "observation_error": self.observation_error,
            "localization_radius": self.localization_radius,
        }


@dataclass
class OptimizationConfig:
    """Optimization settings. Default optimizer is DFTR (the derivative-free
    trust-region SQP-filter method, ``py_trsqp``)."""

    optimizer: str = "DFTR"
    cost_function: str = "NPV"
    max_iter: int = 100
    constraints: dict[str, dict] = field(default_factory=dict)
    constants: dict[str, float] = field(default_factory=dict)
    options: dict[str, Any] = field(default_factory=dict)
    control_snap_pairs: list[list[int]] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: dict | None) -> "OptimizationConfig":
        d = d or {}
        params = d.get("parameters", d)  # accept both {"parameters": {...}} and flat dict
        return cls(
            optimizer=params.get("optimizer", "DFTR"),
            cost_function=params.get("costFunction", "NPV"),
            max_iter=params.get("maxIter", 100),
            constraints=dict(params.get("constraints", {})),
            constants=dict(params.get("constants", {})),
            options=dict(params.get("options", {})),
            control_snap_pairs=[list(p) for p in params.get("control_snap_pairs", [])],
        )

    def to_dict(self) -> dict:
        return {
            "parameters": {
                "optimizer": self.optimizer,
                "costFunction": self.cost_function,
                "maxIter": self.max_iter,
                "constraints": self.constraints,
                "constants": self.constants,
                "options": self.options,
                "control_snap_pairs": self.control_snap_pairs,
            }
        }


@dataclass
class EnsembleConfig:
    """Everything needed to create, run, extract and optimize one ensemble.

    This is the typed equivalent of the JSON files under ``data/**/*.json``.
    """

    name: str
    ne: int
    root: str
    parameters: list[ParameterSpec]
    controls: list[ControlSpec]
    n_parallel: int = 1
    vectors: VectorsConfig = field(default_factory=VectorsConfig)
    historymatching: HistoryMatchConfig = field(default_factory=HistoryMatchConfig)
    optimization: OptimizationConfig = field(default_factory=OptimizationConfig)

    @classmethod
    def from_dict(cls, d: dict) -> "EnsembleConfig":
        return cls(
            name=d["Name"],
            ne=d["Ne"],
            root=d["root"],
            n_parallel=d.get("n_parallel", 1),
            parameters=[ParameterSpec.from_dict(p) for p in d.get("parameters", [])],
            controls=[ControlSpec.from_dict(c) for c in d.get("controls", [])],
            vectors=VectorsConfig.from_dict(d.get("vectors")),
            historymatching=HistoryMatchConfig.from_dict(d.get("historymatching")),
            optimization=OptimizationConfig.from_dict(d.get("optimization")),
        )

    @classmethod
    def from_json(cls, path: str) -> "EnsembleConfig":
        return cls.from_dict(read_json(path))

    def to_dict(self) -> dict:
        return {
            "Name": self.name,
            "Ne": self.ne,
            "root": self.root,
            "n_parallel": self.n_parallel,
            "parameters": [p.to_dict() for p in self.parameters],
            "controls": [c.to_dict() for c in self.controls],
            "vectors": self.vectors.to_dict(),
            "historymatching": self.historymatching.to_dict(),
            # note: `self.optimization.to_dict()` is itself
            # `{"parameters": {...}}` (the legacy on-disk shape), which must
            # stay nested under its own "optimization" key here -- spreading
            # it at this level would clobber the *ensemble's* "parameters"
            # (the ParameterSpec list) with the optimizer's settings dict,
            # since they happen to share that key name in the on-disk schema.
            "optimization": self.optimization.to_dict(),
        }

    def to_json(self, path: str) -> None:
        save_to_json(path, self.to_dict())


@dataclass
class CLRMStageConfig:
    """One receding-horizon checkpoint of a CLRM run."""

    checkpoint_years: float
    control_indices: list[int]


@dataclass
class CLRMConfig:
    """Configuration for a full closed-loop (optimize -> apply to truth ->
    history-match -> repeat) run.

    ``prior`` is the N-member ensemble config (e.g. Egg realizations 1-16).
    ``truth`` is a single-realization config standing in for the real
    reservoir (e.g. Egg realization 100) that the optimized controls are
    actually applied to.
    """

    name: str
    prior: EnsembleConfig
    truth: EnsembleConfig
    truth_case_number: int
    stages: list[CLRMStageConfig]
    updated_parameters: list[str]
    output_dir: str = "simulations/clrm"

    @classmethod
    def from_dict(cls, d: dict) -> "CLRMConfig":
        prior = EnsembleConfig.from_dict(d["prior"])
        truth = EnsembleConfig.from_dict(d["truth"])
        stages = [
            CLRMStageConfig(checkpoint_years=s["checkpoint_years"], control_indices=list(s["control_indices"]))
            for s in d["stages"]
        ]
        # accept both the current "updated_parameters": [...] and the
        # earlier single-parameter "updated_parameter": "..." shape
        updated_parameters = d.get("updated_parameters")
        if updated_parameters is None:
            updated_parameters = [d["updated_parameter"]]
        return cls(
            name=d["Name"],
            prior=prior,
            truth=truth,
            truth_case_number=d["truth_case_number"],
            stages=stages,
            updated_parameters=list(updated_parameters),
            output_dir=d.get("output_dir", "simulations/clrm"),
        )

    @classmethod
    def from_json(cls, path: str) -> "CLRMConfig":
        return cls.from_dict(read_json(path))
