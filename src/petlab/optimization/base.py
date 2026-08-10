"""Shared result type + backend registry for optimizers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class OptimizerResult:
    """Backend-agnostic optimization result."""

    x_best: list[float]
    f_best: float
    n_evaluations: int
    history: dict[str, list] = field(default_factory=dict)  # e.g. {"f": [...], "x": [...]}
    raw: Any = None  # backend-specific extra info, kept for debugging/plotting
    termination_status: str = ""
    """Why the backend stopped, if it reports one (DFTR: e.g. "Approximate
    KKT point", "Maximum iterations", "Budget exceeded", or "Infeasible
    stationary point (restoration failed)" -- the last one means DFTR gave
    up on a constrained problem because its local restoration step couldn't
    find any feasible direction from the current point, which can happen
    with very few *recorded* iterations even when ``n_evaluations`` (every
    simulator call, including ones spent building/repairing the trust-region
    model) is much larger -- i.e. a small ``objective_vs_iteration`` trace
    doesn't necessarily mean the optimizer was budget-starved)."""


# Signature every backend implements:
#   optimize(cf, eqs, ineqs, x0, lb, ub, constants, options) -> OptimizerResult
OptimizerFn = Callable[..., OptimizerResult]
