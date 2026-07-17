"""Build the (parameters, simulated response, observed response) arrays a
history-match backend needs, from a completed :class:`petlab.ensemble.Study`
and its ``historymatching`` config section.

This is used by the *standalone* ``historymatch`` CLI command, matching a
real/recorded field-history dataset (as the old ``hm_ensemble.py`` did), and
by :mod:`petlab.clrm`'s per-stage update -- both go through
``build_parameter_matrix``/``save_parameter_blocks`` below, so a dataset's
uncertain parameters (named in ``historymatching.model3d`` for the
standalone CLI, or ``updated_parameters`` for CLRM) are read the same way
either way: from ``study.sampled_parameters`` (the value ``ensemble.create``
recorded per realization, whether a scalar -- e.g. SPE1's ``$PERMX1`` -- or a
full field -- e.g. Egg's ``$PERMFILE``/SPE10's ``$PERMXARR``). This
replaced an earlier version that only worked for statically re-extracted
3D grid properties (Egg's old ``model3d: ["PERMX"]``, sourced from
``study.static3d``) and couldn't represent scalar parameters at all.
"""

from __future__ import annotations

import os

import numpy as np

from petlab.ensemble import Study, realization_name
from petlab.io import resample


def is_log_transformed(param_name: str) -> bool:
    """Matches the convention used everywhere else in this repo
    (``hm_ensemble.get_static3d``'s ``if 'PERM' in model``): permeability-like
    parameters are updated in log space, everything else in linear space."""
    return "PERM" in param_name.upper()


def build_parameter_matrix(study: Study, param_names: list[str]) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Build the (Ne, Nc_total) parameter matrix by horizontally
    concatenating each named parameter's *sampled* value (as recorded by
    ``ensemble.create``) across realizations. Each parameter may be a
    scalar (one column) or a full field (many columns). Returns the matrix
    and, per parameter, the ``(start, stop)`` column range it occupies --
    needed to split the posterior back apart afterwards.

    Realization names come from ``study.sampled_parameters.keys()`` when
    populated (an in-memory ``Study``, e.g. within a single
    :mod:`petlab.clrm` run), falling back to names derived from
    ``study.case_numbers`` (always populated) for a ``Study`` reloaded from
    a saved ``to_dict()`` (see ``Study.sampled_value``'s docstring) -- both
    orderings match ``case_numbers``, which callers that split the
    posterior back apart (e.g. ``save_parameter_blocks``) rely on.
    """

    names = list(study.sampled_parameters.keys()) or [realization_name(study.config.root, c) for c in study.case_numbers]
    columns = []
    ranges = []
    offset = 0
    for p in param_names:
        values = np.array([np.atleast_1d(study.sampled_value(n, p)) for n in names], dtype=float)
        if is_log_transformed(p):
            values = np.log(values)
        columns.append(values)
        ranges.append((offset, offset + values.shape[1]))
        offset += values.shape[1]

    return np.concatenate(columns, axis=1), ranges


def save_parameter_blocks(m_post: np.ndarray, ranges: list[tuple[int, int]], param_names: list[str], case_numbers: list[int], output_dir: str) -> dict[str, str]:
    """Split ``m_post`` back into one block per parameter, undo the
    log-transform where it was applied, and save one ``.npy`` per
    (parameter, realization) under ``output_dir``. Returns
    ``{param_name: npy_prefix}`` -- ``f"{prefix}{case_number}.npy"`` is
    where that realization's posterior value for that parameter lives."""

    os.makedirs(output_dir, exist_ok=True)
    prefixes = {}
    for p, (lo, hi) in zip(param_names, ranges):
        block = m_post[:, lo:hi]
        if is_log_transformed(p):
            block = np.exp(block)
        prefix = os.path.join(output_dir, f"{p.lstrip('$')}_")
        for row, case_number in zip(block, case_numbers):
            np.save(f"{prefix}{case_number}.npy", row)
        prefixes[p] = prefix

    return prefixes


def build_response_arrays(study: Study, objectives: dict[str, str], timestep_path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns ``(darray, sim_array, hist_vector)``:

    - ``darray``: (n_objectives, Ne, Nd_per_objective) normalized mismatch
      between history and simulation (used by the spectral/no-ESMDA method)
    - ``sim_array``: (Ne, Nd) simulated response, all objectives concatenated
      (used by ES-MDA)
    - ``hist_vector``: (Nd,) the historic/observed response
    """

    real_names = list(study.summary.keys())
    history_years = np.load(timestep_path)

    darrays, sim_columns, hist_vector = [], [], []
    for key, history_path in objectives.items():
        base_years = np.load(study.summary[real_names[0]]["YEARS"])
        history = resample(base_years, history_years, np.load(history_path))
        hist_vector.extend(history)

        sims = []
        for real_name in real_names:
            sim_years = np.load(study.summary[real_name]["YEARS"])
            sim = resample(base_years, sim_years, np.load(study.summary[real_name][key]))
            sims.append(sim)
        sims = np.array(sims)  # (Ne, Nd_per_objective)

        sim_columns.append(sims.T)
        variance = np.var(history - sims, axis=0)
        feasible = variance > 0.0
        darrays.append((history - sims))

    return np.array(darrays), np.concatenate(sim_columns, axis=0).T, np.array(hist_vector)
