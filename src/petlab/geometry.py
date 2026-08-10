"""Deck-derived spatial geometry: well (I,J) locations and cell centers,
used for distance-based covariance localization in
``petlab.historymatch.esmda``.

Scope: axis-aligned Cartesian grids defined via ``DIMENS`` + ``DX``/``DY``
(laterally uniform, via Eclipse's ``N*value`` repeat shorthand or an
explicit per-cell array that happens to be uniform) -- what every deck in
this repo (SPE10, Egg) actually uses, not a general corner-point grid.
Only lateral (X, Y) distance is computed; vertical (layer) separation is
not accounted for, since every dataset this was built against is a single
layer (NZ=1) 2D field -- a real multi-layer case would need a 3D distance
extension.

Cell ordering follows Eclipse's own native array convention (and the one
``petlab.deck``'s ``IncrementalArray``/``generate_prior_realizations.py``
already write realizations in): flat index ``k`` (0-indexed) maps to
``(i, j, k_layer) = (k % nx, (k // nx) % ny, k // (nx * ny))`` -- i.e. I
fastest, then J, then K ("Fortran order" for a ``(nx, ny, nz)`` array).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from petlab.deck import DeckParser
from petlab.historymatch.esmda import gaspari_cohn_taper


def _expand_repeat_shorthand(tokens: list[str]) -> np.ndarray:
    """Eclipse's ``N*value`` repeat-count shorthand (e.g. ``3600*24``),
    mixed freely with plain per-cell values, flattened to one array."""
    values: list[float] = []
    for t in tokens:
        if t == "/":
            continue
        if "*" in t:
            n, v = t.split("*")
            values.extend([float(v)] * int(n))
        else:
            values.append(float(t))
    return np.array(values)


def get_dimens(deck_path: str) -> tuple[int, int, int]:
    """``(nx, ny, nz)`` from the deck's ``DIMENS`` keyword."""
    _, rows = DeckParser().keyword_search(deck_path, "DIMENS")
    if not rows:
        raise ValueError(f"{deck_path}: no DIMENS keyword found")
    nx, ny, nz = (int(v) for v in rows[0][:3])
    return nx, ny, nz


def get_cell_size(deck_path: str) -> tuple[float, float]:
    """``(dx, dy)`` -- assumes a laterally uniform grid (every deck in this
    repo defines ``DX``/``DY`` via a single ``NX*NY*NZ*value`` repeat
    token); raises rather than silently averaging if the deck's DX/DY
    actually vary cell-to-cell, since that would make "distance" ambiguous
    without a full per-cell coordinate system."""

    def _uniform_value(keyword: str) -> float:
        _, rows = DeckParser().keyword_search(deck_path, keyword)
        tokens = [t for row in rows for t in row]
        values = _expand_repeat_shorthand(tokens)
        if not np.allclose(values, values[0]):
            raise ValueError(f"{deck_path}: {keyword} is not laterally uniform -- distance localization currently assumes a uniform-cell-size grid")
        return float(values[0])

    return _uniform_value("DX"), _uniform_value("DY")


def get_well_locations(deck_path: str) -> dict[str, tuple[int, int]]:
    """``{well_name: (I, J)}`` (1-indexed, Eclipse convention), from
    ``WELSPECS``."""
    _, rows = DeckParser().keyword_search(deck_path, "WELSPECS")
    locations = {}
    for row in rows:
        if not row or row[0] == "/":
            continue
        name = row[0].strip("'")
        i, j = int(row[2]), int(row[3])
        locations[name] = (i, j)
    return locations


def cell_xy_centers(deck_path: str) -> np.ndarray:
    """``(nx*ny*nz, 2)`` array of ``(x, y)`` cell-center coordinates, in
    the same flat cell ordering ``petlab.deck``'s field parameters use
    (see module docstring). Every layer shares the same lateral grid (Z
    isn't modeled), so this just tiles the single-layer ``(nx*ny, 2)``
    pattern ``nz`` times."""
    nx, ny, nz = get_dimens(deck_path)
    dx, dy = get_cell_size(deck_path)
    i_centers = (np.arange(nx) + 0.5) * dx
    j_centers = (np.arange(ny) + 0.5) * dy
    ii, jj = np.meshgrid(i_centers, j_centers, indexing="ij")  # (nx, ny)
    xy_one_layer = np.stack([ii, jj], axis=-1).reshape(nx * ny, 2, order="F")
    return np.tile(xy_one_layer, (nz, 1))


def well_xy(deck_path: str, well_name: str) -> tuple[float, float]:
    """A well's own ``(x, y)`` location, from its ``WELSPECS`` (I, J)."""
    dx, dy = get_cell_size(deck_path)
    i, j = get_well_locations(deck_path)[well_name]
    return (i - 0.5) * dx, (j - 0.5) * dy


@dataclass
class LocalAnalysisGroup:
    """One local-analysis batch: a set of parameter columns that all see the
    exact same set of in-range observation columns, so they can be updated
    together in a single small solve.

    ``cell_indices``: absolute column indices into the ``(Ne, Nc)``
    parameter matrix. ``obs_indices``: absolute column indices into the
    ``(Ne, Nd)`` response matrix -- *only* these observations enter this
    group's update at all. ``taper``: ``(len(cell_indices),
    len(obs_indices))`` Gaspari-Cohn weights, applied on top of the
    hard in-range restriction so an observation near the edge of the radius
    still fades out smoothly rather than cutting off abruptly.
    """

    cell_indices: np.ndarray
    obs_indices: np.ndarray
    taper: np.ndarray


def build_local_analysis_groups(
    param_names: list[str],
    param_ranges: list[tuple[int, int]],
    param_locations: dict[str, np.ndarray | None],
    obs_locations: list[tuple[float, float] | None],
    cutoff: float,
) -> list[LocalAnalysisGroup]:
    """Partition the parameter columns into local-analysis groups for
    ``petlab.historymatch.esmda.update_local_analysis_schedule``.

    Each parameter column is updated **only** against the observations
    within ``cutoff`` of it -- the "local analysis" formulation of
    covariance localization, as opposed to merely down-weighting a
    still-global update. That distinction is what makes this usable at
    ``Ne << Nc``: the observation-observation covariance is only ever
    formed over one group's in-range observations, so it stays far smaller
    (and better conditioned) than the full ``(Nd, Nd)`` matrix, which a
    16-member ensemble cannot estimate at rank > 15 no matter how the
    *cross*-covariance is tapered.

    ``param_locations``: ``{param_name: (n_cols, 2) xy array}`` for a
    spatial (field) parameter whose columns are cells (e.g.
    ``cell_xy_centers(deck_path)``, shared across every field parameter on
    the same grid) -- or ``{param_name: None}`` for a non-spatial (scalar)
    parameter. ``obs_locations``: one ``(x, y)`` per observation column
    (typically that column's well's location, via :func:`well_xy`), or
    ``None`` for an observation with no single well to localize by (e.g. a
    field-aggregate summary vector like ``FOPR``).

    A parameter or observation with no location (``None``) is treated as
    in-range of everything at weight ``1.0`` -- there's no distance to
    taper by, so it degrades to the plain un-localized update for that
    param/observation rather than being arbitrarily excluded. A dataset
    with no spatial parameters at all (e.g. SPE1's plain scalars) therefore
    collapses to a single group covering every parameter and every
    observation, i.e. exactly plain ES-MDA.

    Cells are grouped by *which* observations they can see, not one solve
    per cell: with a handful of wells, all the cells in a given region see
    the same wells, so a 3600-cell field typically yields only a few dozen
    groups.
    """

    nd_total = len(obs_locations)
    located = np.array([o is not None for o in obs_locations])
    all_obs = np.arange(nd_total)

    groups: list[LocalAnalysisGroup] = []
    for name, (lo, hi) in zip(param_names, param_ranges):
        xy = param_locations.get(name)
        if xy is None:
            groups.append(LocalAnalysisGroup(np.arange(lo, hi), all_obs, np.ones((hi - lo, nd_total))))
            continue

        taper = np.ones((hi - lo, nd_total))
        if located.any():
            # Distances are computed once per *distinct* observation
            # location (i.e. per well), not once per observation column --
            # every timestep of every summary vector for one well shares
            # one (x, y), so this is a handful of columns rather than Nd.
            well_xys, column_to_well = np.unique(np.array([o for o in obs_locations if o is not None], dtype=float), axis=0, return_inverse=True)
            taper_per_well = gaspari_cohn_taper(np.linalg.norm(xy[:, None, :] - well_xys[None, :, :], axis=2), cutoff)
            taper[:, located] = taper_per_well[:, column_to_well]

        in_range = taper > 0.0
        signatures, inverse = np.unique(in_range, axis=0, return_inverse=True)
        for k, signature in enumerate(signatures):
            rows = np.flatnonzero(inverse == k)
            obs_indices = np.flatnonzero(signature)
            groups.append(LocalAnalysisGroup(lo + rows, obs_indices, taper[np.ix_(rows, obs_indices)]))

    return groups
