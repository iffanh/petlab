"""Deck geometry parsing (well locations, cell centers) and localization
matrix construction -- no simulator needed, just small synthetic deck
fixtures."""

import numpy as np
import pytest

from petlab.geometry import (
    build_local_analysis_groups,
    cell_xy_centers,
    get_cell_size,
    get_dimens,
    get_well_locations,
    well_xy,
)


def _write_deck(tmp_path, dimens="4 3 1", dx="12*10", dy="12*20", welspecs=None):
    welspecs = welspecs or ["'A' 'G1' 1 1 1000 'OIL' /", "'B' 'G1' 4 3 1000 'WAT' /"]
    text = f"""
DIMENS
{dimens} /

DX
{dx} /

DY
{dy} /

WELSPECS
{chr(10).join(welspecs)}
/
"""
    path = tmp_path / "TEST.DATA"
    path.write_text(text)
    return str(path)


def test_get_dimens_reads_nx_ny_nz(tmp_path):
    path = _write_deck(tmp_path, dimens="4 3 1")
    assert get_dimens(path) == (4, 3, 1)


def test_get_cell_size_reads_uniform_dx_dy(tmp_path):
    path = _write_deck(tmp_path, dx="12*10", dy="12*20")
    assert get_cell_size(path) == (10.0, 20.0)


def test_get_cell_size_rejects_nonuniform_grid(tmp_path):
    path = _write_deck(tmp_path, dx="6*10 6*99")
    with pytest.raises(ValueError, match="not laterally uniform"):
        get_cell_size(path)


def test_get_well_locations_strips_quotes(tmp_path):
    path = _write_deck(tmp_path, welspecs=["'INJ1' 'G1' 2 2 1000 'WAT' /"])
    assert get_well_locations(path) == {"INJ1": (2, 2)}


def test_cell_xy_centers_fortran_order_matches_deck_field_convention(tmp_path):
    """Column ``c`` of a field parameter (e.g. PERMXARR) corresponds to
    flat index ``c`` of a ``.flatten(order="F")`` array (I fastest, then
    J) -- see ``generate_prior_realizations.py``/``historymatch.data``.
    ``cell_xy_centers`` must use the same ordering or localization would
    silently pair the wrong cell with the wrong (x, y)."""

    path = _write_deck(tmp_path, dimens="4 3 1", dx="12*10", dy="12*20")
    xy = cell_xy_centers(path)

    assert xy.shape == (12, 2)
    np.testing.assert_allclose(xy[0], [5.0, 10.0])  # (I=1, J=1)
    np.testing.assert_allclose(xy[3], [35.0, 10.0])  # (I=4, J=1) -- I wraps after 4 cells
    np.testing.assert_allclose(xy[4], [5.0, 30.0])  # (I=1, J=2)


def test_well_xy_matches_cell_center_at_that_i_j(tmp_path):
    path = _write_deck(tmp_path, dimens="4 3 1", dx="12*10", dy="12*20", welspecs=["'A' 'G1' 2 1 1000 'OIL' /"])
    x, y = well_xy(path, "A")
    xy = cell_xy_centers(path)
    np.testing.assert_allclose([x, y], xy[1])  # (I=2, J=1) -> flat index 1


def _group_for_cell(groups, cell):
    return next(g for g in groups if cell in g.cell_indices)


def test_build_local_analysis_groups_restricts_each_cell_to_in_range_observations():
    """The core mapping: a cell is conditioned only on observations within
    the cutoff of it, and cells seeing different observation sets land in
    different groups."""

    cell_xy = np.array([[0.0, 0.0], [1000.0, 0.0]])  # one near well A, one near well B
    groups = build_local_analysis_groups(
        param_names=["FIELD"],
        param_ranges=[(0, 2)],
        param_locations={"FIELD": cell_xy},
        obs_locations=[(0.0, 0.0), (1000.0, 0.0)],
        cutoff=100.0,
    )

    assert len(groups) == 2
    np.testing.assert_array_equal(_group_for_cell(groups, 0).obs_indices, [0])
    np.testing.assert_array_equal(_group_for_cell(groups, 1).obs_indices, [1])
    assert _group_for_cell(groups, 0).taper[0, 0] == pytest.approx(1.0)


def test_build_local_analysis_groups_merges_cells_seeing_the_same_observations():
    """Grouping is what keeps this affordable -- cells in the same
    neighbourhood share one solve rather than getting one each."""

    cell_xy = np.array([[0.0, 0.0], [10.0, 0.0], [20.0, 0.0]])
    groups = build_local_analysis_groups(
        param_names=["FIELD"],
        param_ranges=[(0, 3)],
        param_locations={"FIELD": cell_xy},
        obs_locations=[(0.0, 0.0)],
        cutoff=1000.0,
    )

    assert len(groups) == 1
    np.testing.assert_array_equal(groups[0].cell_indices, [0, 1, 2])
    assert groups[0].taper.shape == (3, 1)


def test_build_local_analysis_groups_scalar_param_sees_every_observation():
    """A parameter with no known location (e.g. SPE1's plain scalars)
    degrades to the plain un-localized update, not an error or an arbitrary
    exclusion."""

    groups = build_local_analysis_groups(
        param_names=["$SCALAR"],
        param_ranges=[(0, 1)],
        param_locations={"$SCALAR": None},
        obs_locations=[(0.0, 0.0), (5000.0, 5000.0)],
        cutoff=100.0,
    )

    assert len(groups) == 1
    np.testing.assert_array_equal(groups[0].obs_indices, [0, 1])
    np.testing.assert_array_equal(groups[0].taper, [[1.0, 1.0]])


def test_build_local_analysis_groups_observation_without_location_reaches_every_cell():
    """A field-aggregate observation (e.g. FOPR, no single well) shouldn't
    be arbitrarily excluded from updating anything."""

    cell_xy = np.array([[0.0, 0.0], [10_000.0, 0.0]])
    groups = build_local_analysis_groups(
        param_names=["FIELD"],
        param_ranges=[(0, 2)],
        param_locations={"FIELD": cell_xy},
        obs_locations=[None],
        cutoff=100.0,
    )

    assert len(groups) == 1
    np.testing.assert_array_equal(groups[0].obs_indices, [0])
    np.testing.assert_array_equal(groups[0].taper, [[1.0], [1.0]])


def test_build_local_analysis_groups_cell_indices_are_absolute_across_parameters():
    """Groups index into the *concatenated* parameter matrix, so a second
    parameter block's cells must be offset by the first block's width."""

    cell_xy = np.array([[0.0, 0.0], [10_000.0, 0.0]])
    groups = build_local_analysis_groups(
        param_names=["PERMX", "PERMY"],
        param_ranges=[(0, 2), (2, 4)],
        param_locations={"PERMX": cell_xy, "PERMY": cell_xy},
        obs_locations=[(0.0, 0.0)],
        cutoff=100.0,
    )

    covered = np.concatenate([g.cell_indices for g in groups])
    np.testing.assert_array_equal(np.sort(covered), [0, 1, 2, 3])


def test_build_local_analysis_groups_cell_between_two_wells_sees_both():
    """A cell inside two wells' radii is conditioned on the *union* of both
    wells' observations, each tapered by its own distance -- one joint
    local solve, so the two wells' information is combined through a single
    gain rather than counted twice."""

    cell_xy = np.array([[0.0, 0.0], [400.0, 0.0], [800.0, 0.0]])
    groups = build_local_analysis_groups(
        param_names=["FIELD"],
        param_ranges=[(0, 3)],
        param_locations={"FIELD": cell_xy},
        obs_locations=[(0.0, 0.0), (800.0, 0.0)],  # well A, well B
        cutoff=1000.0,
    )

    group = _group_for_cell(groups, 1)
    row = list(group.cell_indices).index(1)
    np.testing.assert_array_equal(group.obs_indices, [0, 1])  # both wells
    # equidistant from both, so both get the same (partial) weight
    assert group.taper[row, 0] == pytest.approx(group.taper[row, 1])
    assert 0.0 < group.taper[row, 0] < 1.0


def test_build_local_analysis_groups_disjoint_wells_split_into_separate_groups():
    """When the radius is tight enough that no cell sees both wells, each
    cell's solve involves only its own well's observations."""

    cell_xy = np.array([[0.0, 0.0], [800.0, 0.0]])
    groups = build_local_analysis_groups(
        param_names=["FIELD"],
        param_ranges=[(0, 2)],
        param_locations={"FIELD": cell_xy},
        obs_locations=[(0.0, 0.0), (800.0, 0.0)],
        cutoff=300.0,
    )

    np.testing.assert_array_equal(_group_for_cell(groups, 0).obs_indices, [0])
    np.testing.assert_array_equal(_group_for_cell(groups, 1).obs_indices, [1])
