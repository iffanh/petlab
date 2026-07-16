"""build_parameter_matrix/save_parameter_blocks work from a Study's
sampled_parameters -- covering both a scalar parameter (SPE1-style) and a
full-field one (Egg/SPE10-style) in the same matrix, no simulator needed.
This is the mechanism both the standalone `petlab historymatch` CLI command
and petlab.clrm's per-stage update share (see historymatch/data.py)."""

import numpy as np

from petlab.config import EnsembleConfig, ParameterSpec
from petlab.ensemble import Study
from petlab.historymatch.data import build_parameter_matrix, is_log_transformed, save_parameter_blocks


def _make_study(n_cells=4):
    config = EnsembleConfig(name="stub", ne=3, root="dummy.DATA", parameters=[], controls=[])
    study = Study(name="stub", config=config, case_numbers=[1, 2, 3])
    rng = np.random.default_rng(0)
    for case in [1, 2, 3]:
        name = f"stub_{case}"
        study.sampled_parameters[name] = {
            "$POROSITY": 0.2 + 0.01 * case,
            "$PERMFIELD": rng.uniform(50, 150, size=n_cells),
        }
    return study


def test_is_log_transformed():
    assert is_log_transformed("$PERMFIELD")
    assert is_log_transformed("PERMX")
    assert not is_log_transformed("$POROSITY")


def test_build_parameter_matrix_mixes_scalar_and_field():
    study = _make_study(n_cells=4)
    matrix, ranges = build_parameter_matrix(study, ["$POROSITY", "$PERMFIELD"])

    assert matrix.shape == (3, 1 + 4)
    assert ranges == [(0, 1), (1, 5)]
    # $PERMFIELD is log-transformed (PERM in the name), $POROSITY is not
    np.testing.assert_allclose(matrix[:, 0], [0.21, 0.22, 0.23])
    assert np.all(matrix[:, 1:] < 10)  # log-space values, not raw 50-150


def test_save_parameter_blocks_round_trips(tmp_path):
    study = _make_study(n_cells=4)
    matrix, ranges = build_parameter_matrix(study, ["$POROSITY", "$PERMFIELD"])

    prefixes = save_parameter_blocks(matrix, ranges, ["$POROSITY", "$PERMFIELD"], study.case_numbers, str(tmp_path))

    assert set(prefixes) == {"$POROSITY", "$PERMFIELD"}
    poro_2 = np.load(f"{prefixes['$POROSITY']}2.npy")
    perm_2 = np.load(f"{prefixes['$PERMFIELD']}2.npy")

    np.testing.assert_allclose(poro_2, [0.22])
    # PERMFIELD was log-transformed going in, so it must be exponentiated
    # back on the way out -- should match the original sampled values.
    np.testing.assert_allclose(perm_2, study.sampled_parameters["stub_2"]["$PERMFIELD"])
