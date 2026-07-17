#!/usr/bin/env python3
"""Generate the SPE10 CLRM prior ensemble's PERMX/PERMY/PERMZ realizations
(data/SPE10_CLRM/realizations/{PERMX,PERMY,PERMZ}_{1..16}.INC).

Rather than an unstructured random field unrelated to the truth's spatial
structure (what this demo used to do, and looked it: the prior's ensemble
mean bore no resemblance to the truth at all), this builds each field as:

1. A "trend" model: a heavily smoothed (Gaussian-filtered) copy of the
   truth field -- standing in for what a real study would have from
   seismic (low spatial resolution, but roughly right about where the
   large-scale high/low permeability regions are) -- times a small
   constant bias factor (representing that even a seismic-derived trend
   isn't perfectly calibrated).
2. A per-realization correlated Gaussian random field, used as
   *multiplicative* log-normal noise (mean ~1, so it perturbs the trend
   without changing its overall level) -- standing in for the
   sub-seismic-resolution heterogeneity the trend can't resolve.

Each realization's field is trend x noise_i, clipped to [1, 1000] mD.

Run from the repo root: `python3 data/SPE10_CLRM/generate_prior_realizations.py`
Re-running overwrites the existing PERMX_{1..16}.INC etc. -- the truth's own
PERMX_100.INC/PERMY_100.INC/PERMZ_100.INC files are read-only inputs here,
never touched.
"""

from __future__ import annotations

import numpy as np
import gstools as gs
import scipy.ndimage

GRID_SHAPE = (60, 60)  # (nx, ny) -- DIMENS 60 60 1
NE = 16
BIAS_FACTOR = 1.15       # trend deliberately ~15% too high -- "small bias"
SMOOTH_SIGMA = 6.0       # grid cells -- regional/seismic-scale trend
NOISE_STD_LOG = 0.4      # multiplicative-noise strength (log space)
CORR_SCALE = [6, 3]      # gstools correlation length (I, J), matching the field's own spatial character
ANGLE_DEG = 45
CLIP_MIN, CLIP_MAX = 1.0, 1000.0
REALIZATIONS_DIR = "data/SPE10_CLRM/realizations"


def _load_inc(path: str) -> np.ndarray:
    with open(path) as f:
        tokens = f.read().split()
    if tokens and tokens[0][0].isalpha():
        tokens = tokens[1:]
    if "/" in tokens:
        tokens = tokens[:tokens.index("/")]
    return np.array([float(t) for t in tokens])


def _save_inc(path: str, keyword: str, flat_values: np.ndarray) -> None:
    with open(path, "w") as f:
        f.write(f"{keyword}\n")
        for v in flat_values:
            f.write(f"{v:.6f}\n")
        f.write("/\n")


def _make_trend(truth_flat: np.ndarray) -> np.ndarray:
    truth_2d = truth_flat.reshape(GRID_SHAPE, order="F")
    smoothed = scipy.ndimage.gaussian_filter(truth_2d, sigma=SMOOTH_SIGMA, mode="nearest")
    return smoothed * BIAS_FACTOR


def _make_noise_field(seed: int) -> np.ndarray:
    x = np.arange(-0.5, GRID_SHAPE[0], 1)
    y = np.arange(-0.5, GRID_SHAPE[1], 1)
    model = gs.Gaussian(dim=2, var=1, len_scale=CORR_SCALE, angles=np.deg2rad(ANGLE_DEG))
    srf = gs.SRF(model, seed=seed)
    field = srf((x, y), mesh_type="structured")[:-1, :-1]  # drop the extra cell used for cell-center sampling
    return np.exp(NOISE_STD_LOG * field)  # log-normal multiplicative noise, mean ~1


def main() -> None:
    for name in ["PERMX", "PERMY", "PERMZ"]:
        truth_flat = _load_inc(f"{REALIZATIONS_DIR}/{name}_100.INC")
        trend = _make_trend(truth_flat)

        for case in range(1, NE + 1):
            seed = hash((name, case)) % (2**31)
            noise = _make_noise_field(seed)
            field = np.clip(trend * noise, CLIP_MIN, CLIP_MAX)
            _save_inc(f"{REALIZATIONS_DIR}/{name}_{case}.INC", name, field.flatten(order="F"))

        print(f"{name}: trend mean/min/max = {trend.mean():.1f}/{trend.min():.1f}/{trend.max():.1f}")


if __name__ == "__main__":
    main()
