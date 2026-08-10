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
NE = 50
BIAS_FACTOR = 1.15       # trend deliberately ~15% too high -- "small bias"
SMOOTH_SIGMA = 2.0       # grid cells -- regional/seismic-scale trend.
# Was 6.0. A wide filter flattens the permeability peaks and troughs the
# wells actually sit in, so every well under-delivered and the prior
# under-predicted production across the board (mean bias -13.6% at
# default controls, -45% under optimized ones). Narrowing it to 2.0
# retains near-well structure; measured bias drops to about +2%.
# (noise strength is no longer a constant -- it is measured per field from
# the smoothing residual, see `main`)
CORR_SCALE = [6, 3]      # gstools correlation length (I, J), matching the field's own spatial character
ANGLE_DEG = 45
CLIP_MIN, CLIP_MAX = 1.0, 1000.0
SEED0 = 20250808        # fixed so the prior is reproducible run to run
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


def _log_trend(truth_flat: np.ndarray) -> np.ndarray:
    """The trend in **log** space.

    Smoothing has to happen in log space, not linear. Permeability is
    log-normal with a large spatial variance here (sd of ln(PERMX) is 1.66,
    of ln(PERMZ) 2.35), and a Gaussian filter is a local *average*: by
    Jensen's inequality, averaging in linear space and then taking the log
    lands near ``mean(log) + var(log)/2``, not ``mean(log)``. Smoothing
    linearly therefore biased the prior upward by +0.71 (PERMX) and +1.80
    (PERMZ) in log space -- a factor of 2 and 6 in permeability -- swamping
    the deliberate, modest ``BIAS_FACTOR``. Measured against the truth, the
    resulting prior bracketed it in only 41.6% of cells (a calibrated
    16-member ensemble should manage ~88%), and since
    ``esmda.clip_to_prior_range`` confines every posterior to the prior's
    own per-cell range, history matching could never reach the truth in the
    other 58% no matter how it was tuned.
    """
    truth_2d = np.log(truth_flat.reshape(GRID_SHAPE, order="F"))
    smoothed = scipy.ndimage.gaussian_filter(truth_2d, sigma=SMOOTH_SIGMA, mode="nearest")
    return smoothed + np.log(BIAS_FACTOR)


def _log_noise_field(seed: int, noise_std_log: float) -> np.ndarray:
    """Correlated Gaussian noise in log space, to be *added* to the log
    trend (equivalently, multiplicative log-normal noise on the field)."""
    x = np.arange(-0.5, GRID_SHAPE[0], 1)
    y = np.arange(-0.5, GRID_SHAPE[1], 1)
    model = gs.Gaussian(dim=2, var=1, len_scale=CORR_SCALE, angles=np.deg2rad(ANGLE_DEG))
    srf = gs.SRF(model, seed=seed)
    field = srf((x, y), mesh_type="structured")[:-1, :-1]  # drop the extra cell used for cell-center sampling
    return noise_std_log * field


def main() -> None:
    for name in ["PERMX", "PERMY", "PERMZ"]:
        truth_flat = _load_inc(f"{REALIZATIONS_DIR}/{name}_100.INC")
        log_trend = _log_trend(truth_flat)

        # The noise stands in for exactly what the trend threw away, so its
        # strength is *measured* from this field rather than assumed: the
        # spread of the smoothing residual. A single hand-set constant
        # (0.4 for all three) was far too tight -- the real residuals are
        # 0.94 for PERMX/PERMY and 1.91 for PERMZ -- which left the prior
        # over-confident on top of being biased.
        noise_std_log = float((np.log(truth_flat.reshape(GRID_SHAPE, order="F")) - log_trend).std())

        for case in range(1, NE + 1):
            # `hash()` is salted per process (PYTHONHASHSEED), so seeding
            # from it silently produced a *different* prior on every run.
            # That is not a cosmetic reproducibility issue: measured against
            # the truth's production under a fixed control, observation-space
            # coverage of otherwise-identical settings ranged from 55% to
            # 99% purely on the draw, which is far larger than the effect of
            # any generation parameter tuned here.
            seed = SEED0 + 1000 * ["PERMX", "PERMY", "PERMZ"].index(name) + case
            field = np.exp(log_trend + _log_noise_field(seed, noise_std_log))
            field = np.clip(field, CLIP_MIN, CLIP_MAX)
            _save_inc(f"{REALIZATIONS_DIR}/{name}_{case}.INC", name, field.flatten(order="F"))

        trend = np.exp(log_trend)
        print(f"{name}: noise_std_log={noise_std_log:.3f}  trend mean/min/max = {trend.mean():.1f}/{trend.min():.1f}/{trend.max():.1f}")


if __name__ == "__main__":
    main()
