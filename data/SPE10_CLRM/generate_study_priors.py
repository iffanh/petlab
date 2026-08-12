#!/usr/bin/env python3
"""Build several (truth, prior) pairs for the open-loop vs closed-loop study.

Why more than one truth
-----------------------
Every result so far comes from a single truth field (SPE10 layer,
``PERMX_100.INC``). Repeating a study with different ES-MDA seeds samples the
assimilation noise; it says nothing about whether a conclusion survives a
different reservoir. Truth-to-truth variation is very plausibly the larger
effect, so a claim about closed-loop value needs more than one.

How the extra truths are made
-----------------------------
The repo has exactly one SPE10 field, so the others are **cyclic shifts** of
it. A shift preserves the histogram exactly and the variogram almost exactly,
keeps the real channel geometry (rather than substituting a smooth Gaussian
surrogate), and genuinely changes which geology each well sits in -- which is
what makes it a different problem.

Two honest caveats:

* A shift wraps, so each truth has one seam where the field is discontinuous.
  Away from the wells this matters little, and no well is placed near a seam.
* These are not independent draws from the SPE10 process. They share the same
  underlying image, so they are pseudo-replicates: good enough to show a
  result is not an artifact of one well/geology alignment, not good enough to
  quote a population variance over reservoirs.

Rotations and mirrors are deliberately *not* used: the five-spot well pattern
is symmetric under both, so they would map the problem onto itself with the
producers merely relabelled -- a different-looking field but an identical
optimization.

Each truth gets its own prior built by exactly the recipe in
``generate_prior_realizations.py`` (log-space trend at ``SMOOTH_SIGMA``, noise
measured from that truth's own smoothing residual, one calibrated level
multiplier), so no pair is privileged.

Writes ``data/SPE10_CLRM/studies/truth_<k>/`` with ``PERM{X,Y,Z}_100.INC``
(the truth) and ``PERM{X,Y,Z}_{1..NE}.INC`` (its prior).

Run from the repo root:
    python3 data/SPE10_CLRM/generate_study_priors.py
"""

from __future__ import annotations

import os

import numpy as np
import gstools as gs
import scipy.ndimage

GRID_SHAPE = (60, 60)
NE = 50
BIAS_FACTOR = 1.15       # calibrated for SMOOTH_SIGMA=2; the 3.0 used at
# sigma=18 compensated for a 432 m filter destroying the flow-carrying
# channels. A 48 m filter leaves them intact, so the level needs almost no
# correction and 3.0 would badly over-shoot.
SMOOTH_SIGMA = 2.0       # 48 m. Chosen deliberately as the *informative*
# prior (trend R^2 ~0.88 against the truth) to give closed-loop its best
# case, not as a defensible seismic trend -- 48 m is far finer than seismic
# resolves on a 1440 m domain, so the prior is handed most of the answer up
# front. Read any closed-loop gain measured here as an upper bound. The
# seismic-plausible setting is SMOOTH_SIGMA=18 with BIAS_FACTOR=3.0
# (R^2 0.44); see docs/CLRM_STUDY.md for when to prefer it.
CORR_SCALE = [6, 3]
ANGLE_DEG = 45
CLIP_MIN, CLIP_MAX = 1.0, 1000.0
SEED0 = 20250808
SRC = "data/SPE10_CLRM/realizations"
OUT_ROOT = "data/SPE10_CLRM/studies"

# (I, J) cyclic shifts. truth_1 is the original field, so every earlier result
# remains directly comparable. The rest are chosen to move the seam well away
# from the wells at (30,30), (6,6), (55,6), (6,55), (55,55).
SHIFTS = {1: (0, 0), 2: (20, 13), 3: (37, 28), 4: (13, 41)}


def _load_inc(path: str) -> np.ndarray:
    with open(path) as f:
        tokens = f.read().split()
    if tokens and tokens[0][0].isalpha():
        tokens = tokens[1:]
    if "/" in tokens:
        tokens = tokens[: tokens.index("/")]
    return np.array([float(t) for t in tokens])


def _save_inc(path: str, keyword: str, flat_values: np.ndarray) -> None:
    with open(path, "w") as f:
        f.write(f"{keyword}\n")
        for v in flat_values:
            f.write(f"{v:.6f}\n")
        f.write("/\n")


def build_truth(name: str, shift: tuple[int, int]) -> np.ndarray:
    field = _load_inc(f"{SRC}/{name}_100.INC").reshape(GRID_SHAPE, order="F")
    return np.roll(field, shift, axis=(0, 1))


def build_prior(truth_2d: np.ndarray, name: str, truth_id: int) -> tuple[np.ndarray, float]:
    # `wrap`, not `nearest`: the extra truths are cyclic shifts, and a wrapped
    # filter commutes with a cyclic shift. That makes the trend of a shifted
    # truth exactly the shifted trend, so every truth is handed the *same*
    # amount of information (identical R^2) and the truths differ only in
    # which geology each well sits in. With `nearest` the edge extension
    # differs per shift and R^2 drifted from 0.53 to 0.38, i.e. some truths
    # would have been quietly harder than others.
    log_trend = scipy.ndimage.gaussian_filter(
        np.log(truth_2d), sigma=SMOOTH_SIGMA, mode="wrap"
    ) + np.log(BIAS_FACTOR)
    noise_std_log = float((np.log(truth_2d) - log_trend).std())

    x = np.arange(-0.5, GRID_SHAPE[0], 1)
    y = np.arange(-0.5, GRID_SHAPE[1], 1)
    fields = []
    for case in range(1, NE + 1):
        # truth_id enters the seed so different truths get independent noise
        seed = SEED0 + 100_000 * (truth_id - 1) + 1000 * ["PERMX", "PERMY", "PERMZ"].index(name) + case
        model = gs.Gaussian(dim=2, var=1, len_scale=CORR_SCALE, angles=np.deg2rad(ANGLE_DEG))
        noise = gs.SRF(model, seed=seed)((x, y), mesh_type="structured")[:-1, :-1]
        fields.append(np.clip(np.exp(log_trend + noise_std_log * noise), CLIP_MIN, CLIP_MAX))
    return np.array(fields), noise_std_log


def main() -> None:
    for truth_id, shift in SHIFTS.items():
        out = f"{OUT_ROOT}/truth_{truth_id}"
        os.makedirs(out, exist_ok=True)
        summary = []
        for name in ["PERMX", "PERMY", "PERMZ"]:
            truth_2d = build_truth(name, shift)
            _save_inc(f"{out}/{name}_100.INC", name, truth_2d.flatten(order="F"))

            priors, noise_std = build_prior(truth_2d, name, truth_id)
            for case, field in enumerate(priors, start=1):
                _save_inc(f"{out}/{name}_{case}.INC", name, field.flatten(order="F"))

            lt = np.log(truth_2d)
            trend = scipy.ndimage.gaussian_filter(lt, SMOOTH_SIGMA, mode="wrap")
            r2 = np.corrcoef(trend.ravel(), lt.ravel())[0, 1] ** 2
            summary.append(f"{name} noise={noise_std:.2f} R2={r2:.2f}")
        print(f"truth_{truth_id} shift={shift}: " + "  ".join(summary))


if __name__ == "__main__":
    main()
