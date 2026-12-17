#!/usr/bin/env python3
"""Generate one held-out "synthetic truth" realization for the Ne=200
in-family self-consistency test: the exact same recipe (trend, noise model,
seed scheme) as generate_ne200_prior_t1.py's 200-member prior, extended by
one more case number (201) that was never drawn into that prior -- so it's
a genuine held-out sample from the ensemble's own generative family,
unlike the real SPE10 truth (actual reservoir heterogeneity, not a draw
from this Gaussian-noise-on-a-trend model).

Writes data/SPE10_CLRM/studies/truth_1_ne200/PERM{X,Y,Z}_201.INC.

Run from the repo root:
    python3 data/SPE10_CLRM/generate_ne200_synthetic_truth_t1.py
"""
from __future__ import annotations

import generate_study_priors as sp

TRUTH_ID = 1
SYNTHETIC_CASE = 201
OUT = f"{sp.OUT_ROOT}/truth_1_ne200"


def main() -> None:
    sp.NE = SYNTHETIC_CASE  # build_prior loops range(1, NE+1); we only keep the last one
    shift = sp.SHIFTS[TRUTH_ID]
    for name in ["PERMX", "PERMY", "PERMZ"]:
        truth_2d = sp.build_truth(name, shift)
        priors, noise_std = sp.build_prior(truth_2d, name, TRUTH_ID)
        field = priors[SYNTHETIC_CASE - 1]  # case N is the (N-1)th row
        sp._save_inc(f"{OUT}/{name}_{SYNTHETIC_CASE}.INC", name, field.flatten(order="F"))
        print(f"{name}_{SYNTHETIC_CASE}: noise={noise_std:.2f}")


if __name__ == "__main__":
    main()
