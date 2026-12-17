#!/usr/bin/env python3
"""Held-out *in-family* synthetic truth for the single-PERM study.

`generate_singleperm_prior_t1.py` deliberately leaves the truth real: the
prior is forced to PERMZ = 0.22*PERMX while truth 1's own field keeps its
actual ratio (measured 0.30), and its log-PERMX spread sits +2.7 sd above
any prior member. That was an intentional "honest test of the
approximation", but it means the prior *cannot* represent the truth no
matter what it learns -- a structural bias sitting underneath every
assimilation result.

This writes case 201 instead: the same generative recipe as the prior pool
(`generate_study_priors.build_prior`, whose seed is per-case, so row 201 is
a genuine held-out draw and rows 1-50 are untouched), with the *same* tie
applied -- PERMY := PERMX, PERMZ := 0.22 * PERMX. Truth and prior then come
from one family, which is what a twin experiment requires.

Writes:
  studies/truth_1_singleperm/PERM{X,Y,Z}_201.INC
  studies/truth_1_singleperm/perfect_synth/PERM{X,Y,Z}_1.INC  (perfect case)

Run from the repo root:
    python3 data/SPE10_CLRM/generate_singleperm_synth_truth_t1.py
"""
from __future__ import annotations

import os

import generate_study_priors as sp

TRUTH_ID = 1
SYNTHETIC_CASE = 201
PERMZ_FACTOR = 0.22          # must match generate_singleperm_prior_t1.PERMZ_FACTOR
OUT = f"{sp.OUT_ROOT}/truth_1_singleperm"


def main() -> None:
    os.makedirs(f"{OUT}/perfect_synth", exist_ok=True)
    sp.NE = SYNTHETIC_CASE   # build_prior loops range(1, NE+1); we keep only the last

    truth_2d = sp.build_truth("PERMX", sp.SHIFTS[TRUTH_ID])
    priors, noise_std = sp.build_prior(truth_2d, "PERMX", TRUTH_ID)
    permx = priors[SYNTHETIC_CASE - 1].flatten(order="F")

    for name, field in (("PERMX", permx), ("PERMY", permx), ("PERMZ", PERMZ_FACTOR * permx)):
        sp._save_inc(f"{OUT}/{name}_{SYNTHETIC_CASE}.INC", name, field)
        sp._save_inc(f"{OUT}/perfect_synth/{name}_1.INC", name, field)

    print(f"wrote synthetic truth case {SYNTHETIC_CASE} to {OUT} (noise={noise_std:.2f})")
    print(f"PERMY := PERMX, PERMZ := {PERMZ_FACTOR} * PERMX -- same family as the prior pool")


if __name__ == "__main__":
    main()
