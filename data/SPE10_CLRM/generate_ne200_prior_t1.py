#!/usr/bin/env python3
"""Build a 200-member prior for truth 1, reusing generate_study_priors.py's
exact recipe (same trend, same noise model, same seed scheme) with NE bumped
from 50 to 200.

One-off support for the single-stage Ne=200 assimilation test in
docs/CLRM_STUDY.md SS6 ("max_observation_times -- do not raise it without
raising Ne"): a cheap (~1h) check of whether a larger ensemble alone changes
the sign of history matching's effect, before committing to the full
45-observations-per-group + Ne~=225 study that section treats as an
unconfirmed hypothesis.

Writes data/SPE10_CLRM/studies/truth_1_ne200/PERM{X,Y,Z}_{1..200}.INC and
copies the truth's own PERM{X,Y,Z}_100.INC alongside them.

Run from the repo root:
    python3 data/SPE10_CLRM/generate_ne200_prior_t1.py
"""

from __future__ import annotations

import os
import shutil

import generate_study_priors as sp

NE = 200
TRUTH_ID = 1
OUT = f"{sp.OUT_ROOT}/truth_1_ne200"


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    sp.NE = NE  # build_prior reads the module-level NE
    shift = sp.SHIFTS[TRUTH_ID]
    summary = []
    for name in ["PERMX", "PERMY", "PERMZ"]:
        truth_2d = sp.build_truth(name, shift)
        shutil.copy(f"data/SPE10_CLRM/studies/truth_1/{name}_100.INC", f"{OUT}/{name}_100.INC")

        priors, noise_std = sp.build_prior(truth_2d, name, TRUTH_ID)
        for case, field in enumerate(priors, start=1):
            sp._save_inc(f"{OUT}/{name}_{case}.INC", name, field.flatten(order="F"))
        summary.append(f"{name} noise={noise_std:.2f}")
    print(f"truth_1_ne200: wrote {NE} realizations x 3 fields to {OUT}: " + "  ".join(summary))


if __name__ == "__main__":
    main()
