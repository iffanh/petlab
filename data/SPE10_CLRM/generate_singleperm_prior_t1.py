#!/usr/bin/env python3
"""Build a single-uncertain-field variant of truth 1's real prior: PERMY is
tied exactly to PERMX (PERMY := PERMX) and PERMZ to a fixed multiple of it
(PERMZ := 0.22 * PERMX, the empirical mean PERMZ/PERMX ratio measured
directly from truth 1's real fields), instead of three independently
sampled/assimilated fields.

Rationale (see docs/CLRM_STUDY.md): truth 1's real PERMY is *exactly* equal
to PERMX (correlation 1.0, ratio std 0.000, checked directly against
PERMX_100.INC/PERMY_100.INC). The current 3-independent-field prior wastes
ES-MDA's already-scarce observations-per-member budget correcting PERMY as
if it carried independent information it doesn't have. PERMZ/PERMX is not
constant (mean 0.222, std 0.211) so tying it is a real approximation, not a
free simplification like PERMY -- accepted deliberately to test whether
cutting ES-MDA down to one truly-uncertain field changes the systematic
degradation documented in the study.

The *truth* itself is left untouched: it already satisfies PERMY=PERMX
exactly, and keeps its own real, non-constant PERMZ/PERMX relationship --
only the prior ensemble's realizations are regenerated this way, so any
remaining PERMZ mismatch stays a genuine, honest test of the approximation
rather than being hidden by also forcing the truth to comply.

Writes data/SPE10_CLRM/studies/truth_1_singleperm/PERM{X,Y,Z}_{1..50}.INC
(derived prior pool), PERM{X,Y,Z}_100.INC (untouched copy of truth 1's real
truth field), and perfect/PERM{X,Y,Z}_1.INC (untouched copy, for the
perfect-information case, which optimizes directly on the real truth field
regardless of what the prior/ensemble assumes).

Run from the repo root:
    python3 data/SPE10_CLRM/generate_singleperm_prior_t1.py
"""

from __future__ import annotations

import os
import shutil

import generate_study_priors as sp

NE = 50
PERMZ_FACTOR = 0.22
SRC = f"{sp.OUT_ROOT}/truth_1"
OUT = f"{sp.OUT_ROOT}/truth_1_singleperm"


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(f"{OUT}/perfect", exist_ok=True)

    for case in list(range(1, NE + 1)) + [100]:
        permx = sp._load_inc(f"{SRC}/PERMX_{case}.INC")
        sp._save_inc(f"{OUT}/PERMX_{case}.INC", "PERMX", permx)
        if case == 100:
            # truth stays real -- copy its own actual PERMY/PERMZ, untouched
            shutil.copy(f"{SRC}/PERMY_{case}.INC", f"{OUT}/PERMY_{case}.INC")
            shutil.copy(f"{SRC}/PERMZ_{case}.INC", f"{OUT}/PERMZ_{case}.INC")
        else:
            sp._save_inc(f"{OUT}/PERMY_{case}.INC", "PERMY", permx)
            sp._save_inc(f"{OUT}/PERMZ_{case}.INC", "PERMZ", permx * PERMZ_FACTOR)

    for stem in ("PERMX", "PERMY", "PERMZ"):
        shutil.copy(f"{SRC}/perfect/{stem}_1.INC", f"{OUT}/perfect/{stem}_1.INC")

    print(f"wrote {NE} prior realizations + truth (case 100) to {OUT}")
    print(f"PERMY := PERMX (tied exactly), PERMZ := {PERMZ_FACTOR} * PERMX (prior only -- truth kept real)")


if __name__ == "__main__":
    main()
