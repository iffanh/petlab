"""Seed the `perfect_v3*` configs from the best control vector any
uncertainty-aware run of the same arm actually achieved.

Why not start `perfect` from the nominal x0 (150/300)? `perfect` is meant to
be an *upper bound*: the NPV attainable if the truth were known. A
derivative-free optimiser on this highly multi-modal problem can easily land
in a worse basin than the closed-loop runs found, which would produce the
nonsense of "perfect information is worth less than partial information" --
an artefact of the optimiser, not a property of the problem. Starting from
the best known solution makes `perfect >= best-known` true by construction,
so whatever it adds on top is genuine value of information.

Feasibility matters for the constrained arms: a run whose *realised* truth
trajectory violates the constraint is not a solution, so it is not used as a
seed unless nothing feasible exists (reported loudly if so).

Run with no arguments to seed all three arms; it rewrites the `Default`
fields of `perfect_v3{,c,d}.json` in place.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

BASE = "simulations/clrm/study"
CFG = "data/SPE10_CLRM/studies/configs"
ARMS = {"": "unconstrained", "c": "per-well capped", "d": "demanding (VaR)",
        "e": "demanding (CVaR)"}


def candidates(suffix: str) -> list[str]:
    names = [f"openloop_v3{suffix}", f"noassim_v3{suffix}"]
    names += [f"closed_v3{suffix}_s{s}" for s in range(1, 11)]
    return [n for n in names if os.path.isfile(f"{BASE}/{n}/clrm_result.json")]


def truth_vector(run: str, key: str) -> np.ndarray | None:
    d = f"{BASE}/{run}/final/truth/results/summary"
    if not os.path.isdir(d):
        return None
    cases = os.listdir(d)
    path = f"{d}/{cases[0]}/{key}.npy"
    return np.load(path) if os.path.isfile(path) else None


def feasible(run: str, constraints: dict) -> tuple[bool, str]:
    """Check the *realised* truth trajectory against each constraint."""
    notes = []
    ok = True
    for key, spec in constraints.items():
        v = truth_vector(run, key)
        if v is None:
            return False, f"{key}: no truth vector"
        limit = float(spec["value"])
        if spec.get("minimum"):
            got = float(v[-1])
            good = got >= limit
        else:
            got = float(np.max(v))
            good = got <= limit
        ok &= good
        notes.append(f"{key}={got:,.4g}{'' if good else ' VIOLATED'}")
    return ok, "; ".join(notes) if notes else "no constraints"


def main() -> int:
    rc = 0
    for suffix, label in ARMS.items():
        cfg_path = f"{CFG}/perfect_v3{suffix}.json"
        cfg = json.load(open(cfg_path))
        constraints = cfg["prior"]["optimization"]["parameters"]["constraints"]

        rows = []
        for run in candidates(suffix):
            res = json.load(open(f"{BASE}/{run}/clrm_result.json"))
            npv = float(res["final_truth_objective"])
            ok, note = feasible(run, constraints)
            rows.append((npv, ok, run, res["applied_controls"], note))
        if not rows:
            print(f"[{label}] no completed runs -- leaving x0 unchanged")
            rc = 1
            continue

        rows.sort(key=lambda r: -r[0])
        feas = [r for r in rows if r[1]]
        pick = feas[0] if feas else rows[0]
        if not feas:
            print(f"[{label}] WARNING: no run satisfies the constraint on the "
                  f"truth; seeding from the best infeasible point")
            rc = 1

        print(f"[{label}] candidates:")
        for npv, ok, run, _, note in rows:
            mark = "<-- seed" if run == pick[2] else ""
            print(f"    {run:<18} NPV={npv:>14,.0f} {'feasible' if ok else 'INFEASIBLE':<10} {note} {mark}")

        controls = pick[3]
        ctrl_defs = cfg["prior"]["controls"]
        if len(controls) != len(ctrl_defs):
            print(f"[{label}] ERROR: {len(controls)} controls vs {len(ctrl_defs)} slots")
            rc = 1
            continue
        for c, val in zip(ctrl_defs, controls):
            lo, hi = float(c["lb"]), float(c["ub"])
            c["Default"] = min(max(float(val), lo), hi)
        json.dump(cfg, open(cfg_path, "w"), indent=2)
        print(f"[{label}] seeded perfect_v3{suffix} from {pick[2]} "
              f"(NPV {pick[0]:,.0f})\n")
    return rc


if __name__ == "__main__":
    sys.exit(main())
