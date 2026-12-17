#!/usr/bin/env python3
"""Emit the config matrix for SPE1's open-loop vs closed-loop study --
same four-case design as examples/optimization/spe10/make_study_configs.py
(see its docstring for the full rationale), adapted for SPE1's much
simpler setup: one truth (the deterministic Odeh textbook values, already
embedded in SPE1_CLRM.json's "truth" block -- no realization files or a
prior-generation script needed, since every uncertain parameter here is a
scalar `SingleValue`/`Normal`, not a spatial field), and no localization
(SPE1's history-matching config has no `localization_radius`, so ES-MDA
runs the PLSR-reduced path -- there is no spatial location to localize by
for a scalar parameter, see `historymatch/data.py`'s note on this).

  perfect   optimize directly on the exact truth values (Ne=1, prior's
            parameters replaced by the truth block's Constant values).
            Warm-started from openloop's solution once that exists, for
            the same reason SPE10's does -- see that script's docstring.
            Must run *after* openloop.

  openloop  optimize all 6 controls once on the prior, apply for the
            whole horizon, never update.

  noassim   re-optimize each of the 3 stages' controls, but never
            assimilate -- the control case that isolates the
            receding-horizon-structure-alone effect from assimilation.

  closed    the full loop, repeated over SEEDS (only `closed` draws
            observation perturbations, so only it needs repeating -- see
            SPE10's script for why openloop/perfect/noassim don't).

Matched optimizer budget: closed spends up to 150 evaluations x 3 stages =
450 total; openloop/perfect get a budget in one shot instead of split
across stages (openloop: MATCHED_BUDGET; perfect: PERFECT_BUDGET, larger
again since its "ensemble" is a single member and so cheap per evaluation).

Run from the repo root:
    python3 examples/optimization/spe1/make_study_configs.py
"""

from __future__ import annotations

import copy
import json
import os

BASE = "data/SPE1_Ensemble/SPE1_CLRM.json"
STUDIES = "data/SPE1_Ensemble/studies"
CONFIG_DIR = f"{STUDIES}/configs"
OUT_ROOT = "simulations/clrm/spe1_study"

TRUTHS = [1]  # SPE1 has one truth: the deterministic Odeh textbook values
SEEDS = [1, 2, 3]
MATCHED_BUDGET = 450
MATCHED_MAX_ITER = 120
PERFECT_BUDGET = 900
PERFECT_MAX_ITER = 200


def _single_stage(cfg: dict) -> None:
    """Collapse to one stage covering every control: optimize once, apply
    for the whole horizon -- same helper as SPE10's script."""
    n = len(cfg["prior"]["controls"])
    last = cfg["stages"][-1]["checkpoint_years"]
    cfg["stages"] = [{"checkpoint_years": last, "control_indices": list(range(n))}]


def _budget(cfg: dict, budget: int, max_iter: int) -> None:
    p = cfg["prior"]["optimization"]["parameters"]
    p["options"]["budget"] = budget
    p["maxIter"] = max_iter


def _openloop_solution(truth: int) -> list[float] | None:
    """Open-loop's chosen controls for this truth, if it has been run."""
    path = f"{OUT_ROOT}/openloop_t{truth}/clrm_result.json"
    if not os.path.exists(path):
        return None
    return json.load(open(path))["stages"][0]["x_best"]


def build(truth: int, case: str, seed: int | None) -> tuple[str, dict]:
    cfg = json.load(open(BASE))

    name = f"{case}_t{truth}" + (f"_s{seed}" if seed is not None else "")
    cfg["Name"] = f"SPE1_{name}"
    cfg["output_dir"] = f"{OUT_ROOT}/{name}"

    # The shipped demo's WGOR:PROD<=40 robust inequality constraint
    # destabilized this study badly: it made stage 2 (final ~3.3y of the
    # 10-year horizon, where GOR climbs toward breakthrough) infeasible for
    # the entire search in some ensembles, crashing DFTR outright in two
    # runs (noassim_t1, closed_t1_s3 -- see docs/CLRM_STUDY_SPE1.md) and
    # forcing early "restoration failed" termination with almost no real
    # search in a third (closed_t1_s1's stages 1-2, 23 and 6 evaluations
    # against a budget of 150). Stripped here rather than in
    # SPE1_CLRM.json itself, which stays the original constrained demo for
    # anyone using it standalone -- this is a study-only baseline choice.
    cfg["prior"]["optimization"]["parameters"]["constraints"] = {}

    hm = cfg["prior"]["historymatching"]
    hm["seed"] = seed
    hm["assimilate"] = case == "closed"

    if case == "perfect":
        # the "ensemble" is one member: the exact truth values
        cfg["prior"]["parameters"] = copy.deepcopy(cfg["truth"]["parameters"])
        cfg["prior"]["Ne"] = 1
        cfg["prior"]["n_parallel"] = 1
        _single_stage(cfg)
        _budget(cfg, PERFECT_BUDGET, PERFECT_MAX_ITER)
        warm = _openloop_solution(truth)
        if warm is not None:
            for control, value in zip(cfg["prior"]["controls"], warm):
                control["Default"] = float(value)
        else:
            print(f"  note: openloop_t{truth} not run yet -- perfect_t{truth} will cold start;"
                  f" regenerate configs after it finishes")
    elif case == "openloop":
        _single_stage(cfg)
        _budget(cfg, MATCHED_BUDGET, MATCHED_MAX_ITER)
    # noassim / closed: unchanged 3-stage receding horizon

    return name, cfg


def main() -> None:
    os.makedirs(CONFIG_DIR, exist_ok=True)
    rows = []
    for truth in TRUTHS:
        for case in ("perfect", "openloop", "noassim"):
            name, cfg = build(truth, case, None)
            json.dump(cfg, open(f"{CONFIG_DIR}/{name}.json", "w"), indent=4)
            rows.append((name, cfg))
        for seed in SEEDS:
            name, cfg = build(truth, "closed", seed)
            json.dump(cfg, open(f"{CONFIG_DIR}/{name}.json", "w"), indent=4)
            rows.append((name, cfg))

    print(f"wrote {len(rows)} configs to {CONFIG_DIR}\n")
    print(f"{'config':<16}{'Ne':>4}{'stages':>8}{'budget':>8}{'assim':>7}{'seed':>6}")
    print("-" * 50)
    for name, cfg in rows:
        hm = cfg["prior"]["historymatching"]
        print(f"{name:<16}{cfg['prior']['Ne']:>4}{len(cfg['stages']):>8}"
              f"{cfg['prior']['optimization']['parameters']['options']['budget']:>8}"
              f"{str(hm['assimilate']):>7}{str(hm['seed']):>6}")


if __name__ == "__main__":
    main()
