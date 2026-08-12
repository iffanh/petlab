#!/usr/bin/env python3
"""Emit the config matrix for the open-loop vs closed-loop study.

Four cases per truth, designed so that each comparison isolates one thing:

  perfect   optimize directly on the truth field itself. Not achievable in
            practice -- it is the upper bound, and it turns an uninterpretable
            "+4.8%" into "closed-loop captured X% of the gap between knowing
            nothing and knowing everything".

            A bound is only a bound if it is actually converged, and at a
            matched budget it was not: optimizing 25 controls on a *single*
            realization is a rougher problem than optimizing the 50-member
            mean, and DFTR -- a model-based method -- did visibly worse on
            it. On truth 1 the "perfect" run reached 6.15e8 while open-loop's
            controls delivered 6.79e8 on that same truth, i.e. the bound was
            beaten by the thing it is supposed to bound. So this case is
            warm-started from the open-loop solution (guaranteeing it starts
            no worse) and given a much larger budget, which is cheap because
            its ensemble is a single member. It must therefore run *after*
            openloop for the same truth.

  openloop  optimize all controls once on the prior, apply for the whole
            horizon, never update. The baseline.

  noassim   re-optimize the remaining controls at every stage, but never
            assimilate. This is the control case: a closed-loop run both
            re-optimizes on a receding horizon *and* assimilates, so without
            this the two cannot be told apart.

  closed    the full loop.

Two design choices that matter:

* **Matched optimizer budget.** A five-stage closed-loop run spent 202
  simulator evaluations; a single open-loop optimization at the old setting
  spent 40. Comparing them would partly measure "closed-loop searched five
  times harder", so `openloop` and `perfect` get the whole 202 in one go.
  The baseline must therefore come from a dedicated `openloop` run, *not*
  from stage 0 of a closed-loop run -- that stage only had a fifth of the
  budget.

* **Pairing.** `perfect`, `openloop` and `noassim` involve no ES-MDA and are
  deterministic, so they need one run each per truth. Only `closed` draws
  observation perturbations, so only it is repeated over seeds. Using the
  same seeds for every truth pairs the comparison and removes that variance
  from the differences.

Run from the repo root:
    python3 examples/optimization/spe10/make_study_configs.py
"""

from __future__ import annotations

import json
import os
import shutil

BASE = "data/SPE10_CLRM/SPE10_CLRM_v4.json"
STUDIES = "data/SPE10_CLRM/studies"
CONFIG_DIR = f"{STUDIES}/configs"
OUT_ROOT = "simulations/clrm/study"

TRUTHS = [1, 2, 3, 4]
SEEDS = [1, 2, 3]
MATCHED_BUDGET = 202      # what a five-stage closed-loop run actually spends
MATCHED_MAX_ITER = 60     # high enough that the budget is what binds
PERFECT_BUDGET = 800      # the bound is not budget-matched on purpose; 1
PERFECT_MAX_ITER = 150    # simulation per evaluation makes this cheap


def _point_at(block: dict, realdir: str) -> None:
    for p in block["parameters"]:
        stem = p["Name"].lstrip("$").replace("ARR", "")
        p["Distribution"]["parameters"]["prefix"] = f"{realdir}/{stem}_"


def _single_stage(cfg: dict) -> None:
    """Collapse to one stage covering every control: optimize once, apply for
    the whole horizon."""
    n = len(cfg["prior"]["controls"])
    last = cfg["stages"][-1]["checkpoint_years"]
    cfg["stages"] = [{"checkpoint_years": last, "control_indices": list(range(n))}]


def _budget(cfg: dict, budget: int, max_iter: int) -> None:
    params = cfg["optimization"]["parameters"] if "optimization" in cfg else None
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
    realdir = f"{STUDIES}/truth_{truth}"

    name = f"{case}_t{truth}" + (f"_s{seed}" if seed is not None else "")
    cfg["Name"] = f"SPE10_{name}"
    cfg["output_dir"] = f"{OUT_ROOT}/{name}"
    _point_at(cfg["truth"], realdir)

    hm = cfg["prior"]["historymatching"]
    hm["seed"] = seed
    hm["assimilate"] = case == "closed"

    if case == "perfect":
        # the "ensemble" is one member: the truth field itself
        pi_dir = f"{realdir}/perfect"
        os.makedirs(pi_dir, exist_ok=True)
        for stem in ("PERMX", "PERMY", "PERMZ"):
            shutil.copy(f"{realdir}/{stem}_100.INC", f"{pi_dir}/{stem}_1.INC")
        _point_at(cfg["prior"], pi_dir)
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
        _point_at(cfg["prior"], realdir)
        _single_stage(cfg)
        _budget(cfg, MATCHED_BUDGET, MATCHED_MAX_ITER)
    else:  # noassim / closed -- the five-stage receding horizon, unchanged
        _point_at(cfg["prior"], realdir)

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
    print(f"{'config':<18}{'Ne':>4}{'stages':>8}{'budget':>8}{'assim':>7}{'seed':>6}")
    print("-" * 52)
    for name, cfg in rows:
        hm = cfg["prior"]["historymatching"]
        print(f"{name:<18}{cfg['prior']['Ne']:>4}{len(cfg['stages']):>8}"
              f"{cfg['prior']['optimization']['parameters']['options']['budget']:>8}"
              f"{str(hm['assimilate']):>7}{str(hm['seed']):>6}")


if __name__ == "__main__":
    main()
