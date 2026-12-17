"""Run the toy CLRM study: openloop / noassim / closed, crossed with
unconstrained / capped / demanding-VaR / demanding-CVaR -- the toy-model
analog of the SPE10 v3 study (docs/CLRM_STUDY.md 17-18), at real sample
sizes since each run costs seconds rather than hours.

    python examples/voi_toy/run_clrm_study.py [--truths 100] [--workers 60]

Writes one JSON per (mode, arm) combination to
``examples/voi_toy/results/clrm_<mode>_<arm>.json``, each holding the
per-truth results (NPV, applied controls, per-stage feasibility/margin
diagnostics) plus summary statistics.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from clrm_toy import run_arm, ToyCLRMConfig  # noqa: E402
from toy_model import sample_prior  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
MODES = ("openloop", "noassim", "closed")
ARMS = ("unconstrained", "capped", "demanding_var", "demanding_cvar")


def _one(args):
    mode, arm, truth, cfg_d, seed = args
    cfg = ToyCLRMConfig(**cfg_d)
    return run_arm(mode, arm, truth, cfg, seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--truths", type=int, default=100)
    ap.add_argument("--ensemble", type=int, default=100)
    ap.add_argument("--workers", type=int, default=60)
    ap.add_argument("--starts", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--arms", default=",".join(ARMS),
                    help="comma-separated subset of arms to run (default: all)")
    ap.add_argument("--modes", default=",".join(MODES),
                    help="comma-separated subset of modes to run (default: all)")
    args = ap.parse_args()
    arms = tuple(args.arms.split(","))
    modes = tuple(args.modes.split(","))

    cfg = ToyCLRMConfig(n_ensemble=args.ensemble, n_starts=args.starts)
    cfg_d = cfg.__dict__

    rng = np.random.default_rng(args.seed)
    truths = sample_prior(args.truths, rng, width=1.0)

    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()

    # Stable, not Python's hash() -- that randomizes per-process by default,
    # so a formula built on hash(...) reproduces nothing in a later re-run
    # even with the same --seed. zlib.crc32 is deterministic across runs
    # and interpreters.
    #
    # Deliberately NOT a function of `mode`. It used to be
    # (`_tag(mode, arm)`), which meant openloop/noassim/closed each drew a
    # *different* 100-member ensemble for the supposedly-same truth, and used
    # different optimizer multi-start points even at stage 0 -- confounding
    # every "structure" (noassim-openloop) comparison with pure ensemble-draw
    # variation that has nothing to do with receding-horizon structure.
    # Verified directly: forcing openloop and noassim to share a seed made
    # their policies bit-identical (diff ~1e-7, floating point only) where
    # they'd previously differed by up to the full control range on some
    # truths. `arm` stays in the tag so different arms still get independent
    # ensemble draws for the same truth index.
    import zlib
    def _tag(arm):
        return zlib.crc32(arm.encode()) % 97
    jobs = [(mode, arm, truths[i], cfg_d, 10_000 + 137 * i + _tag(arm))
            for mode in modes for arm in arms for i in range(args.truths)]
    print(f"running {len(jobs):,} (mode, arm, truth) cells on {args.workers} workers "
          f"({len(modes)} modes x {len(arms)} arms x {args.truths} truths)...")
    with Pool(args.workers) as pool:
        results = pool.map(_one, jobs, chunksize=4)
    print(f"  done in {time.time()-t0:.1f}s")

    by_key: dict[tuple, list] = {}
    for r in results:
        by_key.setdefault((r["mode"], r["arm"]), []).append(r)

    print(f"\n{'mode':<10}{'arm':<16}{'NPV mean':>12}{'NPV sd':>10}{'infeasible stages':>20}")
    for mode in modes:
        for arm in arms:
            rows = by_key.get((mode, arm), [])
            if not rows:
                continue
            npvs = np.array([r["npv"] for r in rows])
            n_stages = sum(len(r["stages"]) for r in rows)
            n_infeas = sum(1 for r in rows for s in r["stages"] if not s["feasible"])
            print(f"{mode:<10}{arm:<16}{npvs.mean():>12,.1f}{npvs.std():>10,.1f}"
                  f"{f'{n_infeas}/{n_stages}':>20}")
            path = os.path.join(OUT, f"clrm_{mode}_{arm}.json")
            payload = dict(mode=mode, arm=arm, config=cfg_d, n_truths=args.truths,
                           npv_mean=float(npvs.mean()), npv_sd=float(npvs.std()),
                           npv_p10=float(np.percentile(npvs, 10)),
                           npv_p90=float(np.percentile(npvs, 90)),
                           n_stages_infeasible=n_infeas, n_stages_total=n_stages,
                           runs=rows)
            with open(path, "w") as f:
                json.dump(payload, f, indent=2)
    print(f"\nwrote {len(MODES)*len(ARMS)} files to {OUT}/")


if __name__ == "__main__":
    main()
