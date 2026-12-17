"""Run the full VOI study and reproduce the paper's Figs. 7-8.

    python examples/voi_toy/run_study.py [--truths 100] [--workers 60]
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
from toy_model import N_CONTROL_STEPS, T_END, sample_prior, npv  # noqa: E402
from voi import Config, one_truth, prepare_truth  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--truths", type=int, default=100)
    ap.add_argument("--ensemble", type=int, default=100)
    ap.add_argument("--workers", type=int, default=60)
    ap.add_argument("--starts", type=int, default=3)
    ap.add_argument("--obs-floor", type=float, default=1.0)
    ap.add_argument("--tag", default="base")
    ap.add_argument("--prior-width", type=float, default=1.0)
    ap.add_argument("--obs-times", type=int, default=80)
    args = ap.parse_args()

    cfg = Config(n_truths=args.truths, n_ensemble=args.ensemble,
                 n_starts=args.starts, obs_abs_floor=args.obs_floor,
                 prior_width=args.prior_width)
    cfg_d = cfg.__dict__
    obs_times = np.linspace(1.0, T_END, args.obs_times)

    rng = np.random.default_rng(cfg.seed)
    init = sample_prior(cfg.n_truths, rng, width=cfg.prior_width)

    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()

    print(f"preparing {cfg.n_truths} truths (prior ensemble + prior-optimal strategy)...")
    with Pool(args.workers) as pool:
        prepared = pool.map(prepare_truth, [(init[i], cfg_d, 1000 + i) for i in range(cfg.n_truths)])
    print(f"  done in {time.time()-t0:.1f}s")

    u_priors = np.array([p[1] for p in prepared])
    j_priors = np.array([p[2] for p in prepared])
    print(f"  J_prior over truths: mean {j_priors.mean():,.0f}  sd {j_priors.std():,.0f}")

    jobs = [(p[0], float(t), p[1], p[2], p[3], cfg_d, 2000 + 97 * i + int(t))
            for i, p in enumerate(prepared) for t in obs_times]
    print(f"running {len(jobs):,} (truth, t_obs) cells on {args.workers} workers...")
    with Pool(args.workers) as pool:
        res = pool.map(one_truth, jobs, chunksize=16)
    print(f"  done in {time.time()-t0:.1f}s total")

    voi = {t: [] for t in obs_times}
    voc = {t: [] for t in obs_times}
    for t, vi, vc in res:
        voi[t].append(vi); voc[t].append(vc)

    def stats(d):
        return {str(t): dict(mean=float(np.mean(v)), p10=float(np.percentile(v, 90)),
                             p50=float(np.median(v)), p90=float(np.percentile(v, 10)))
                for t, v in d.items()}

    payload = dict(config={k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg_d.items()},
                   obs_times=obs_times.tolist(),
                   j_prior=dict(mean=float(j_priors.mean()), sd=float(j_priors.std())),
                   u_prior_mean=u_priors.mean(0).tolist(),
                   u_prior_sd=u_priors.std(0).tolist(),
                   voi=stats(voi), voc=stats(voc))
    path = os.path.join(OUT, f"voi_{args.tag}.json")
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nwrote {path}")

    vc_all = np.array([np.mean(voc[t]) for t in obs_times])
    vi_all = np.array([np.mean(voi[t]) for t in obs_times])
    jm = float(j_priors.mean())
    print(f"\n  prize (max VOC)      = {vc_all.max():,.1f}  = {vc_all.max()/jm*100:.3f}% of NPV")
    print(f"  best VOI             = {vi_all.max():,.1f}  = {vi_all.max()/jm*100:.3f}% of NPV")
    print(f"  best COK (VOI/VOC)   = {np.nanmax(np.where(vc_all>1e-9, vi_all/vc_all, np.nan)):.2f}")
    print(f"  obs times w/ VOI < 0 = {np.mean(vi_all<0)*100:.0f}%")
    print(f"\n{'t_obs':>7}{'VOC mean':>12}{'VOI mean':>12}{'VOI P50':>11}{'COK':>8}")
    for t in obs_times[::max(1, len(obs_times)//16)]:
        vc = np.mean(voc[t]); vi = np.mean(voi[t])
        cok = vi / vc if vc > 1e-9 else float("nan")
        print(f"{t:>7.1f}{vc:>12,.1f}{vi:>12,.1f}{np.median(voi[t]):>11,.1f}{cok:>8.2f}")


if __name__ == "__main__":
    main()
