#!/usr/bin/env python3
"""Open-loop vs closed-loop summary for one truth, against the best
achievable NPV.

The headline number a CLRM study should report is not "+X% over open-loop"
on its own -- that says nothing about how much was available to win. Here the
open-loop baseline and the best-achievable reference bracket the prize, and
closed-loop is placed between them.

Two things this deliberately makes visible:

* **The reference is a local optimum, not the optimum.** Optimizing directly
  on the truth from three different starting points gave 6.15e8, 7.05e8 and
  7.58e8 -- a 23% spread, every one of them converged. So "best achievable"
  is the best found, and the captured fraction is an *upper* estimate: a
  better reference would lower it.
* **Per-stage trajectories, not just endpoints.** A run that peaks early and
  gives value back looks identical to a steady climb if only the final NPV is
  reported, and both have occurred in this project.

Usage:
    python3 examples/optimization/spe10/plot_truth_summary.py 1
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("simulations/clrm/study")
OUT = Path("examples/optimization/spe10/figs_study")
SEEDS = [1, 2, 3]


def result(name: str) -> dict:
    return json.loads((ROOT / name / "clrm_result.json").read_text())


def ensemble_health(run: str, truth_id: int, ne: int = 50) -> dict[str, list[float]]:
    sys.path.insert(0, "src")
    from petlab.config import CLRMConfig

    cfg = CLRMConfig.from_json(f"data/SPE10_CLRM/studies/configs/{run}.json")
    names = [p.lstrip("$") for p in cfg.updated_parameters]
    tb = ROOT / run / "truth" / "BASE_SPE10_CLRM_Truth"
    tp: dict[str, np.ndarray] = {}
    for cd in sorted(tb.iterdir()):
        if cd.is_dir():
            tp = {f.stem: np.load(f) for f in (cd / "sampled_parameters").glob("*.npy")}
    truth = np.concatenate([np.log(tp[n]) for n in names])

    out: dict[str, list[float]] = {"coverage": [], "rmse": [], "std_err": []}
    for s in range(5):
        d = ROOT / run / f"stage_{s}" / "posterior"
        if not d.exists():
            continue
        po = np.array([
            np.concatenate([np.log(np.load(d / f"{n}_{i}.npy")) for n in names])
            for i in range(1, ne + 1)
        ])
        out["coverage"].append(100 * ((truth >= po.min(0)) & (truth <= po.max(0))).mean())
        out["rmse"].append(float(np.sqrt(np.mean((po.mean(0) - truth) ** 2))))
        out["std_err"].append(float(po.std(axis=0).mean() / np.abs(po.mean(0) - truth).mean()))
    return out


def main() -> None:
    t = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    OUT.mkdir(parents=True, exist_ok=True)

    O = result(f"openloop_t{t}")["final_truth_objective"]
    P = result(f"perfect_t{t}")["final_truth_objective"]
    closed = {s: result(f"closed_t{t}_s{s}") for s in SEEDS}
    cl = np.array([c["final_truth_objective"] for c in closed.values()])
    captured = 100 * (cl - O) / (P - O)

    colors = plt.cm.viridis(np.linspace(0.2, 0.75, len(SEEDS)))
    fig, ax = plt.subplots(2, 3, figsize=(16, 8.5))
    fig.suptitle(
        f"Truth {t}: open-loop vs closed-loop, against the best achievable NPV "
        f"(prior R²≈0.85, matched 202-evaluation budget)", fontsize=12)

    # --- NPV levels -------------------------------------------------------
    a = ax[0, 0]
    labels = ["open-\nloop"] + [f"closed\ns{s}" for s in SEEDS]
    vals = [O] + list(cl)
    a.bar(labels, vals, color=["0.6"] + list(colors))
    a.axhline(O, color="crimson", ls="--", lw=1.2, label=f"open-loop {O:.3e}")
    a.axhline(P, color="seagreen", ls="--", lw=1.4, label=f"best achievable {P:.3e}")
    a.set_ylim(O * 0.97, P * 1.01)
    a.set_ylabel("final NPV on truth")
    a.set_title("Every seed beats open-loop")
    a.legend(fontsize=8, loc="lower right")

    # --- fraction of the available gap -----------------------------------
    a = ax[0, 1]
    a.bar([f"s{s}" for s in SEEDS], captured, color=colors)
    a.axhline(captured.mean(), color="k", ls="--", lw=1, label=f"mean {captured.mean():.0f}%")
    a.axhline(100, color="seagreen", ls="--", lw=1.4, label="all of it")
    a.set_ylim(0, 110)
    a.set_ylabel("% of (best achievable − open-loop) captured")
    a.set_title("Closed-loop captures about half the prize")
    a.legend(fontsize=8)

    # --- per-stage trajectory --------------------------------------------
    a = ax[0, 2]
    for (s, c), col in zip(closed.items(), colors):
        traj = [st["truth_objective_so_far"] for st in c["stages"]]
        a.plot(range(len(traj)), traj, "o-", color=col, label=f"seed {s}")
    a.axhline(O, color="crimson", ls="--", lw=1.2, label="open-loop")
    a.axhline(P, color="seagreen", ls="--", lw=1.4, label="best achievable")
    a.set_xlabel("stage"); a.set_ylabel("NPV on truth so far")
    a.set_title("Value accrues late, and is not given back")
    a.legend(fontsize=8)

    # --- ensemble health --------------------------------------------------
    health = {s: ensemble_health(f"closed_t{t}_s{s}", t) for s in SEEDS}
    for a, key, ylabel, title, ref in [
        (ax[1, 0], "coverage", "truth inside ensemble range [%]", "Coverage", 100 * 49 / 51),
        (ax[1, 1], "rmse", "RMSE of ensemble mean [log perm]", "Parameter RMSE", None),
        (ax[1, 2], "std_err", "spread / actual error", "Calibration (1.0 = calibrated)", 1.0),
    ]:
        for (s, h), col in zip(health.items(), colors):
            a.plot(range(len(h[key])), h[key], "o-", color=col, label=f"seed {s}")
        if ref is not None:
            a.axhline(ref, color="crimson", ls="--", lw=1)
        a.set_xlabel("stage"); a.set_ylabel(ylabel); a.set_title(title); a.legend(fontsize=8)

    fig.tight_layout()
    path = OUT / f"truth{t}_summary.png"
    fig.savefig(path, dpi=110)
    print(f"Wrote {path}")

    print(f"\nopen-loop        {O:.4e}")
    print(f"closed-loop      {cl.mean():.4e}  ({100*(cl.mean()-O)/O:+.2f}%, sd {100*cl.std(ddof=1)/O:.2f} pp)")
    print(f"best achievable  {P:.4e}  ({100*(P-O)/O:+.2f}%)")
    print(f"gap captured     {captured.mean():.0f}%  (" + ", ".join(f"{c:.0f}%" for c in captured) + ")")


if __name__ == "__main__":
    main()
