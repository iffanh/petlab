#!/usr/bin/env python3
"""Compare repeat CLRM studies that differ only by simulator-run randomness.

The V4 studies use an identical config and an identically-seeded prior, so
everything up to the first assimilation is deterministic and the spread
between them measures exactly one thing: the unseeded observation
perturbation inside ``ESMDA.update``. That makes this the plot to consult
before reading anything into a difference between two *configurations* --
if the effect is smaller than the band here, a single run cannot see it.

Usage:
    python3 examples/optimization/spe10/compare_studies.py \
        simulations/clrm/spe10_demo_v4 simulations/clrm/spe10_demo_v4_run2 ...
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, "src")
from petlab.config import CLRMConfig  # noqa: E402

OUT = Path("examples/optimization/spe10/figs_v4_comparison")
CONFIG = "data/SPE10_CLRM/SPE10_CLRM_v4.json"


def load_result(run_dir: Path) -> dict:
    return json.loads((run_dir / "clrm_result.json").read_text())


def ensemble_health(run_dir: Path, param_names: list[str], ne: int) -> dict[str, list[float]]:
    """Per-stage coverage / RMSE / spread-to-error, read off the posteriors."""
    names = [p.lstrip("$") for p in param_names]
    tb = run_dir / "truth" / "BASE_SPE10_CLRM_Truth"
    tp: dict[str, np.ndarray] = {}
    for cd in sorted(tb.iterdir()):
        if cd.is_dir():
            tp = {f.stem: np.load(f) for f in (cd / "sampled_parameters").glob("*.npy")}
    truth = np.concatenate([np.log(tp[n]) for n in names])

    out: dict[str, list[float]] = {"coverage": [], "rmse": [], "std_err": [], "zero": []}
    for s in range(5):
        d = run_dir / f"stage_{s}" / "posterior"
        if not d.exists():
            continue
        po = np.array([
            np.concatenate([np.log(np.load(d / f"{n}_{i}.npy")) for n in names])
            for i in range(1, ne + 1)
        ])
        spread = po.max(0) - po.min(0)
        out["coverage"].append(100 * ((truth >= po.min(0)) & (truth <= po.max(0))).mean())
        out["rmse"].append(float(np.sqrt(np.mean((po.mean(0) - truth) ** 2))))
        out["std_err"].append(float(po.std(axis=0).mean() / np.abs(po.mean(0) - truth).mean()))
        out["zero"].append(100 * float((spread < 1e-9).mean()))
    return out


def main() -> None:
    run_dirs = [Path(a) for a in sys.argv[1:]]
    if not run_dirs:
        raise SystemExit(__doc__)
    cfg = CLRMConfig.from_json(CONFIG)
    labels = [f"study {i + 1}" for i in range(len(run_dirs))]
    OUT.mkdir(parents=True, exist_ok=True)

    results = [load_result(d) for d in run_dirs]
    health = [ensemble_health(d, cfg.updated_parameters, cfg.prior.ne) for d in run_dirs]

    vocl = np.array([
        100 * (r["final_truth_objective"] - r["stages"][0]["truth_objective_so_far"])
        / abs(r["stages"][0]["truth_objective_so_far"])
        for r in results
    ])
    gaps = [
        [100 * (s["predicted_objective"] - s["truth_objective_so_far"]) / s["truth_objective_so_far"]
         for s in r["stages"]]
        for r in results
    ]

    colors = plt.cm.viridis(np.linspace(0.15, 0.8, len(run_dirs)))
    fig, ax = plt.subplots(2, 3, figsize=(16, 8.5))
    fig.suptitle(
        "V4 repeat studies -- identical config and prior; the only difference is "
        "ES-MDA's unseeded observation perturbation",
        fontsize=12,
    )

    # value of closing the loop, with the mean and its spread
    a = ax[0, 0]
    a.bar(labels, vocl, color=colors)
    a.axhline(vocl.mean(), color="k", ls="--", lw=1, label=f"mean {vocl.mean():+.2f}%")
    if len(vocl) > 1:
        a.axhspan(vocl.mean() - vocl.std(ddof=1), vocl.mean() + vocl.std(ddof=1),
                  color="k", alpha=0.10, label=f"±1 sd ({vocl.std(ddof=1):.2f} pp)")
    a.axhline(0, color="0.5", lw=0.8)
    a.set_ylabel("value of closing the loop [%]")
    a.set_title("Outcome varies by ~7 pp on noise alone")
    a.legend(fontsize=8)

    # closed-loop NPV against the shared open-loop baseline
    a = ax[0, 1]
    ol = results[0]["stages"][0]["truth_objective_so_far"]
    a.bar(labels, [r["final_truth_objective"] for r in results], color=colors)
    a.axhline(ol, color="crimson", ls="--", lw=1.2, label=f"open-loop {ol:.3e}")
    a.set_ylim(min(ol, min(r["final_truth_objective"] for r in results)) * 0.97,
               max(r["final_truth_objective"] for r in results) * 1.01)
    a.set_ylabel("final NPV on truth")
    a.set_title("All studies beat open-loop")
    a.legend(fontsize=8)

    # predicted-vs-truth gap per stage
    a = ax[0, 2]
    for g, l, c in zip(gaps, labels, colors):
        a.plot(range(len(g)), g, "o-", color=c, label=l)
    a.axhline(0, color="0.5", lw=0.8)
    a.set_xlabel("stage"); a.set_ylabel("(predicted - truth) / truth [%]")
    a.set_title("NPV prediction gap")
    a.legend(fontsize=8)

    for a, key, ylabel, title in [
        (ax[1, 0], "coverage", "truth inside ensemble range [%]", "Coverage (target ~96%)"),
        (ax[1, 1], "rmse", "RMSE of ensemble mean [log perm]", "Parameter RMSE"),
        (ax[1, 2], "std_err", "ensemble spread / actual error", "Calibration (1.0 = calibrated)"),
    ]:
        for h, l, c in zip(health, labels, colors):
            a.plot(range(len(h[key])), h[key], "o-", color=c, label=l)
        a.set_xlabel("stage"); a.set_ylabel(ylabel); a.set_title(title)
        a.legend(fontsize=8)
    ax[1, 0].axhline(100 * (cfg.prior.ne - 1) / (cfg.prior.ne + 1), color="crimson", ls="--", lw=1)
    ax[1, 2].axhline(1.0, color="crimson", ls="--", lw=1)

    fig.tight_layout()
    path = OUT / "study_comparison.png"
    fig.savefig(path, dpi=110)
    print(f"Wrote {path}")

    print(f"\nVOCL: {', '.join(f'{v:+.2f}%' for v in vocl)}")
    if len(vocl) > 1:
        se = vocl.std(ddof=1) / np.sqrt(len(vocl))
        print(f"mean {vocl.mean():+.2f}%  sd {vocl.std(ddof=1):.2f} pp  se {se:.2f} pp")


if __name__ == "__main__":
    main()
