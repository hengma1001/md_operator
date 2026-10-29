"""Does integrating the flow ODE in ``t`` beat the EDM probability flow in ``sigma``?

The two solve the same ODE -- ``sigma = t/(1-t)`` carries one into the other --
so at a fine enough grid they must agree, and the test
``test_the_two_solver_spaces_converge_to_each_other`` checks that they do. The
question that is left is the only one a rollout cares about: at the four, eight
or sixteen steps you can afford *per frame*, which discretization is closer to
the converged answer?

Everything here is paired. One seed per start feeds every configuration, and
because the two spaces consume the same Gaussian draw (``y = sigma_max*eps``
and ``y_t = t_max*eps`` are the same sample under ``y_t = (1-t)y_edm``), a
sample drawn in sigma space and the same sample drawn in t space are the same
path integrated two ways. So they can be differenced directly rather than
compared as distributions.

    python examples/compare_ode_solvers.py runs/bba_1fme_fixed/final.pt
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from md_operator.data.features import from_pdb
from md_operator.data.trajectory import TrajectorySource
from md_operator.evaluation import (
    Sampler,
    _bond_deviation,
    _md_reference,
    _starts,
    bootstrap_mean,
    infer_bonds,
    percentile_ci,
)
from md_operator.training import Trainer

CONFIGS = [
    ("sigma", "karras"),
    ("t", "karras"),
    ("t", "linear"),
    ("t", "shifted"),
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("checkpoint")
    ap.add_argument("--pdb", default="/nfs/lambda_stor_01/homes/heng.ma/Research/FoldingTraj/1FME-0/1FME-0-protein/1FME-0.pdb")
    ap.add_argument("--traj", default="data/1FME-0_heavy.npy")
    ap.add_argument("--val-start", type=int, default=1_003_000)
    ap.add_argument("--val-end", type=int, default=None,
                    help="exclusive; use it to sit inside one held-out block rather than spanning many")
    ap.add_argument("--temperature", type=float, default=325.0)
    ap.add_argument("--lag", type=int, default=25, help="frames")
    ap.add_argument("--dt", type=float, default=200.0, help="ps per frame")
    ap.add_argument("--starts", type=int, default=24)
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--steps", default="4,8,16,32")
    ap.add_argument("--reference-steps", type=int, default=256)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    step_counts = [int(v) for v in a.steps.split(",")]

    system, _ = from_pdb(a.pdb)
    coords = np.load(a.traj, mmap_mode="r")[a.val_start:a.val_end]
    src = TrajectorySource(coords, system, frame_interval_ps=a.dt, temperature_k=a.temperature)
    system = system.to(a.device)
    infer_bonds(system)
    mask = system.ref_mask[0].bool()
    model = Trainer.load_model(a.checkpoint, device=a.device)

    def sampler_for(space, schedule, steps):
        return Sampler(model, device=a.device, n_samples=a.samples, ode_steps=steps,
                       space=space, schedule=schedule)

    starts = _starts(src.num_frames, a.lag, a.starts)
    print(f"checkpoint : {a.checkpoint}")
    print(f"{len(starts)} starts x {a.samples} samples at {a.lag * a.dt / 1000:g} ns, "
          f"reference = sigma space at {a.reference_steps} steps\n")

    # the converged answer, and the MD the whole thing is trying to match
    ref = sampler_for("sigma", "karras", a.reference_steps)
    reference, md_step, histories = {}, [], {}
    for s in starts:
        hist, y_true = _md_reference(src, system, ref.cfg, s, a.lag, a.device)
        histories[s] = hist
        md_step.append(float(torch.sqrt((y_true[0][mask] ** 2).sum(-1).mean())))
        reference[s] = ref.draw(system, hist, a.lag * a.dt, a.temperature, seed=s)
    print(f"MD step at this lag: {np.mean(md_step):.3f} A\n")

    rows = []
    print(f"{'space':>6} {'schedule':>9} {'steps':>6} {'RMSD to converged (A)':>23} "
          f"{'step (A)':>9} {'bond RMS (A)':>13}")
    for space, schedule in CONFIGS:
        for steps in step_counts:
            smp = sampler_for(space, schedule, steps)
            dev, size, bond = [], [], []
            for s in starts:
                hist = histories[s]
                drawn = smp.draw(system, hist, a.lag * a.dt, a.temperature, seed=s)
                # paired: same seed, same start, same noise draw
                d = (drawn - reference[s])[:, mask]
                dev.extend(torch.sqrt((d**2).sum(-1).mean(-1)).tolist())
                disp = (drawn - hist[:, -1])[:, mask]
                size.append(float(torch.sqrt((disp**2).sum(-1).mean())))
                bond.append(float(_bond_deviation(system.expand(drawn.shape[0]), drawn).mean()))
            lo, hi = percentile_ci(bootstrap_mean(dev, seed=0))
            rows.append({"space": space, "schedule": schedule, "steps": steps,
                         "rmsd_to_converged_A": float(np.mean(dev)), "rmsd_ci": [lo, hi],
                         "step_A": float(np.mean(size)), "bond_rms_A": float(np.mean(bond))})
            print(f"{space:>6} {schedule:>9} {steps:>6} "
                  f"{np.mean(dev):>13.4f} [{lo:.4f}, {hi:.4f}] "
                  f"{np.mean(size):>9.3f} {np.mean(bond):>13.4f}", flush=True)

    print("\nPaired difference against the sigma-space solver at the same step count:")
    base = {r["steps"]: r for r in rows if r["space"] == "sigma"}
    for r in rows:
        if r["space"] == "sigma":
            continue
        b = base[r["steps"]]
        rel = 100 * (r["rmsd_to_converged_A"] - b["rmsd_to_converged_A"]) / b["rmsd_to_converged_A"]
        verdict = "better" if rel < 0 else "worse"
        print(f"  t/{r['schedule']:<8} at {r['steps']:>3} steps: {rel:+6.1f}% {verdict}")

    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            json.dump({"md_step_A": float(np.mean(md_step)), "reference_steps": a.reference_steps,
                       "rows": rows}, fh, indent=2)
        print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
