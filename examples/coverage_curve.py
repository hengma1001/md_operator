"""Folded fraction of long BBA rollouts, checkpoint by checkpoint.

    python examples/coverage_curve.py runs/x/step_00040000.pt runs/x/final.pt --seeds 0,1,2 --out curve.json
    torchrun --standalone --nproc-per-node 4 examples/coverage_curve.py ...   # (checkpoint, seed) jobs sharded

Runs only section 5 of ``eval_bba.py`` (conformational coverage), with the same
defaults, so seed 0 reproduces that script's folded fraction. Each extra seed
is another 8 replicas, and the interval is a bootstrap over replicas, not over
frames, because frames within one rollout are correlated.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from md_operator import parallel
from md_operator.data.features import from_pdb
from md_operator.data.trajectory import TrajectorySource
from md_operator.evaluation import Sampler, conformational_coverage
from md_operator.training import Trainer

from eval_bba import FOLDED_THRESHOLD_A, NATIVE_PDB, PDB, TRAJ, VAL_START

N_REPLICAS = 8


def replica_ci(per_replica: np.ndarray, n_boot: int = 10_000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = per_replica[rng.integers(0, len(per_replica), (n_boot, len(per_replica)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoints", nargs="+")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--ode-steps", type=int, default=32)
    parser.add_argument("--rollout-lag", type=int, default=25, help="frames; 25 = 5 ns")
    parser.add_argument("--coverage-steps", type=int, default=200)
    parser.add_argument("--coverage-burn-in", type=int, default=50)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    args.device = parallel.init(args.device)
    seeds = [int(s) for s in args.seeds.split(",")]

    import mdtraj as md

    system, _ = from_pdb(PDB)
    coords = np.load(TRAJ, mmap_mode="r")[VAL_START:]
    source = TrajectorySource(coords, system, frame_interval_ps=200.0, temperature_k=325.0, name="1FME-0_val")
    system = system.to(args.device)
    topology = md.load(PDB).topology
    ca_global = set(topology.select("name CA").tolist())
    ca_subset = torch.tensor(
        [i for i, a in enumerate(topology.select("not element H")) if int(a) in ca_global], dtype=torch.long
    )
    native_md = md.load(NATIVE_PDB)
    native = torch.from_numpy(
        np.array(native_md.atom_slice(native_md.topology.select("name CA")).xyz[0] * 10.0, dtype=np.float32)
    ).unsqueeze(0)

    def one(job: tuple[str, int]) -> dict:
        ckpt, seed = job
        model = Trainer.load_model(ckpt, device=args.device)
        sampler = Sampler(model, device=args.device, n_samples=16, ode_steps=args.ode_steps)
        cov = conformational_coverage(
            sampler, system, source, native=native, subset=ca_subset, folded_threshold_A=FOLDED_THRESHOLD_A,
            lag=args.rollout_lag, n_steps=args.coverage_steps, burn_in=args.coverage_burn_in,
            n_replicas=N_REPLICAS, seed=seed,
        )
        per_replica = (np.asarray(cov["model_rmsd_A"]).reshape(N_REPLICAS, -1) < FOLDED_THRESHOLD_A).mean(axis=1)
        return {"per_replica": per_replica.tolist(), "md_folded": cov["md_folded_fraction"],
                "overlap": cov["overlap_fraction"], "rmsd_mean": cov["model_rmsd_mean_A"]}

    jobs = [(c, s) for c in args.checkpoints for s in seeds]
    results = dict(zip(jobs, parallel.map_ordered(one, jobs)))

    report = []
    print(f"{'checkpoint':<52} {'folded':>7} {'95% CI (replicas)':>19} {'per seed':>22} {'in MD band':>10}")
    for ckpt in args.checkpoints:
        rows = [results[(ckpt, s)] for s in seeds]
        per_replica = np.concatenate([r["per_replica"] for r in rows])
        lo, hi = replica_ci(per_replica)
        by_seed = [float(np.mean(r["per_replica"])) for r in rows]
        overlap = float(np.mean([r["overlap"] for r in rows]))
        report.append({"checkpoint": ckpt, "folded": float(per_replica.mean()), "ci": [lo, hi], "by_seed": by_seed,
                       "per_replica": per_replica.tolist(), "overlap": overlap,
                       "md_folded": rows[0]["md_folded"]})
        seeds_txt = " ".join(f"{100 * v:.0f}" for v in by_seed)
        print(f"{ckpt:<52} {100 * per_replica.mean():6.1f}% [{100 * lo:5.1f}, {100 * hi:5.1f}]%"
              f" {seeds_txt:>22} {100 * overlap:9.1f}%")
    print(f"MD folded fraction: {100 * report[0]['md_folded']:.1f}%")
    if args.out and parallel.is_main():
        with open(args.out, "w") as fh:
            json.dump(report, fh, indent=1)
    parallel.finish()


if __name__ == "__main__":
    main()
