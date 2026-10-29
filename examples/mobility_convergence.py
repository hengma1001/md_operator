"""Does the per-atom mobility correlation converge, or does it just track n_starts?

The reported 0.805 came from 6 start points. Both profiles being correlated are
RMS estimates over those starts, so noise in the MD reference attenuates the
correlation towards zero -- the classic regression-dilution failure. If that is
what 0.805 was, the number rises with n_starts and the published figure is a
property of the sample size, not of the model.
"""
import argparse, json
import numpy as np, torch
from md_operator.data.features import from_pdb
from md_operator.data.trajectory import TrajectorySource
from md_operator.evaluation import Sampler, per_atom_mobility, bootstrap_mean, percentile_ci
from md_operator.training import Trainer

ap = argparse.ArgumentParser()
ap.add_argument("checkpoint")
ap.add_argument("--pdb", default="/nfs/lambda_stor_01/homes/heng.ma/Research/FoldingTraj/1FME-0/1FME-0-protein/1FME-0.pdb")
ap.add_argument("--traj", default="data/1FME-0_heavy.npy")
ap.add_argument("--val-start", type=int, default=1_003_000)
ap.add_argument("--temperature", type=float, default=325.0)
ap.add_argument("--lag", type=int, default=25)
ap.add_argument("--counts", default="6,12,24,48,96,192")
ap.add_argument("--samples", type=int, default=16)
ap.add_argument("--out", default=None)
a = ap.parse_args()

system, _ = from_pdb(a.pdb)
coords = np.load(a.traj, mmap_mode="r")[a.val_start:]
src = TrajectorySource(coords, system, frame_interval_ps=200.0, temperature_k=a.temperature)
system = system.to("cuda")
model = Trainer.load_model(a.checkpoint, device="cuda")
sampler = Sampler(model, device="cuda", n_samples=a.samples, ode_steps=32)

rows = []
for n in [int(v) for v in a.counts.split(",")]:
    m = per_atom_mobility(sampler, system, src, lag=a.lag, n_starts=n)
    md_p, mo_p = np.asarray(m["md_profile_A"]), np.asarray(m["model_profile_A"])
    rng = np.random.default_rng(1)
    idx = rng.integers(0, len(md_p), (2000, len(md_p)))
    pear = np.array([np.corrcoef(md_p[i], mo_p[i])[0, 1] for i in idx])
    lo, hi = percentile_ci(pear)
    rows.append({"n_starts": n, "pearson": m["mobility_pearson"], "ci": [lo, hi],
                 "spearman": m["mobility_spearman"], "md_spread": m["md_mobility_spread"],
                 "model_spread": m["model_mobility_spread"]})
    print(f"  n={n:>4}  pearson {m['mobility_pearson']:.3f} [{lo:.3f}, {hi:.3f}]"
          f"   spearman {m['mobility_spearman']:.3f}"
          f"   spread MD {m['md_mobility_spread']:.2f} model {m['model_mobility_spread']:.2f}", flush=True)

if a.out:
    json.dump(rows, open(a.out, "w"), indent=2)
    print("wrote", a.out)
