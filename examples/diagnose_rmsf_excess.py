"""Why is the ATLAS model's RMSF ~1.2x MD's? Separate the candidate causes.

    python examples/diagnose_rmsf_excess.py runs/atlas_flowfull/final.pt --max-chains 10 --out diag.json

Same 90 ns covered by rollouts at different lags (fewer, longer steps) and at
two ODE step counts. Per chain and per config it records, against MD from the
same start frame and over the same time:

* RMSF ratio model/MD, pooled (8 replicas vs 3 runs) and per trajectory
  (mean of single-replica RMSF vs mean of single-run RMSF), which removes the
  pooling mismatch;
* the same ratio over growing windows (10, 20, 50, 90 ns);
* CA-RMSD to the start frame at each of those times.

Accumulated per-step error predicts: ratio rising with time and with the number
of steps. A solver bias predicts a change with ODE steps. A pooling artifact
predicts the per-trajectory ratio near 1.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from eval_atlas import ca_rmsd, rmsf  # noqa: E402

from md_operator.data.features import from_pdb  # noqa: E402
from md_operator.model import FlowOperator  # noqa: E402
from md_operator.rollout import rollout  # noqa: E402
from md_operator.training import Trainer  # noqa: E402

# divisible by every lag below; 90 ns leaves room for a 5 ns history in a 100 ns run
WINDOWS_NS = (10, 20, 50, 90)
# (lag in frames, ODE steps); every config covers the same time
CONFIGS = {"lag1ns_ode32": (5, 32), "lag2ns_ode32": (10, 32), "lag5ns_ode32": (25, 32), "lag1ns_ode96": (5, 96)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint")
    p.add_argument("--prepared-dir", default="data/atlas")
    p.add_argument("--max-chains", type=int, default=10)
    p.add_argument("--first-chain", type=int, default=0)
    p.add_argument("--replicas", type=int, default=8)
    p.add_argument("--configs", default=",".join(CONFIGS))
    p.add_argument("--total-ns", type=float, default=float(WINDOWS_NS[-1]))
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    import mdtraj as md

    ckpt = Path(args.checkpoint)
    split = json.loads((ckpt.parent / "atlas_split.json").read_text())
    manifest = {c["name"]: c for c in json.loads((Path(args.prepared_dir) / "manifest.json").read_text())["chains"]}
    flow = FlowOperator(Trainer.load_model(ckpt, device=args.device))
    rows = []
    for name in split["val"][args.first_chain: args.first_chain + args.max_chains]:
        c = manifest[name]
        dt_ns = c["frame_interval_ps"] / 1000.0
        system, _ = from_pdb(c["topology"])
        system = system.to(args.device)
        top = md.load(c["topology"]).topology
        heavy = top.select("not element H")
        cas = set(top.select("name CA").tolist())
        ca = np.array([i for i, a in enumerate(heavy) if int(a) in cas])
        runs = [np.load(r["path"], mmap_mode="r") for r in c["runs"]]
        row = {"name": name, "n_residues": c["n_residues"], "configs": {}}
        for key in args.configs.split(","):
            lag, ode = CONFIGS[key]
            t0 = time.time()
            n_steps = int(round(args.total_ns / (lag * dt_ns)))
            h = lag  # last history frame; MD is compared from here on
            hist = torch.from_numpy(np.stack([np.asarray(runs[i % 3][[0, lag]]) for i in range(args.replicas)]))
            res = rollout(flow, system.expand(args.replicas), hist.to(args.device, torch.float32), n_steps=n_steps,
                          lag_ps=lag * c["frame_interval_ps"], steps=ode,
                          generator=torch.Generator(device=args.device).manual_seed(0))
            mo = res.frames.float().cpu().numpy()[:, :, ca]  # [R, S, nCA, 3], frame k at (k+1)*lag after h
            out = {"n_steps": n_steps, "windows": {}}
            for w in WINDOWS_NS:
                k_mo = int(round(w / (lag * dt_ns)))
                k_md = int(round(w / dt_ns))
                # MD at exactly the model's times: h + lag, h + 2 lag, ..., h + k_md
                md_runs = [np.asarray(r[h + lag: h + k_md + 1: lag, ca]) for r in runs]
                mo_tr = [mo[i, :k_mo] for i in range(args.replicas)]
                md_pool, mo_pool = rmsf(np.concatenate(md_runs)), rmsf(np.concatenate(mo_tr))
                md_one = np.mean([rmsf(r).mean() for r in md_runs])
                # 3 replicas, one per MD start (replica i starts in run i mod 3), pooled
                # like MD's 3 runs: removes the 8-vs-3 trajectory-count mismatch
                mo_pool3 = rmsf(np.concatenate(mo_tr[: len(runs)]))
                # spread *between* trajectories: pooled RMSF^2 minus mean per-trajectory RMSF^2
                md_between = md_pool.mean() ** 2 - np.mean([rmsf(r).mean() ** 2 for r in md_runs])
                mo_between3 = mo_pool3.mean() ** 2 - np.mean([rmsf(r).mean() ** 2 for r in mo_tr[: len(runs)]])
                mo_one = np.mean([rmsf(r).mean() for r in mo_tr])
                md_d = np.median([ca_rmsd(np.asarray(r[[h + k_md]])[:, ca], np.asarray(r[[h]])[:, ca])[0] for r in runs])
                mo_d = np.median(ca_rmsd(mo[:, k_mo - 1], hist[:, -1].numpy()[:, ca]))
                out["windows"][str(w)] = {
                    "pooled_ratio": float(mo_pool.mean() / md_pool.mean()),
                    "per_traj_ratio": float(mo_one / md_one),
                    "pooled3_ratio": float(mo_pool3.mean() / md_pool.mean()),
                    "md_between_A2": float(md_between), "model_between3_A2": float(mo_between3),
                    "pearson": float(np.corrcoef(md_pool, mo_pool)[0, 1]),
                    "md_rmsd_to_start_A": float(md_d), "model_rmsd_to_start_A": float(mo_d),
                }
            row["configs"][key] = out
            w100 = out["windows"][str(WINDOWS_NS[-1])]
            print(f"{name} {key}: pooled {w100['pooled_ratio']:.2f} per-traj {w100['per_traj_ratio']:.2f} "
                  f"10ns {out['windows']['10']['per_traj_ratio']:.2f} {time.time() - t0:.0f}s", flush=True)
        rows.append(row)
        Path(args.out).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
