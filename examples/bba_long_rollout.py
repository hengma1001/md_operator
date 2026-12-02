"""1 us BBA (1FME) rollouts against the DESRES fast-folding trajectory.

    python examples/bba_long_rollout.py runs/flowab_40000/flow_full_s0/final.pt --out runs/bba_1us

``--n-starts`` start frames, evenly spaced over the held-out tail (frame
1,003,000 on). From each, the model rolls out ``--steps`` steps at ``--lag``
frames (default 200 x 5 ns = 1 us) from the real two-frame history, and the
real MD microsecond that follows the same start is the paired reference. All
frames are scored by C-alpha RMSD to the experimental 1FME structure, the
convention of ``eval_bba.py`` (folded: < 2.5 A).

Writes ``<out>/rmsd.npz`` (model and paired MD traces, plus the whole held-out
tail as the equilibrium reference), ``<out>/summary.json``, and each model
rollout as ``<out>/model_start<k>.xtc`` with ``<out>/topology_heavy.pdb``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from md_operator.data.features import from_pdb
from md_operator.model import FlowOperator
from md_operator.rollout import rollout
from md_operator.training import Trainer

import eval_bba


def ca_rmsd_to(frames: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """C-alpha RMSD of every frame [N, nCA, 3] to ``ref`` [nCA, 3] after superposition."""
    x = frames - frames.mean(1, keepdims=True)
    r = ref - ref.mean(0)
    h = np.einsum("nai,aj->nij", x, r)
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(u @ vt))
    u[:, :, -1] *= d[:, None]
    xa = np.einsum("nai,nij->naj", x, u @ vt)
    return np.sqrt(((xa - r) ** 2).sum(-1).mean(-1))


def boot(v: np.ndarray, n: int = 10_000, seed: int = 0) -> list[float]:
    idx = np.random.default_rng(seed).integers(0, len(v), (n, len(v)))
    m = v[idx].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint")
    p.add_argument("--n-starts", type=int, default=8)
    p.add_argument("--lag", type=int, default=25, help="frames of 200 ps; 25 = 5 ns")
    p.add_argument("--steps", type=int, default=200, help="200 x 5 ns = 1 us")
    p.add_argument("--ode-steps", type=int, default=32)
    p.add_argument("--folded", type=float, default=eval_bba.FOLDED_THRESHOLD_A)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    import mdtraj as md

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    traj = np.load(eval_bba.TRAJ, mmap_mode="r")
    top = md.load(eval_bba.PDB)
    heavy = top.topology.select("not element H")
    heavy_top = top.atom_slice(heavy)
    heavy_top.save_pdb(str(out / "topology_heavy.pdb"))
    ca = heavy_top.topology.select("name CA")
    native_md = md.load(eval_bba.NATIVE_PDB)
    native = native_md.atom_slice(native_md.topology.select("name CA")).xyz[0] * 10.0
    if len(native) != len(ca):
        raise SystemExit(f"native has {len(native)} CA, topology {len(ca)}")

    span = args.lag * args.steps  # frames covered by one rollout
    first, last = eval_bba.VAL_START + args.lag, traj.shape[0] - span - 1
    starts = np.linspace(first, last, args.n_starts).astype(int)

    system, _ = from_pdb(eval_bba.PDB)
    system = system.to(args.device)
    flow = FlowOperator(Trainer.load_model(Path(args.checkpoint), device=args.device))
    hist = torch.from_numpy(np.stack([np.asarray(traj[[s - args.lag, s]], dtype=np.float32) for s in starts]))
    res = rollout(flow, system.expand(len(starts)), hist.to(args.device), n_steps=args.steps,
                  lag_ps=args.lag * 200.0, steps=args.ode_steps,
                  generator=torch.Generator(device=args.device).manual_seed(args.seed))
    frames = res.frames.float().cpu().numpy()  # [R, S, A, 3], step k at start + (k+1) lag

    model_rmsd = np.stack([ca_rmsd_to(frames[i][:, ca], native) for i in range(len(starts))])
    md_rmsd = np.stack([ca_rmsd_to(np.asarray(traj[s + args.lag: s + span + 1: args.lag])[:, ca], native)
                        for s in starts])  # MD at exactly the model's times
    md_dense = np.stack([ca_rmsd_to(np.asarray(traj[s: s + span + 1])[:, ca], native) for s in starts])
    tail = np.asarray(traj[eval_bba.VAL_START::5])[:, ca]  # every 1 ns of the held-out tail
    tail_rmsd = np.concatenate([ca_rmsd_to(c, native) for c in np.array_split(tail, 50)])

    for i, s in enumerate(starts):
        md.Trajectory(frames[i] / 10.0, heavy_top.topology,
                      time=(s + args.lag * np.arange(1, args.steps + 1)) * 0.2).save_xtc(str(out / f"model_start{i}.xtc"))

    def stats(x: np.ndarray) -> dict:
        per = x.mean(1)
        fold = (x < args.folded).mean(1)
        return {"mean_rmsd_A": float(per.mean()), "mean_rmsd_ci": boot(per),
                "sd_rmsd_A": float(x.std()), "folded_fraction": float(fold.mean()), "folded_ci": boot(fold),
                "min_rmsd_A": float(x.min()), "per_start_mean_A": per.tolist(), "per_start_folded": fold.tolist()}

    def lag1_autocorr(x: np.ndarray) -> float:
        x = x - x.mean(1, keepdims=True)
        return float(np.mean([(r[:-1] * r[1:]).mean() / r.var() for r in x]))

    d = model_rmsd.mean(1) - md_rmsd.mean(1)
    summary = {
        "checkpoint": args.checkpoint, "starts": starts.tolist(), "lag_ns": args.lag * 0.2, "steps": args.steps,
        "duration_us": span * 0.2 / 1000, "folded_threshold_A": args.folded,
        "model": stats(model_rmsd), "md_paired": stats(md_rmsd),
        "md_tail": {"mean_rmsd_A": float(tail_rmsd.mean()), "sd_rmsd_A": float(tail_rmsd.std()),
                    "folded_fraction": float((tail_rmsd < args.folded).mean()), "n_frames": int(len(tail_rmsd))},
        "paired_mean_rmsd_diff_A": float(d.mean()), "paired_mean_rmsd_diff_ci": boot(d),
        "rmsd_autocorr_5ns": {"model": lag1_autocorr(model_rmsd), "md": lag1_autocorr(md_rmsd)},
        "final_bond_rms_A": float(res.bond_drift[-1].mean()),
    }
    np.savez(out / "rmsd.npz", model=model_rmsd, md=md_rmsd, md_dense=md_dense, tail=tail_rmsd, starts=starts,
             t_model_ns=args.lag * 0.2 * np.arange(1, args.steps + 1), t_dense_ns=0.2 * np.arange(span + 1))
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k not in ("model", "md_paired")}, indent=1))
    for k in ("model", "md_paired"):
        print(k, {a: b for a, b in summary[k].items() if not a.startswith("per_")})


if __name__ == "__main__":
    main()
