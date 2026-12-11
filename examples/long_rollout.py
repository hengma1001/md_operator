"""1 us model rollouts against a DESRES fast-folding trajectory, by CA-RMSD.

    python examples/long_rollout.py runs/flowab_40000/flow_full_s0/final.pt --system bba --out runs/bba_1us
    python examples/long_rollout.py runs/cln025_flowfull_long/final.pt --system cln025 --out runs/cln025_1us
    python examples/long_rollout.py runs/nug2_long/final.pt --system nug2 --n-starts 16 --out runs/nug2_1us

``--n-starts`` start frames, evenly spaced over the system's held-out frames:
the tail for BBA and Chignolin, and for NuG2 the eight interleaved held-out
blocks (an equal number of starts in each; see eval_nug2.py for why a tail is
the wrong split there). From each, the model rolls out ``--steps`` steps at
``--lag`` frames (default 200 x 5 ns = 1 us) from the real two-frame history,
and the real MD microsecond that follows the same start is the paired
reference. All frames are scored by C-alpha RMSD to the system's native
structure (folded: < 2.5 A), the conventions of eval_bba.py, coverage_curve.py
and eval_nug2.py.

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
import eval_nug2

#: label, topology, native, trajectory, held-out [start, end) frame ranges
SYSTEMS = {
    "bba": ("BBA (1FME)", eval_bba.PDB, eval_bba.NATIVE_PDB, eval_bba.TRAJ, [(eval_bba.VAL_START, None)]),
    # CLN0.pdb is the unfolded start; the native is the one every Chignolin
    # evaluation has used (coverage_curve.py).
    "cln025": ("Chignolin (CLN025)", "/homes/heng.ma/Research/FoldingTraj/CLN025/CLN025-0-protein/CLN0.pdb",
               "data/natives/CLN025_native.pdb", "data/CLN025_heavy.npy", [(481_000, None)]),
    "nug2": ("NuG2 (Protein G)", eval_nug2.PDB, eval_nug2.NATIVE_PDB, eval_nug2.TRAJ, eval_nug2.held_out_blocks()),
}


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
    p.add_argument("--system", default="bba", choices=sorted(SYSTEMS))
    p.add_argument("--n-starts", type=int, default=8)
    p.add_argument("--lag", type=int, default=25, help="frames of 200 ps; 25 = 5 ns")
    p.add_argument("--steps", type=int, default=200, help="200 x 5 ns = 1 us")
    p.add_argument("--ode-steps", type=int, default=32)
    p.add_argument("--folded", type=float, default=2.5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    import mdtraj as md

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    label, pdb, native_pdb, traj_path, ranges = SYSTEMS[args.system]
    traj = np.load(traj_path, mmap_mode="r")
    ranges = [(a, traj.shape[0] if b is None else b) for a, b in ranges]
    top = md.load(pdb)
    heavy = top.topology.select("not element H")
    heavy_top = top.atom_slice(heavy)
    heavy_top.save_pdb(str(out / "topology_heavy.pdb"))
    ca = heavy_top.topology.select("name CA")
    native_md = md.load(native_pdb)
    native = native_md.atom_slice(native_md.topology.select("name CA")).xyz[0] * 10.0
    if len(native) != len(ca):
        raise SystemExit(f"native has {len(native)} CA, topology {len(ca)}")

    span = args.lag * args.steps  # frames covered by one rollout
    if args.n_starts % len(ranges):
        raise SystemExit(f"--n-starts must be a multiple of the {len(ranges)} held-out ranges")
    per = args.n_starts // len(ranges)  # history and the whole rollout stay inside one range
    starts = np.concatenate([np.linspace(a + args.lag, b - span - 1, per).astype(int) for a, b in ranges])

    system, _ = from_pdb(pdb)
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
    tail = np.concatenate([np.asarray(traj[a:b:5])[:, ca] for a, b in ranges])  # held-out MD, every 1 ns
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
        "system": args.system, "label": label, "native": Path(native_pdb).stem,
        "held_out_us": sum(b - a for a, b in ranges) * 0.2 / 1000,
        "checkpoint": args.checkpoint, "starts": starts.tolist(), "lag_ns": args.lag * 0.2, "steps": args.steps,
        "duration_us": span * 0.2 / 1000, "folded_threshold_A": args.folded,
        "model": stats(model_rmsd), "md_paired": stats(md_rmsd),
        "md_tail": {"mean_rmsd_A": float(tail_rmsd.mean()), "sd_rmsd_A": float(tail_rmsd.std()),
                    "folded_fraction": float((tail_rmsd < args.folded).mean()), "n_frames": int(len(tail_rmsd))},
        "paired_mean_rmsd_diff_A": float(d.mean()), "paired_mean_rmsd_diff_ci": boot(d),
        "rmsd_autocorr_5ns": {"model": lag1_autocorr(model_rmsd), "md": lag1_autocorr(md_rmsd)},
        "final_bond_rms_A": float(res.bond_drift[:, -1].mean()),  # [B, steps]: last step, all starts
    }
    np.savez(out / "rmsd.npz", model=model_rmsd, md=md_rmsd, md_dense=md_dense, tail=tail_rmsd, starts=starts,
             t_model_ns=args.lag * 0.2 * np.arange(1, args.steps + 1), t_dense_ns=0.2 * np.arange(span + 1))
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k not in ("model", "md_paired")}, indent=1))
    for k in ("model", "md_paired"):
        print(k, {a: b for a, b in summary[k].items() if not a.startswith("per_")})


if __name__ == "__main__":
    main()
