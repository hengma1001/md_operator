"""Score an ATLAS checkpoint on proteins it never trained on.

    python examples/eval_atlas.py runs/atlas_flowfull/final.pt --out runs/atlas_flowfull/eval_val.json

Endpoints are the ones pre-registered in ``docs/atlas_protocol.md``, computed
per held-out chain and then summarized with a bootstrap over **chains**, the
independent unit:

* **CA RMSF Pearson r** (primary). MD RMSF pools the chain's three 100 ns runs.
  The model runs ``--replicas`` rollouts of ``--rollout-steps`` steps at
  ``--rollout-lag`` frames, started from the real two-frame history at the start
  of each run (replica ``i`` starts in run ``i mod 3``). Its RMSF is computed
  the way MD's is: replicas are grouped into **sets of one per MD run** (3
  trajectories, one from each start), each set is pooled like MD's three runs,
  and the per-set profiles are averaged. Pooling all replicas at once instead
  compares 8 trajectories against 3, and more trajectories cover more space:
  that alone inflated the model/MD RMSF ratio by 0.06-0.08
  (``docs/atlas_protocol.md``, Amendment 2). Both sides are aligned the same
  way: CA superposition onto the first frame, then onto the mean.
* **RMSF scale**, mean model RMSF over mean MD RMSF per chain; correlation is
  blind to an overall over- or under-dispersion.
* **lag fraction** between ``--lag-short`` and ``--lag-long`` frames, from
  per-chain mean step sizes, ``(model ratio - 1) / (MD ratio - 1)``.
* **bond RMS** and **median closest non-bonded heavy-atom contact**, model and MD.
* **rollout drift**: the fraction of replicas whose CA-RMSD to their start
  exceeds 10 A at the end of the rollout.

``--guidance-strength`` turns on sampling-time steric guidance
(:mod:`md_operator.guidance`) for every sample drawn here, rollouts included.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from md_operator.data.features import from_pdb
from md_operator.data.trajectory import TrajectorySource
from md_operator.evaluation import Sampler, bonded_geometry, steric_clashes, step_size_response
from md_operator.model import FlowOperator
from md_operator.rollout import rollout
from md_operator.training import Trainer

DRIFT_A = 10.0


def _kabsch_align(x: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Superpose every frame of ``x`` [N, A, 3] onto ``ref`` [A, 3]."""
    xc = x - x.mean(1, keepdims=True)
    rc = ref - ref.mean(0)
    h = np.einsum("nai,aj->nij", xc, rc)
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(u @ vt))
    u[:, :, -1] *= d[:, None]
    return np.einsum("nai,nij->naj", xc, u @ vt)


def rmsf(frames: np.ndarray) -> np.ndarray:
    """Per-atom RMSF after alignment to the first frame and then to the mean."""
    a = _kabsch_align(frames, frames[0])
    a = _kabsch_align(a, a.mean(0))
    return np.sqrt(((a - a.mean(0)) ** 2).sum(-1).mean(0))


def matched_rmsf(frames: np.ndarray, n_runs: int) -> tuple[np.ndarray, np.ndarray]:
    """Model RMSF at MD's trajectory count.

    ``frames`` is ``[R, S, A, 3]`` with replica ``i`` started from MD run
    ``i mod n_runs``. Replicas are grouped into sets ``{k n_runs, ..., k n_runs +
    n_runs - 1}``, one trajectory per MD start; each set is pooled and its RMSF
    computed; the profiles are averaged over sets. Returns ``(mean profile,
    per-set profiles [n_sets, A])``.
    """
    n_rep = frames.shape[0]
    if n_rep % n_runs:
        raise ValueError(f"{n_rep} replicas is not a multiple of the {n_runs} MD runs")
    sets = np.stack([
        rmsf(frames[k: k + n_runs].reshape(-1, *frames.shape[2:])) for k in range(0, n_rep, n_runs)
    ])
    return sets.mean(0), sets


def ca_rmsd(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """CA-RMSD of each frame of ``a`` to the matching frame of ``b`` after superposition."""
    out = []
    for x, y in zip(a, b):
        xa = _kabsch_align(x[None], y)[0]
        out.append(np.sqrt(((xa - (y - y.mean(0))) ** 2).sum(-1).mean()))
    return np.asarray(out)


def boot_ci(values, stat=np.median, n_boot: int = 10_000, seed: int = 0) -> tuple[float, float]:
    v = np.asarray(values, dtype=float)
    idx = np.random.default_rng(seed).integers(0, len(v), (n_boot, len(v)))
    s = np.array([stat(v[i]) for i in idx])
    return float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint")
    parser.add_argument("--prepared-dir", default="data/atlas")
    parser.add_argument("--split", default=None, help="atlas_split.json; default: next to the checkpoint")
    parser.add_argument("--which", default="val", choices=["val", "train"])
    parser.add_argument("--max-chains", type=int, default=None)
    parser.add_argument("--replicas", type=int, default=9, help="a multiple of the MD run count (3 for ATLAS)")
    parser.add_argument("--rollout-steps", type=int, default=100)
    parser.add_argument("--rollout-lag", type=int, default=5, help="frames; 5 = 1 ns")
    parser.add_argument("--lag-short", type=int, default=1)
    parser.add_argument("--lag-long", type=int, default=100)
    parser.add_argument("--lag-starts", type=int, default=24, help="per chain")
    parser.add_argument("--geom-starts", type=int, default=4, help="per chain, bonds and clashes")
    parser.add_argument("--ode-steps", type=int, default=32)
    parser.add_argument("--guidance-strength", type=float, default=0.0, help="steric guidance; 0 disables it")
    parser.add_argument("--guidance-steps", type=int, default=6)
    parser.add_argument("--guidance-min-dist", type=float, default=2.3)
    parser.add_argument("--md-runs", type=int, default=None,
                        help="score against the first N MD runs only (default all; MSR_cath2 has ~40)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    import mdtraj as md

    ckpt = Path(args.checkpoint)
    split = json.loads(Path(args.split or ckpt.parent / "atlas_split.json").read_text())
    manifest = {c["name"]: c for c in json.loads((Path(args.prepared_dir) / "manifest.json").read_text())["chains"]}
    names = split[args.which][: args.max_chains]

    model = Trainer.load_model(ckpt, device=args.device)
    flow = FlowOperator(model)
    guidance = (
        dict(strength=args.guidance_strength, steps=args.guidance_steps, min_dist=args.guidance_min_dist)
        if args.guidance_strength > 0
        else None
    )
    sampler = Sampler(model, device=args.device, n_samples=16, ode_steps=args.ode_steps, guidance_spec=guidance)

    rows = []
    for ci, name in enumerate(names):
        t0 = time.time()
        c = manifest[name]
        system, _ = from_pdb(c["topology"])
        system = system.to(args.device)
        top = md.load(c["topology"]).topology
        heavy = top.select("not element H")
        ca_set = set(top.select("name CA").tolist())
        ca = np.array([i for i, a in enumerate(heavy) if int(a) in ca_set])
        all_runs = [np.load(r["path"], mmap_mode="r") for r in c["runs"]]
        runs = all_runs[: args.md_runs]
        # MD self-agreement: RMSF of the next len(runs) runs, when the chain has them
        nxt = all_runs[len(runs): 2 * len(runs)]
        md_self = (rmsf(np.concatenate([np.asarray(r)[:, ca] for r in nxt]))
                   if args.md_runs and len(nxt) == len(runs) else None)
        src = TrajectorySource(np.asarray(runs[0], dtype=np.float32), system, frame_interval_ps=c["frame_interval_ps"],
                               temperature_k=c["temperature_k"], name=name)

        md_rmsf = rmsf(np.concatenate([np.asarray(r)[:, ca] for r in runs]))

        lag = args.rollout_lag
        hist = torch.from_numpy(np.stack([np.asarray(runs[i % len(runs)][[0, lag]]) for i in range(args.replicas)]))
        res = rollout(flow, system.expand(args.replicas), hist.to(args.device, torch.float32),
                      n_steps=args.rollout_steps, lag_ps=lag * c["frame_interval_ps"], steps=args.ode_steps,
                      generator=torch.Generator(device=args.device).manual_seed(0), guidance_spec=guidance)
        frames = res.frames.float().cpu().numpy()[:, :, ca]  # [R, S, nCA, 3]
        model_rmsf, set_rmsf = matched_rmsf(frames, len(runs))
        r = float(np.corrcoef(md_rmsf, model_rmsf)[0, 1])
        # the old, mismatched figure, kept for comparison with earlier results
        pooled_all = rmsf(frames.reshape(-1, *frames.shape[2:]))
        drift = ca_rmsd(frames[:, -1], hist[:, -1].numpy()[:, ca])
        # the same measure on MD: each scored run's frame at the rollout's end time vs its start frame
        end = lag * (args.rollout_steps + 1)
        md_drift = np.array([ca_rmsd(np.asarray(r[[end]])[:, ca], np.asarray(r[[lag]])[:, ca])[0]
                             for r in runs if len(r) > end])

        steps = step_size_response(sampler, system, src, lags=[args.lag_short, args.lag_long], n_starts=args.lag_starts)
        bonds = bonded_geometry(sampler, system, src, lag=lag, n_starts=args.geom_starts)
        clash = steric_clashes(sampler, system, src, lag=lag, n_starts=args.geom_starts)
        row = {
            "name": name, "n_residues": c["n_residues"], "rmsf_pearson": r,
            "md_rmsf_mean_A": float(md_rmsf.mean()), "model_rmsf_mean_A": float(model_rmsf.mean()),
            "md_rmsf_A": md_rmsf.tolist(), "model_rmsf_A": model_rmsf.tolist(),
            "rmsf_scale": float(model_rmsf.mean() / md_rmsf.mean()),
            "rmsf_scale_per_set": (set_rmsf.mean(1) / md_rmsf.mean()).tolist(),
            "md_self_pearson": None if md_self is None else float(np.corrcoef(md_rmsf, md_self)[0, 1]),
            "md_self_scale": None if md_self is None else float(md_self.mean() / md_rmsf.mean()),
            "rmsf_pearson_pooled_all": float(np.corrcoef(md_rmsf, pooled_all)[0, 1]),
            "rmsf_scale_pooled_all": float(pooled_all.mean() / md_rmsf.mean()),
            "drift_rmsd_A": drift.tolist(), "md_drift_rmsd_A": md_drift.tolist(), "final_bond_rms_A": float(res.bond_drift[:, -1].mean()),  # [R, steps]: last step, all replicas
            "md_step_A": [s["md_step_A"] for s in steps], "model_step_A": [s["model_step_A"] for s in steps],
            "md_bond_rms_A": bonds["md_bond_rms_A"], "model_bond_rms_A": bonds["model_bond_rms_A"],
            "md_contact_A": clash["md_worst_contact_A"], "model_contact_A": clash["model_worst_contact_A"],
            "md_worst_A": clash["md_worst_A"], "model_worst_A": clash["model_worst_A"],
        }
        rows.append(row)
        print(f"[{ci + 1}/{len(names)}] {name} L={c['n_residues']} rmsf r={r:.3f} "
              f"(MD {row['md_rmsf_mean_A']:.2f} / model {row['model_rmsf_mean_A']:.2f} A, x{row['rmsf_scale']:.2f}) "
              f"drift>{DRIFT_A:.0f}A {np.mean(drift > DRIFT_A):.2f} bond {row['model_bond_rms_A']:.3f} "
              f"{time.time() - t0:.0f}s", flush=True)

    pr = np.array([x["rmsf_pearson"] for x in rows])
    sc = np.array([x["rmsf_scale"] for x in rows])
    md_s, mo_s = np.array([x["md_step_A"] for x in rows]), np.array([x["model_step_A"] for x in rows])

    def frac(idx):
        md_ratio = md_s[idx, 1].mean() / md_s[idx, 0].mean()
        mo_ratio = mo_s[idx, 1].mean() / mo_s[idx, 0].mean()
        return (mo_ratio - 1) / (md_ratio - 1)

    boot = np.random.default_rng(0).integers(0, len(rows), (10_000, len(rows)))
    fr = np.array([frac(i) for i in boot])
    drift_all = np.array([x["drift_rmsd_A"] for x in rows])
    summary = {
        "checkpoint": str(ckpt), "which": args.which, "n_chains": len(rows),
        "rmsf_pearson_median": float(np.median(pr)), "rmsf_pearson_median_ci": boot_ci(pr),
        "rmsf_pearson_mean": float(pr.mean()),
        **({} if any(x["md_self_pearson"] is None for x in rows) else {
            "md_self_pearson_median": float(np.median([x["md_self_pearson"] for x in rows])),
            "md_self_pearson_median_ci": boot_ci([x["md_self_pearson"] for x in rows]),
            "md_self_scale_median": float(np.median([x["md_self_scale"] for x in rows])),
            "model_minus_md_self_pearson_median_ci": boot_ci([x["rmsf_pearson"] - x["md_self_pearson"] for x in rows]),
        }),
        "rmsf_scale_median": float(np.median(sc)), "rmsf_scale_median_ci": boot_ci(sc),
        "rmsf_pearson_pooled_all_median": float(np.median([x["rmsf_pearson_pooled_all"] for x in rows])),
        "rmsf_scale_pooled_all_median": float(np.median([x["rmsf_scale_pooled_all"] for x in rows])),
        "lag_fraction": float(frac(np.arange(len(rows)))),
        "lag_fraction_ci": (float(np.percentile(fr, 2.5)), float(np.percentile(fr, 97.5))),
        "md_lag_ratio": float(md_s[:, 1].mean() / md_s[:, 0].mean()),
        "model_lag_ratio": float(mo_s[:, 1].mean() / mo_s[:, 0].mean()),
        "model_bond_rms_A": float(np.mean([x["model_bond_rms_A"] for x in rows])),
        "md_bond_rms_A": float(np.mean([x["md_bond_rms_A"] for x in rows])),
        "model_contact_A": float(np.mean([x["model_contact_A"] for x in rows])),
        "md_contact_A": float(np.mean([x["md_contact_A"] for x in rows])),
        "drift_fraction": float((drift_all > DRIFT_A).mean()),
        "md_drift_fraction": float(np.mean(np.concatenate([x["md_drift_rmsd_A"] for x in rows]) > DRIFT_A))
        if any(len(x["md_drift_rmsd_A"]) for x in rows) else None,
        "model_frames_below_2p2_A": float(np.mean(np.concatenate([x["model_worst_A"] for x in rows]) < 2.2)),
        "md_frames_below_2p2_A": float(np.mean(np.concatenate([x["md_worst_A"] for x in rows]) < 2.2)),
        "rmsf_pooling": "sets of one replica per MD run, averaged",
        "rollout": {"replicas": args.replicas, "steps": args.rollout_steps, "lag_frames": args.rollout_lag},
        "md_runs": args.md_runs,
        "guidance": guidance,
    }
    print(json.dumps(summary, indent=1))
    if args.out:
        Path(args.out).write_text(json.dumps({"summary": summary, "chains": rows}, indent=1))


if __name__ == "__main__":
    main()
