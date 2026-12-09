"""Zero-shot test of an ATLAS checkpoint on barnase-barstar association.

    # rollouts, one shard per GPU
    CUDA_VISIBLE_DEVICES=0 python examples/eval_barnase_barstar.py runs/atlas_flowfull/final.pt \\
        --out runs/bnbs_zeroshot --shard 0/4
    # then score all shards
    python examples/eval_barnase_barstar.py --analyze --out runs/bnbs_zeroshot

Data: ``examples/prepare_barnase_barstar.py`` (Plattner et al. 2017, 1,553
runs of 200 ns at 1 ns). Every run is out of distribution for the model: two
chains (the cross-chain pair feature was never seen in training, since ATLAS
chains are single), and free rigid-body diffusion of one protein relative to
the other.

Starts. Every run that starts unbound (fnat < 0.1 at frame 0; 716 runs), one
replica each, and ``--n-bound`` runs drawn at random (seed 0) from those that
start bound (fnat >= 0.5), ``--bound-replicas`` replicas each. From each, the
model rolls out ``--steps`` steps of ``--lag`` frames from the real MD frames
0 and ``lag`` (default 39 x 5 ns, ending at 200 ns), and is scored against the
same run's MD at the same times. The first model step, from MD history, is
also the one-step test.

Encoding (``--encoding``). ``two_chain`` gives each protein its own chain id,
so every cross-protein pair gets the "different chain" pair feature, which
the model has never seen. ``one_chain`` (the default) keeps one chain id and
shifts barstar's residue numbers so that every cross-protein offset is above
``relpos_max_offset``: each such pair falls in the "far apart in sequence"
bin the model has seen on every ATLAS chain, and there is no false peptide
neighbour at the junction. Measured before the runs on two starts: as two
chains the complex collapses into itself within 20 ns (COM 24 -> 10 A, bond
RMS 0.4 A); as one chain it behaves (docs/barnase_barstar.md).

Per frame: barnase-barstar centre-of-mass distance, fnat (fraction of the 47
crystal interface contacts formed), worst cross-chain heavy-atom contact, and
bond RMS. Bound starts also keep CA coordinates, for per-chain RMSF against
the bound MD.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from md_operator.data.features import from_pdb
from md_operator.model import FlowOperator
from md_operator.rollout import rollout
from md_operator.training import Trainer

DATA = Path("data/barnase_barstar")
BOUND, UNBOUND = 0.5, 0.1


def load_data():
    m = json.loads((DATA / "manifest.json").read_text())
    f = np.load(DATA / "frames.npz")
    X = np.load(DATA / "coords.npy", mmap_mode="r")
    return m, f, X


def starts(m, f, n_bound: int, bound_reps: int) -> list[tuple[int, str, int]]:
    """[(run, kind, replica)]: every unbound start once, then the bound sample."""
    q0 = f["fnat"][np.array(m["offsets"])]
    unbound = np.where(q0 < UNBOUND)[0]
    bound = np.sort(np.random.default_rng(0).choice(np.where(q0 >= BOUND)[0], n_bound, replace=False))
    return [(int(k), "unbound", 0) for k in unbound] + [(int(k), "bound", r) for k in bound for r in range(bound_reps)]


class Scorer:
    """COM distance, fnat, worst cross-chain contact for frames [..., A, 3] in Angstrom."""

    def __init__(self, m, top):
        import prepare_barnase_barstar as prep

        self.na = m["n_barnase_atoms"]
        self.contacts = np.array(m["contacts"])
        groups = prep.residue_groups(top)
        self.ai = [torch.as_tensor(groups[i]) for i in self.contacts[:, 0]]
        self.aj = [torch.as_tensor(groups[j]) for j in self.contacts[:, 1]]
        self.formed = prep.FORMED_CUTOFF_A

    @torch.no_grad()
    def __call__(self, x: torch.Tensor) -> dict[str, np.ndarray]:
        x = x.float()
        a, b = x[..., : self.na, :], x[..., self.na :, :]
        com = (b.mean(-2) - a.mean(-2)).norm(dim=-1)
        formed = torch.stack([torch.cdist(x[..., i, :], x[..., j, :]).flatten(-2).min(-1).values < self.formed
                              for i, j in zip(self.ai, self.aj)], -1)
        worst = torch.cdist(a, b).flatten(-2).min(-1).values
        return {"com_A": com.cpu().numpy(), "fnat": formed.float().mean(-1).cpu().numpy(),
                "worst_A": worst.cpu().numpy()}


def encode(system, encoding: str, n_barnase_res: int, max_offset: int):
    if encoding == "two_chain":
        return system
    system.asym_id[:] = 0
    system.entity_id[:] = 0
    ri = system.residue_index
    ri[:, n_barnase_res:] += ri[:, n_barnase_res - 1 : n_barnase_res] - ri[:, n_barnase_res : n_barnase_res + 1] + max_offset + 1
    return system


@torch.no_grad()
def relative_moves(prev: torch.Tensor, frames: torch.Tensor, na: int) -> torch.Tensor:
    """Barstar COM displacement in barnase's frame per step: [B, S] from prev [B, A, 3], frames [B, S, A, 3]."""
    x = torch.cat([prev.unsqueeze(1), frames], 1).float()
    a = x[:, :, :na]
    ca_ = a - a.mean(-2, keepdim=True)
    p, q = ca_[:, :-1], ca_[:, 1:]  # superpose step t+1's barnase onto step t's
    u, _, vt = torch.linalg.svd(q.transpose(-1, -2) @ p)
    d = torch.sign(torch.linalg.det(u @ vt))
    u = torch.cat([u[..., :-1], u[..., -1:] * d[..., None, None]], -1)
    rot = u @ vt
    rel = x[:, :, na:].mean(-2) - a.mean(-2)  # [B, S+1, 3]
    return ((rel[:, 1:].unsqueeze(-2) @ rot).squeeze(-2) - rel[:, :-1]).norm(dim=-1)


def run(args) -> None:
    import mdtraj as md

    m, f, X = load_data()
    top = md.load(str(DATA / "topology_heavy.pdb")).topology
    ca = top.select("name CA")
    jobs = starts(m, f, args.n_bound, args.bound_replicas)
    if args.only:
        jobs = [j for j in jobs if j[1] == args.only]
    i, n = map(int, args.shard.split("/"))
    jobs = jobs[i::n]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    model = Trainer.load_model(args.checkpoint, device=args.device)
    flow = FlowOperator(model)
    system, _ = from_pdb(DATA / "topology_heavy.pdb")
    system = encode(system, args.encoding, top.chain(0).n_residues, model.config.relpos_max_offset).to(args.device)
    guidance = dict(strength=args.guidance_strength, steps=6, min_dist=2.3) if args.guidance_strength > 0 else None
    score = Scorer(m, top)
    off = np.array(m["offsets"])
    lag = args.lag
    res = {k: [] for k in ("run", "kind", "replica", "com_A", "fnat", "worst_A", "bond_rms_A", "ca", "step_A", "rel_move_A")}
    for b0 in range(0, len(jobs), args.batch):
        t0 = time.time()
        batch = jobs[b0 : b0 + args.batch]
        hist = torch.from_numpy(np.stack([np.asarray(X[[off[k], off[k] + lag]]) for k, _, _ in batch]))
        # a distinct generator stream per (run, replica), independent of batching
        gen = torch.Generator(device=args.device).manual_seed(args.seed * 1_000_003 + batch[0][0] * 10 + batch[0][2])
        r = rollout(flow, system.expand(len(batch)), hist.to(args.device, torch.float32), n_steps=args.steps,
                    lag_ps=lag * m["frame_interval_ps"], steps=args.ode_steps, generator=gen, guidance_spec=guidance)
        frames = r.frames  # [B, S, A, 3]
        s = score(frames)
        rel = relative_moves(hist[:, -1].to(frames.device), frames, score.na).cpu().numpy()
        for bi, (k, kind, rep) in enumerate(batch):
            res["run"].append(k); res["kind"].append(kind); res["replica"].append(rep)
            for key in ("com_A", "fnat", "worst_A"):
                res[key].append(s[key][bi])
            res["bond_rms_A"].append(r.bond_drift[bi].float().cpu().numpy())
            res["step_A"].append(r.step_displacement[bi].float().cpu().numpy())
            res["rel_move_A"].append(rel[bi])
            res["ca"].append(frames[bi][:, ca].half().cpu().numpy() if kind == "bound" else np.zeros((0,)))
        print(f"[{b0 + len(batch)}/{len(jobs)}] {time.time() - t0:.0f}s "
              f"fnat end {s['fnat'][:, -1].mean():.2f} com end {s['com_A'][:, -1].mean():.1f} "
              f"bond {r.bond_drift[:, -1].float().mean():.3f}", flush=True)
    ca_arr = np.empty(len(res["ca"]), dtype=object)
    ca_arr[:] = res["ca"]
    np.savez(out / f"shard{i}of{n}.npz", run=np.array(res["run"]), kind=np.array(res["kind"]),
             replica=np.array(res["replica"]), com_A=np.array(res["com_A"]), fnat=np.array(res["fnat"]),
             worst_A=np.array(res["worst_A"]), bond_rms_A=np.array(res["bond_rms_A"]),
             step_A=np.array(res["step_A"]), rel_move_A=np.array(res["rel_move_A"]), ca=ca_arr,
             meta=json.dumps({"checkpoint": args.checkpoint, "lag": lag, "steps": args.steps,
                              "guidance": guidance, "ode_steps": args.ode_steps, "seed": args.seed,
                              "encoding": args.encoding}))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", nargs="?")
    p.add_argument("--out", required=True)
    p.add_argument("--shard", default="0/1")
    p.add_argument("--n-bound", type=int, default=32)
    p.add_argument("--bound-replicas", type=int, default=3)
    p.add_argument("--lag", type=int, default=5, help="frames of 1 ns")
    p.add_argument("--steps", type=int, default=39)
    p.add_argument("--ode-steps", type=int, default=32)
    p.add_argument("--guidance-strength", type=float, default=0.05)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--encoding", default="one_chain", choices=["one_chain", "two_chain"])
    p.add_argument("--only", default=None, choices=["bound", "unbound"], help="restrict the starts")
    p.add_argument("--device", default="cuda")
    p.add_argument("--analyze", action="store_true")
    args = p.parse_args()
    if args.analyze:
        import analyze_barnase_barstar

        analyze_barnase_barstar.analyze(args.out)
    else:
        run(args)


if __name__ == "__main__":
    main()
