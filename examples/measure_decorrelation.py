"""Emulator CA-RMSD-to-native series, for tau_int at matched series length.

Run this at the *same* number of steps as the reference MD series you intend to
compare against, then estimate both with ``md_operator.kinetics``. Comparing a
short emulator chain against a long MD one is how this project reported a 27x
decorrelation speed-up that did not exist.

    python examples/measure_decorrelation.py --steps 4460    # 22.3 us, matches
                                                             # the held-out MD

Chains that leave the physical range should be excluded before estimating tau;
at 22.3 us about half of them do.
"""
import argparse, time, numpy as np, torch, mdtraj as md
from md_operator.data.features import from_pdb
from md_operator.data.trajectory import TrajectorySource
from md_operator.model.geometry import rigid_align, rmsd
from md_operator.model.flow import FlowOperator
from md_operator.rollout import rollout, seed_history
from md_operator.training import Trainer

PDB = "/nfs/lambda_stor_01/homes/heng.ma/Research/FoldingTraj/1FME-0/1FME-0-protein/1FME-0.pdb"
NATIVE = "/nfs/lambda_stor_01/homes/heng.ma/Research/FoldingTraj/1FME-0/1FME.pdb"
VAL_START, DT_PS, LAG_NS = 1_003_000, 200.0, 5.0

ap = argparse.ArgumentParser()
ap.add_argument("--steps", type=int, default=300)
ap.add_argument("--chains", type=int, default=8)
ap.add_argument("--ode-steps", type=int, default=32)
ap.add_argument("--checkpoint", default="runs/bba_1fme_fixed/final.pt")
ap.add_argument("--out", default="runs/lagresp/emul_ca_rmsd_5ns.npy")
a = ap.parse_args()

top = md.load(PDB).topology
heavy = top.select("not element H")
ca_glob = set(top.select("name CA").tolist())
ca = torch.tensor([i for i, at in enumerate(heavy) if int(at) in ca_glob], dtype=torch.long).cuda()
nat_md = md.load(NATIVE)
native = torch.from_numpy(np.array(nat_md.atom_slice(nat_md.topology.select("name CA")).xyz[0] * 10.0,
                                   dtype=np.float32)).unsqueeze(0).cuda()

system, _ = from_pdb(PDB)
coords = np.load("data/1FME-0_heavy.npy", mmap_mode="r")[VAL_START:]
src = TrajectorySource(coords, system, frame_interval_ps=DT_PS, temperature_k=325.0)
model = Trainer.load_model(a.checkpoint, device="cuda")
cfg = model.config
system = system.to("cuda").expand(a.chains)

# seed each chain from a different, widely separated MD frame
seeds = np.linspace(0, src.num_frames - 1, a.chains + 2).astype(int)[1:-1]
first = torch.from_numpy(np.array(coords[seeds], dtype=np.float32)).cuda()
hist = seed_history(first, cfg.history_len)

w = torch.ones(a.chains, ca.numel(), device="cuda")
ref = native.expand(a.chains, -1, -1)
series, t0 = [], time.time()

def cb(i, frame):
    f = frame[:, ca]
    series.append(rmsd(rigid_align(f, ref, w), ref, w).cpu().numpy())
    if (i + 1) % 25 == 0:
        el = time.time() - t0
        print(f"  step {i+1}/{a.steps}  {el:.0f}s  ({el/(i+1):.2f}s/step, "
              f"eta {(a.steps-i-1)*el/(i+1)/60:.0f} min)", flush=True)

print(f"{a.chains} chains x {a.steps} steps at {LAG_NS} ns = "
      f"{a.steps*LAG_NS/1000:.1f} us per chain, {a.chains*a.steps*LAG_NS/1000:.1f} us total")
rollout(FlowOperator(model), system, hist, n_steps=a.steps, lag_ps=LAG_NS * 1000.0,
        temperature_k=325.0 if cfg.temperature_conditioning else None,
        config=cfg, callback=cb, steps=a.ode_steps)

x = np.stack(series, axis=1)   # [chains, steps]
np.save(a.out, x)
print(f"saved {a.out}  shape {x.shape}")
print(f"CA-RMSD: mean {x.mean():.2f} A, sd {x.std():.2f} A, per-chain means "
      + " ".join(f"{v:.2f}" for v in x.mean(1)))
print("done")
