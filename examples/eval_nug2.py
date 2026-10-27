"""Score a NuG2 model on its interleaved held-out blocks, pooled.

NuG2 folds and unfolds on a ~40 us timescale, so its held-out blocks are wildly
unequal: of the eight, two are 0% folded and two are over 85%. Scoring on any
one of them measures that block's ensemble rather than the model, which is the
same mistake -- in miniature -- as holding out the tail.

So every metric here is computed per block and pooled over the start points of
all eight, with intervals bootstrapped over those pooled starts.

    python examples/eval_nug2.py runs/nug2/final.pt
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
    infer_bonds,
    semigroup_consistency,
)
from md_operator.training import Trainer

PDB = "/nfs/lambda_stor_01/homes/heng.ma/Research/FoldingTraj/Protein-G/NuG2-0-protein/NuG2-0.pdb"
TRAJ = "data/NuG2-0_heavy.npy"
N_FRAMES, N_BLOCKS, OFFSET = 1_849_251, 40, 4
DT, TEMPERATURE = 200.0, 350.0


def held_out_blocks() -> list[tuple[int, int]]:
    """The same blocks train_nug2.yaml holds out, derived the same way."""
    edges = [round(k * N_FRAMES / N_BLOCKS) for k in range(N_BLOCKS + 1)]
    return [(edges[k], edges[k + 1]) for k in range(OFFSET, N_BLOCKS, 5)]


def boot(values: np.ndarray, n: int = 20000, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return values[rng.integers(0, len(values), (n, len(values)))].mean(1)


def ci(a: np.ndarray) -> tuple[float, float]:
    lo, hi = np.percentile(a, [2.5, 97.5])
    return float(lo), float(hi)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("checkpoint")
    ap.add_argument("--lags", default="1,5,25,125,625", help="frames; 200 ps each")
    ap.add_argument("--starts-per-block", type=int, default=12)
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--ode-steps", type=int, default=32)
    ap.add_argument("--bond-lag", type=int, default=25)
    ap.add_argument("--semigroup-lag", type=int, default=25, help="short lag in frames; long is twice it")
    ap.add_argument("--semigroup-starts", type=int, default=8, help="per block")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    lags = [int(v) for v in a.lags.split(",")]

    system, _ = from_pdb(PDB)
    coords = np.load(TRAJ, mmap_mode="r")
    system = system.to("cuda")
    infer_bonds(system)
    mask = system.ref_mask[0].bool()
    model = Trainer.load_model(a.checkpoint, device="cuda")
    sampler = Sampler(model, device="cuda", n_samples=a.samples, ode_steps=a.ode_steps)
    blocks = held_out_blocks()

    print(f"checkpoint : {a.checkpoint}")
    print(f"held out   : {len(blocks)} blocks, {sum(hi - lo for lo, hi in blocks):,} frames "
          f"({sum(hi - lo for lo, hi in blocks) * DT / 1e6:.0f} us)\n")

    md_steps = {lag: [] for lag in lags}
    model_steps = {lag: [] for lag in lags}
    bond = []
    sg_direct, sg_composed = [], []

    for bi, (lo, hi) in enumerate(blocks):
        src = TrajectorySource(coords[lo:hi], system, frame_interval_ps=DT, temperature_k=TEMPERATURE)
        for lag in lags:
            for start in _starts(src.num_frames, lag, a.starts_per_block):
                hist, y_true = _md_reference(src, system, sampler.cfg, start, lag, "cuda")
                md_steps[lag].append(float(torch.sqrt((y_true[0][mask] ** 2).sum(-1).mean())))
                drawn = sampler.draw(system, hist, lag * DT, TEMPERATURE, seed=start + bi * 10**6)
                disp = drawn - hist[:, -1]
                model_steps[lag].append(float(torch.sqrt((disp[:, mask] ** 2).sum(-1).mean())))
                if lag == a.bond_lag:
                    bond.append(float(_bond_deviation(system.expand(drawn.shape[0]), drawn).mean()))
        if a.semigroup_starts:
            sg = semigroup_consistency(
                sampler, system, src, lag=a.semigroup_lag,
                n_starts=a.semigroup_starts, n_md_starts=256, seed=bi * 10**6,
            )
            sg_direct.append(np.asarray(sg["direct_values_A"]))
            sg_composed.append(np.asarray(sg["composed_values_A"]))
        print(f"  block {bi + 1}/{len(blocks)} done", flush=True)

    print(f"\n=== step size vs lag, pooled over {len(blocks)} blocks ===")
    print(f"{'lag (ns)':>9} {'MD (A)':>9} {'model (A)':>10} {'ratio':>7} {'n':>6}")
    for lag in lags:
        m, g = np.mean(md_steps[lag]), np.mean(model_steps[lag])
        print(f"{lag * DT / 1000:>9g} {m:>9.2f} {g:>10.2f} {g / m:>7.2f} {len(md_steps[lag]):>6}")

    short, long = lags[0], lags[-1]
    mdr = boot(np.array(md_steps[long])) / boot(np.array(md_steps[short]), seed=1)
    mor = boot(np.array(model_steps[long]), seed=2) / boot(np.array(model_steps[short]), seed=3)
    frac = 100 * (mor - 1) / np.where(np.abs(mdr - 1) < 1e-9, np.nan, mdr - 1)
    print(f"\n  lag response {lags[0] * DT / 1000:g} -> {lags[-1] * DT / 1000:g} ns:")
    print(f"    MD    x{mdr.mean():.2f} [{ci(mdr)[0]:.2f}, {ci(mdr)[1]:.2f}]")
    print(f"    model x{mor.mean():.2f} [{ci(mor)[0]:.2f}, {ci(mor)[1]:.2f}]"
          f"   -> {np.nanmedian(frac):.0f}% of required [{ci(frac[~np.isnan(frac)])[0]:.0f}%, "
          f"{ci(frac[~np.isnan(frac)])[1]:.0f}%]")

    if sg_direct:
        d, c = np.concatenate(sg_direct), np.concatenate(sg_composed)
        ratio = boot(c, seed=4) / boot(d, seed=5)
        lo, hi = ci(ratio)
        short_ns = a.semigroup_lag * DT / 1000
        print(f"\n=== semigroup: one step of {2 * short_ns:g} ns vs two of {short_ns:g} ns, "
              f"pooled ({len(d)} samples) ===")
        print(f"  direct {d.mean():.2f} A   composed {c.mean():.2f} A")
        print(f"  composed / direct = {ratio.mean():.3f}  95% CI [{lo:.3f}, {hi:.3f}]"
              f"   -> {'violated' if lo > 1 or hi < 1 else 'holds within noise'}")

    b = np.array(bond)
    bb = boot(b)
    print(f"\n=== bond RMS at {a.bond_lag * DT / 1000:g} ns, pooled ({len(b)} starts) ===")
    print(f"  model {b.mean():.4f} A  [{ci(bb)[0]:.4f}, {ci(bb)[1]:.4f}]   (MD floor 0.046 A)")

    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            json.dump({
                "blocks": blocks,
                "lags_frames": lags,
                "md_steps_A": {str(k): v for k, v in md_steps.items()},
                "model_steps_A": {str(k): v for k, v in model_steps.items()},
                "bond_rms_A": b.tolist(),
                "semigroup": ({"direct_A": d.tolist(), "composed_A": c.tolist(),
                               "ratio": float(ratio.mean()), "ratio_ci": ci(ratio)}
                              if sg_direct else None),
                "lag_response": {"md": float(mdr.mean()), "md_ci": ci(mdr),
                                 "model": float(mor.mean()), "model_ci": ci(mor),
                                 "fraction": float(np.nanmedian(frac)),
                                 "fraction_ci": ci(frac[~np.isnan(frac)])},
            }, fh, indent=2)
        print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
