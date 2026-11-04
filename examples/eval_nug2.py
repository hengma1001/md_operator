"""Score a NuG2 model on its interleaved held-out blocks, pooled.

NuG2 folds and unfolds on a ~40 us timescale, so its held-out blocks are wildly
unequal: of the eight, two are 0% folded and two are over 85%. Scoring on any
one of them measures that block's ensemble rather than the model, which is the
same mistake -- in miniature -- as holding out the tail.

So every metric here is computed per block and pooled over the start points of
all eight, with intervals bootstrapped over those pooled starts.

Conformational coverage needs the same care twice over: its reference band is a
percentile of the MD ensemble, so taking it from one block that never folds
would score the model against a landscape the protein does not have. The band
here comes from all eight blocks at once, and the rollouts start in each.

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
    bootstrap_mean,
    conformational_coverage,
    infer_bonds,
    per_atom_mobility,
    percentile_ci,
    semigroup_consistency,
    steric_clashes,
)
from md_operator import parallel
from md_operator.model.flow import few_step_warning
from md_operator.training import Trainer

PDB = "/nfs/lambda_stor_01/homes/heng.ma/Research/FoldingTraj/Protein-G/NuG2-0-protein/NuG2-0.pdb"
#: Unlike 1FME's, this structure file *is* a folded conformation -- the
#: trajectory comes within 0.68 A C-alpha RMSD of it and sits below 2.5 A for
#: 48.5% of its length -- so it serves as the native reference and no
#: experimental structure has to be fetched to define the folded basin.
NATIVE_PDB = PDB
TRAJ = "data/NuG2-0_heavy.npy"
N_FRAMES, N_BLOCKS, OFFSET = 1_849_251, 40, 4
DT, TEMPERATURE = 200.0, 350.0


def held_out_blocks() -> list[tuple[int, int]]:
    """The same blocks train_nug2.yaml holds out, derived the same way."""
    edges = [round(k * N_FRAMES / N_BLOCKS) for k in range(N_BLOCKS + 1)]
    return [(edges[k], edges[k + 1]) for k in range(OFFSET, N_BLOCKS, 5)]


def boot(values: np.ndarray, seed: int = 0) -> np.ndarray:
    return bootstrap_mean(values, seed=seed)


ci = percentile_ci


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("checkpoint")
    ap.add_argument("--lags", default="1,5,25,125,625", help="frames; 200 ps each")
    ap.add_argument("--starts-per-block", type=int, default=12)
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--ode-steps", type=int, default=32)
    ap.add_argument("--space", default="auto", choices=("auto", "sigma", "t"),
                    help="integrate the ODE in sigma (EDM) or in t (flow matching); auto is t at <=8 steps")
    ap.add_argument("--schedule", default="karras", choices=("karras", "linear", "shifted"))
    ap.add_argument("--bond-lag", type=int, default=25)
    ap.add_argument("--semigroup-lag", type=int, default=25, help="short lag in frames; long is twice it")
    ap.add_argument("--semigroup-starts", type=int, default=8, help="per block")
    ap.add_argument("--native-pdb", default=NATIVE_PDB)
    ap.add_argument("--folded-threshold", type=float, default=2.5,
                    help="CA-RMSD to native below which a frame counts as folded")
    ap.add_argument("--mobility-starts", type=int, default=12, help="per block")
    ap.add_argument("--clash-starts", type=int, default=12, help="per block")
    ap.add_argument("--coverage-steps", type=int, default=200, help="rollout steps per block; 0 skips coverage")
    ap.add_argument("--coverage-replicas", type=int, default=8, help="per block")
    ap.add_argument("--coverage-burn-in", type=int, default=50,
                    help="leading rollout steps discarded; the printed trace shows whether it is enough")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    # under torchrun: one GPU per rank, start points sharded, rank 0 prints and writes
    device = parallel.init("cuda")
    lags = [int(v) for v in a.lags.split(",")]

    import mdtraj as md

    system, _ = from_pdb(PDB)
    coords = np.load(TRAJ, mmap_mode="r")

    # C-alpha, matched by residue order. NuG2's .mae lists every heavy atom
    # before every hydrogen, so the heavy-atom indices the trajectory uses are
    # the file's own order with hydrogens dropped -- not a re-sort.
    topology = md.load(PDB).topology
    heavy = topology.select("not element H")
    ca_global = set(topology.select("name CA").tolist())
    ca_subset = torch.tensor([i for i, a in enumerate(heavy) if int(a) in ca_global], dtype=torch.long)
    native_md = md.load(a.native_pdb)
    native = torch.from_numpy(
        np.array(native_md.xyz[0][heavy][ca_subset.numpy()] * 10.0, dtype=np.float32)
    ).unsqueeze(0)

    system = system.to(device)
    infer_bonds(system)
    mask = system.ref_mask[0].bool()
    model = Trainer.load_model(a.checkpoint, device=device)
    sampler = Sampler(model, device=device, n_samples=a.samples, ode_steps=a.ode_steps,
                      space=a.space, schedule=a.schedule)
    blocks = held_out_blocks()

    print(f"checkpoint : {a.checkpoint}")
    if warning := few_step_warning(a.ode_steps, a.space):
        print(f"WARNING    : {warning}")
    print(f"held out   : {len(blocks)} blocks, {sum(hi - lo for lo, hi in blocks):,} frames "
          f"({sum(hi - lo for lo, hi in blocks) * DT / 1e6:.0f} us)\n")

    md_steps = {lag: [] for lag in lags}
    model_steps = {lag: [] for lag in lags}
    bond = []
    sg_direct, sg_composed = [], []
    mob_md_sq, mob_model_sq, mob_n = 0.0, 0.0, 0
    clash_md, clash_model = [], []
    cov_md, cov_model, cov_traces = [], [], []

    for bi, (lo, hi) in enumerate(blocks):
        src = TrajectorySource(coords[lo:hi], system, frame_interval_ps=DT, temperature_k=TEMPERATURE)
        for lag in lags:

            def one(start, lag=lag, src=src, bi=bi):
                hist, y_true = _md_reference(src, system, sampler.cfg, start, lag, device)
                drawn = sampler.draw(system, hist, lag * DT, TEMPERATURE, seed=start + bi * 10**6)
                disp = drawn - hist[:, -1]
                bond_rms = None
                if lag == a.bond_lag:
                    bond_rms = float(_bond_deviation(system.expand(drawn.shape[0]), drawn).mean())
                return (float(torch.sqrt((y_true[0][mask] ** 2).sum(-1).mean())),
                        float(torch.sqrt((disp[:, mask] ** 2).sum(-1).mean())), bond_rms)

            starts = _starts(src.num_frames, lag, a.starts_per_block)
            for md_step, model_step, bond_rms in parallel.map_ordered(one, starts):
                md_steps[lag].append(md_step)
                model_steps[lag].append(model_step)
                if bond_rms is not None:
                    bond.append(bond_rms)
        if a.semigroup_starts:
            sg = semigroup_consistency(
                sampler, system, src, lag=a.semigroup_lag,
                n_starts=a.semigroup_starts, n_md_starts=256, seed=bi * 10**6,
            )
            sg_direct.append(np.asarray(sg["direct_values_A"]))
            sg_composed.append(np.asarray(sg["composed_values_A"]))
        if a.mobility_starts:
            mob = per_atom_mobility(sampler, system, src, lag=a.bond_lag, n_starts=a.mobility_starts)
            n = mob["n_starts_used"]
            mob_md_sq = mob_md_sq + n * np.asarray(mob["md_profile_A"]) ** 2
            mob_model_sq = mob_model_sq + n * np.asarray(mob["model_profile_A"]) ** 2
            mob_n += n
        if a.clash_starts:
            cl = steric_clashes(sampler, system, src, lag=a.bond_lag, n_starts=a.clash_starts)
            clash_md.append(np.asarray(cl["md_worst_A"]))
            clash_model.append(np.asarray(cl["model_worst_A"]))
            contact_A = cl["contact_A"]
        if a.coverage_steps:
            cov = conformational_coverage(
                sampler, system, src, native=native, subset=ca_subset, lag=a.bond_lag,
                folded_threshold_A=a.folded_threshold, n_steps=a.coverage_steps,
                n_replicas=a.coverage_replicas, burn_in=a.coverage_burn_in, seed=bi * 10**6,
            )
            cov_md.append(np.asarray(cov["md_rmsd_A"]))
            cov_model.append(np.asarray(cov["model_rmsd_A"]))
            cov_traces.append(np.asarray(cov["rmsd_trace"]))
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

    mobility = None
    if mob_n:
        md_prof = np.sqrt(mob_md_sq / mob_n)
        model_prof = np.sqrt(mob_model_sq / mob_n)
        rng = np.random.default_rng(6)
        idx = rng.integers(0, len(md_prof), (2000, len(md_prof)))
        pear = np.array([np.corrcoef(md_prof[i], model_prof[i])[0, 1] for i in idx])
        spear = np.array([
            np.corrcoef(np.argsort(np.argsort(md_prof[i])), np.argsort(np.argsort(model_prof[i])))[0, 1]
            for i in idx
        ])
        mobility = {
            "pearson": float(np.corrcoef(md_prof, model_prof)[0, 1]), "pearson_ci": ci(pear),
            "spearman": float(np.corrcoef(np.argsort(np.argsort(md_prof)),
                                          np.argsort(np.argsort(model_prof)))[0, 1]),
            "spearman_ci": ci(spear),
            "md_spread": float(md_prof.std() / md_prof.mean()),
            "model_spread": float(model_prof.std() / model_prof.mean()),
            "n_starts": mob_n,
        }
        print(f"\n=== per-atom mobility at {a.bond_lag * DT / 1000:g} ns, "
              f"{len(md_prof)} atoms over {mob_n} starts (CI over atoms) ===")
        print(f"  pearson  {mobility['pearson']:.3f} [{mobility['pearson_ci'][0]:.3f}, "
              f"{mobility['pearson_ci'][1]:.3f}]")
        print(f"  spearman {mobility['spearman']:.3f} [{mobility['spearman_ci'][0]:.3f}, "
              f"{mobility['spearman_ci'][1]:.3f}]")
        print(f"  spread   MD {mobility['md_spread']:.2f} vs model {mobility['model_spread']:.2f}")

    clashes = None
    if clash_md:
        cmd, cmo = np.concatenate(clash_md), np.concatenate(clash_model)
        fmd = boot((cmd < contact_A).astype(float), seed=7)
        fmo = boot((cmo < contact_A).astype(float), seed=8)
        clashes = {
            "contact_A": contact_A,
            "md_fraction": float((cmd < contact_A).mean()), "md_fraction_ci": ci(fmd),
            "model_fraction": float((cmo < contact_A).mean()), "model_fraction_ci": ci(fmo),
            "md_worst_median_A": float(np.median(cmd)), "model_worst_median_A": float(np.median(cmo)),
            "n_frames": int(len(cmo)),
        }
        print(f"\n=== steric clashes below {contact_A:g} A, pooled "
              f"({len(cmd)} MD frames, {len(cmo)} model frames) ===")
        print(f"  MD    closest {np.median(cmd):.2f} A   clashing "
              f"{100 * clashes['md_fraction']:.1f}% [{100 * clashes['md_fraction_ci'][0]:.1f}, "
              f"{100 * clashes['md_fraction_ci'][1]:.1f}]")
        print(f"  model closest {np.median(cmo):.2f} A   clashing "
              f"{100 * clashes['model_fraction']:.1f}% [{100 * clashes['model_fraction_ci'][0]:.1f}, "
              f"{100 * clashes['model_fraction_ci'][1]:.1f}]")

    coverage = None
    if cov_md:
        # the band comes from all of MD at once; a block that never folds has a
        # p1 of its own that describes the block, not the landscape
        mr, gr = np.concatenate(cov_md), np.concatenate(cov_model)
        lo99, hi99 = np.percentile(mr, [1, 99])
        inside = ((gr >= lo99) & (gr <= hi99)).astype(float)
        ov = boot(inside, seed=9)
        fmd = boot((mr < a.folded_threshold).astype(float), seed=10)
        fmo = boot((gr < a.folded_threshold).astype(float), seed=11)
        trace = np.mean(cov_traces, axis=0)
        coverage = {
            "md_rmsd_mean_A": float(mr.mean()), "md_rmsd_p1_A": float(lo99), "md_rmsd_p99_A": float(hi99),
            "model_rmsd_mean_A": float(gr.mean()), "model_rmsd_max_A": float(gr.max()),
            "overlap_fraction": float(inside.mean()), "overlap_ci": ci(ov),
            "md_folded_fraction": float((mr < a.folded_threshold).mean()), "md_folded_ci": ci(fmd),
            "model_folded_fraction": float((gr < a.folded_threshold).mean()), "model_folded_ci": ci(fmo),
            "folded_threshold_A": a.folded_threshold, "burn_in": a.coverage_burn_in,
            "rmsd_trace": trace.tolist(),
        }
        print(f"\n=== conformational coverage: CA-RMSD to native, "
              f"{a.coverage_steps} steps x {a.coverage_replicas} replicas x {len(blocks)} blocks, "
              f"burn-in {a.coverage_burn_in} ===")
        marks = [i for i in (0, 10, 25, 50, 100, 150, a.coverage_steps - 1) if i < len(trace)]
        print("  rollout trace (A): " + "  ".join(f"{i}:{trace[i]:.1f}" for i in marks))
        print(f"  MD     mean {mr.mean():.2f} A   [p1 {lo99:.2f}, p99 {hi99:.2f}]   folded "
              f"{100 * coverage['md_folded_fraction']:.1f}% "
              f"[{100 * coverage['md_folded_ci'][0]:.1f}, {100 * coverage['md_folded_ci'][1]:.1f}]")
        print(f"  model  mean {gr.mean():.2f} A   max {gr.max():.2f} A   folded "
              f"{100 * coverage['model_folded_fraction']:.1f}% "
              f"[{100 * coverage['model_folded_ci'][0]:.1f}, {100 * coverage['model_folded_ci'][1]:.1f}]")
        print(f"  inside MD's p1-p99 band: {100 * inside.mean():.1f}% "
              f"[{100 * coverage['overlap_ci'][0]:.1f}, {100 * coverage['overlap_ci'][1]:.1f}]")

        # A rollout of n_steps x bond_lag is far shorter than NuG2's ~40 us
        # folding time, so the pooled band is partly inherited from where the
        # rollouts were started. Per block it is not: each one starts in its own
        # block and the question is whether it stays there, which is the melt /
        # freeze test the pooled number cannot ask.
        rollout_ns = a.coverage_steps * a.bond_lag * DT / 1000
        print(f"\n  per block ({rollout_ns:g} ns per replica, far below the ~40 us folding time, "
              f"so each rollout is asked only to stay put):")
        print(f"    {'block':>5} {'MD folded':>10} {'model folded':>13} {'MD mean':>9} {'model mean':>11}")
        per_block = []
        for bi, (mb, gb) in enumerate(zip(cov_md, cov_model)):
            row = {"md_folded": float((mb < a.folded_threshold).mean()),
                   "model_folded": float((gb < a.folded_threshold).mean()),
                   "md_mean_A": float(mb.mean()), "model_mean_A": float(gb.mean())}
            per_block.append(row)
            print(f"    {bi + 1:>5} {100 * row['md_folded']:>9.0f}% {100 * row['model_folded']:>12.0f}%"
                  f" {row['md_mean_A']:>8.2f}A {row['model_mean_A']:>10.2f}A")
        coverage["per_block"] = per_block

    if a.out and parallel.is_main():
        with open(a.out, "w", encoding="utf-8") as fh:
            json.dump({
                "blocks": blocks,
                "lags_frames": lags,
                "md_steps_A": {str(k): v for k, v in md_steps.items()},
                "model_steps_A": {str(k): v for k, v in model_steps.items()},
                "bond_rms_A": b.tolist(),
                "mobility": mobility,
                "clashes": clashes,
                "coverage": coverage,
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
