"""Score a propagator trained on a single folding trajectory (DESRES 1FME / BBA).

Same metrics as `eval_mdcath.py` -- they are system-agnostic -- minus the
temperature sweep, which does not exist for a single-temperature simulation,
plus :func:`conformational_coverage`, which does not mean anything on a 450 ns
mdCATH replica but does on 223 microseconds of reversible folding.

    python examples/eval_bba.py runs/bba_1fme/final.pt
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
    bonded_geometry,
    bootstrap_mean,
    conformational_coverage,
    per_atom_mobility,
    percentile_ci,
    rollout_stability,
    step_size_response,
    lag_response,
    semigroup_consistency,
    steric_clashes,
)
from md_operator import parallel
from md_operator.model.flow import few_step_warning
from md_operator.training import Trainer

PDB = "/nfs/lambda_stor_01/homes/heng.ma/Research/FoldingTraj/1FME-0/1FME-0-protein/1FME-0.pdb"
#: The *experimental* structure (PDB 1FME, FSD-EY), not the DCD's reduced
#: structure file -- that one is an arbitrary simulation frame, and scoring
#: against it reports a fold RMSD that never drops below 3.8 A anywhere in
#: 223 us, which is a measurement of the wrong thing rather than a finding.
NATIVE_PDB = "/nfs/lambda_stor_01/homes/heng.ma/Research/FoldingTraj/1FME-0/1FME.pdb"
TRAJ = "data/1FME-0_heavy.npy"
#: BBA is marginally stable at 325 K: 4.0% of frames sit below this C-alpha
#: RMSD, and the held-out tail is close to that at 2.9%.
FOLDED_THRESHOLD_A = 2.5
#: the held-out tail, matching examples/train_bba_1fme.yaml
VAL_START = 1_003_000


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkpoint")
    parser.add_argument("--pdb", default=PDB)
    parser.add_argument("--native-pdb", default=NATIVE_PDB)
    parser.add_argument("--traj", default=TRAJ)
    parser.add_argument("--val-start", type=int, default=VAL_START)
    parser.add_argument("--val-end", type=int, default=None, help="exclusive; default is the end of the file")
    parser.add_argument("--temperature", type=float, default=325.0,
                        help="of the reference simulation; sets kT in the free-energy comparisons")
    parser.add_argument("--folded-threshold", type=float, default=FOLDED_THRESHOLD_A,
                        help="CA-RMSD to native below which a frame counts as folded")
    parser.add_argument("--name", default="1FME-0_val")
    parser.add_argument("--lags", default="1,5,25,125,625", help="in frames; 200 ps each")
    parser.add_argument("--lag-starts", type=int, default=48, help="start points per lag; 8 is far too few for the response ratio")
    parser.add_argument("--semigroup-lag", type=int, default=25, help="short lag in frames; the long one is twice it")
    parser.add_argument("--semigroup-starts", type=int, default=24)
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--ode-steps", type=int, default=32)
    parser.add_argument("--space", default="auto", choices=("auto", "sigma", "t"),
                        help="integrate the ODE in sigma (EDM) or in t (flow matching); auto is t at <=8 steps")
    parser.add_argument("--schedule", default="karras", choices=("karras", "linear", "shifted"),
                        help="step placement when --space t")
    parser.add_argument("--rollout-steps", type=int, default=50)
    parser.add_argument("--rollout-lag", type=int, default=25, help="frames; 25 = 5 ns")
    parser.add_argument("--coverage-steps", type=int, default=200)
    parser.add_argument("--coverage-burn-in", type=int, default=50,
                        help="leading rollout steps discarded before the comparison")
    parser.add_argument("--mobility-starts", type=int, default=48)
    parser.add_argument("--clash-starts", type=int, default=48)
    parser.add_argument("--bond-starts", type=int, default=4,
                        help="the default reproduces earlier reports; 4 is too few to put an interval on")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", default=None)
    parser.add_argument("--baseline", default=None, help="a previous --out JSON to compare against")
    parser.add_argument(
        "--guidance-strength", type=float, default=0.0, help="sampling-time steric guidance; 0 disables it"
    )
    parser.add_argument("--guidance-steps", type=int, default=6)
    args = parser.parse_args()
    # under torchrun: one GPU per rank, start points sharded, rank 0 prints and writes
    args.device = parallel.init(args.device)

    lags = [int(v) for v in args.lags.split(",")]
    dt = 200.0

    import mdtraj as md

    system, _ = from_pdb(args.pdb)
    coords = np.load(args.traj, mmap_mode="r")[args.val_start : args.val_end]
    source = TrajectorySource(coords, system, frame_interval_ps=dt, temperature_k=args.temperature, name=args.name)
    system = system.to(args.device)

    # C-alpha, matched by residue order, is the unambiguous way to compare an
    # experimental structure against a force-field topology.
    topology = md.load(args.pdb).topology
    heavy = topology.select("not element H")
    ca_global = set(topology.select("name CA").tolist())
    ca_subset = torch.tensor([i for i, a in enumerate(heavy) if int(a) in ca_global], dtype=torch.long)
    native_md = md.load(args.native_pdb)
    native = torch.from_numpy(
        np.array(native_md.atom_slice(native_md.topology.select("name CA")).xyz[0] * 10.0, dtype=np.float32)
    ).unsqueeze(0)
    if native.shape[1] != ca_subset.numel():
        raise SystemExit(f"native has {native.shape[1]} CA but the topology has {ca_subset.numel()}")

    model = Trainer.load_model(args.checkpoint, device=args.device)
    guidance = dict(strength=args.guidance_strength, steps=args.guidance_steps) if args.guidance_strength > 0 else None
    sampler = Sampler(
        model, device=args.device, n_samples=args.samples, ode_steps=args.ode_steps,
        space=args.space, schedule=args.schedule, guidance_spec=guidance,
    )
    if guidance:
        print(f"steric guidance : strength {args.guidance_strength}, {args.guidance_steps} steps")

    print(f"checkpoint : {args.checkpoint}")
    if warning := few_step_warning(args.ode_steps, args.space):
        print(f"WARNING    : {warning}")
    print(f"held out   : frames {args.val_start}.. ({source.num_frames} frames, {source.num_frames * dt / 1e6:.1f} us)")
    print(f"lags       : {[f'{v * dt / 1000:g} ns' for v in lags]}\n")

    steps = step_size_response(sampler, system, source, lags=lags, n_starts=args.lag_starts)
    print("=== 1. step size vs lag ===")
    print(f"{'lag (ns)':>9} {'MD (A)':>9} {'model (A)':>10} {'ratio':>7}")
    for row in steps:
        print(
            f"{row['lag_ns'] * dt / 1000:>9g} {row['md_step_A']:>9.2f} "
            f"{row['model_step_A']:>10.2f} {row['ratio']:>7.2f}"
        )
    resp = lag_response(steps)
    md_resp, mo_resp = resp["md"], resp["model"]
    print(
        f"\n  lag response ({resp['n_starts']} starts, 95% CI over starts):"
        f"\n    MD    x{md_resp:.2f} [{resp['md_ci'][0]:.2f}, {resp['md_ci'][1]:.2f}]"
        f"\n    model x{mo_resp:.2f} [{resp['model_ci'][0]:.2f}, {resp['model_ci'][1]:.2f}]"
        f"   -> {100 * resp['fraction']:.0f}% of required"
        f" [{100 * resp['fraction_ci'][0]:.0f}%, {100 * resp['fraction_ci'][1]:.0f}%]"
    )

    sg = semigroup_consistency(
        sampler, system, source, lag=args.semigroup_lag, n_starts=args.semigroup_starts
    )
    print(f"\n=== 1b. semigroup: one step of {sg['lag_long_ns']:g} ns vs two of {sg['lag_short_ns']:g} ns ===")
    print(f"{'':<22} {'mean step (A)':>14} {'JS':>8} {'noise floor':>12} {'differs':>8}")
    print(f"{'MD':<22} {sg['md_mean_A']:>14.2f}")
    print(f"{'direct, one long step':<22} {sg['direct_mean_A']:>14.2f}")
    print(f"{'composed, two short':<22} {sg['composed_mean_A']:>14.2f}")
    for key in ("direct_vs_md", "composed_vs_md", "direct_vs_composed"):
        c = sg[key]
        print(
            f"{'  ' + c['label']:<22} {'':>14} {c['js']:>8.4f} {c['noise_floor']:>12.4f}"
            f" {('yes' if c['significant'] else 'no'):>8}"
        )
    lo, hi = sg["composed_over_direct_ci"]
    print(f"\n  composed / direct = {sg['composed_over_direct']:.3f}  95% CI [{lo:.3f}, {hi:.3f}]")
    print(f"  -> {sg['verdict']}")

    chem = bonded_geometry(sampler, system, source, lag=args.rollout_lag, n_starts=args.bond_starts)
    chem["model_bond_rms_ci"] = percentile_ci(bootstrap_mean(chem["model_bond_rms_per_start_A"], seed=19))
    print(f"\n=== 2. chemistry: RMS bond deviation ({len(chem['model_bond_rms_per_start_A'])} starts) ===")
    print(
        f"  MD {chem['md_bond_rms_A']:.3f} A   model {chem['model_bond_rms_A']:.3f} A"
        f" [{chem['model_bond_rms_ci'][0]:.3f}, {chem['model_bond_rms_ci'][1]:.3f}]"
        f"   isotropic control {chem['isotropic_bond_rms_A']:.3f} A"
    )

    clash = steric_clashes(sampler, system, source, lag=args.rollout_lag, n_starts=args.clash_starts)
    md_w = np.asarray(clash["md_worst_A"])
    model_w = np.asarray(clash["model_worst_A"])
    md_cf = percentile_ci(bootstrap_mean((md_w < clash["contact_A"]).astype(float), seed=20))
    model_cf = percentile_ci(bootstrap_mean((model_w < clash["contact_A"]).astype(float), seed=21))
    clash["md_clashing_ci"], clash["model_clashing_ci"] = md_cf, model_cf
    print(f"\n=== 2b. steric clashes: closest non-bonded heavy-atom pair "
          f"({len(md_w)} MD frames, {len(model_w)} model frames) ===")
    print(f"  MD    {clash['md_worst_contact_A']:.2f} A   clashing frames "
          f"{100 * clash['md_clashing_fraction']:.0f}% [{100 * md_cf[0]:.0f}, {100 * md_cf[1]:.0f}]")
    print(f"  model {clash['model_worst_contact_A']:.2f} A   clashing frames "
          f"{100 * clash['model_clashing_fraction']:.0f}% [{100 * model_cf[0]:.0f}, {100 * model_cf[1]:.0f}]")

    mob = per_atom_mobility(sampler, system, source, lag=args.rollout_lag, n_starts=args.mobility_starts)
    # the correlation is across atoms, so that is what the interval resamples
    md_p, model_p = np.asarray(mob["md_profile_A"]), np.asarray(mob["model_profile_A"])
    rng = np.random.default_rng(22)
    idx = rng.integers(0, len(md_p), (2000, len(md_p)))
    pear = np.array([np.corrcoef(md_p[i], model_p[i])[0, 1] for i in idx])
    mob["mobility_pearson_ci"] = percentile_ci(pear)
    print(f"\n=== 3. per-atom mobility ({len(md_p)} atoms over {mob['n_starts_used']} starts,"
          f" CI over atoms) ===")
    print(
        f"  pearson {mob['mobility_pearson']:.3f} [{mob['mobility_pearson_ci'][0]:.3f},"
        f" {mob['mobility_pearson_ci'][1]:.3f}]   spearman {mob['mobility_spearman']:.3f}"
        f"   (spread MD {mob['md_mobility_spread']:.2f} vs model {mob['model_mobility_spread']:.2f})"
    )

    roll = rollout_stability(sampler, system, source, lag=args.rollout_lag, n_steps=args.rollout_steps)
    print(f"\n=== 4. rollout: {args.rollout_steps} steps x {args.rollout_lag * dt / 1000:g} ns ===")
    print(f"  bond RMS  {roll['bond_rms_first_A']:.3f} -> {roll['bond_rms_last_A']:.3f} A")
    print(
        f"  RMSD      {roll['rmsd_first_A']:.2f} -> {roll['rmsd_last_A']:.2f} A"
        f"   (MD over the same {args.rollout_steps * args.rollout_lag * dt / 1000:g} ns:"
        f" {roll['md_rmsd_over_same_time_A']:.2f} A)"
    )

    cov = conformational_coverage(
        sampler,
        system,
        source,
        native=native,
        subset=ca_subset,
        folded_threshold_A=args.folded_threshold,
        lag=args.rollout_lag,
        n_steps=args.coverage_steps,
        burn_in=args.coverage_burn_in,
    )
    print(
        f"\n=== 5. conformational coverage: CA-RMSD to native (< {args.folded_threshold} A = folded),"
        f" {args.coverage_steps} steps x 8 replicas ==="
    )
    print(
        f"  MD     mean {cov['md_rmsd_mean_A']:.2f} +- {cov['md_rmsd_std_A']:.2f} A"
        f"   [p1 {cov['md_rmsd_p1_A']:.2f}, p99 {cov['md_rmsd_p99_A']:.2f}]"
        f"   folded {100 * cov['md_folded_fraction']:.0f}%"
    )
    print(
        f"  model  mean {cov['model_rmsd_mean_A']:.2f} +- {cov['model_rmsd_std_A']:.2f} A"
        f"   max {cov['model_rmsd_max_A']:.2f}"
        f"   folded {100 * cov['model_folded_fraction']:.0f}%"
    )
    trace = cov["rmsd_trace"]
    marks = [i for i in (0, 10, 25, 50, 100, 150, args.coverage_steps - 1) if i < len(trace)]
    print("  rollout trace (A): " + "  ".join(f"{i}:{trace[i]:.1f}" for i in marks)
          + f"   (burn-in {args.coverage_burn_in})")
    md_r, model_r = np.asarray(cov["md_rmsd_A"]), np.asarray(cov["model_rmsd_A"])
    lo99, hi99 = cov["md_rmsd_p1_A"], cov["md_rmsd_p99_A"]
    cov["overlap_ci"] = percentile_ci(
        bootstrap_mean(((model_r >= lo99) & (model_r <= hi99)).astype(float), seed=23)
    )
    cov["md_folded_ci"] = percentile_ci(bootstrap_mean((md_r < args.folded_threshold).astype(float), seed=24))
    cov["model_folded_ci"] = percentile_ci(bootstrap_mean((model_r < args.folded_threshold).astype(float), seed=25))
    print(f"  fraction of rollout frames inside MD's p1-p99 band: {100 * cov['overlap_fraction']:.0f}%"
          f" [{100 * cov['overlap_ci'][0]:.0f}, {100 * cov['overlap_ci'][1]:.0f}]")
    print(f"  folded fraction  MD {100 * cov['md_folded_fraction']:.0f}%"
          f" [{100 * cov['md_folded_ci'][0]:.0f}, {100 * cov['md_folded_ci'][1]:.0f}]"
          f"   model {100 * cov['model_folded_fraction']:.0f}%"
          f" [{100 * cov['model_folded_ci'][0]:.0f}, {100 * cov['model_folded_ci'][1]:.0f}]")

    if args.baseline:
        with open(args.baseline, encoding="utf-8") as fh:
            base = json.load(fh)
        b_steps = base["steps"]
        b_resp = b_steps[-1]["model_step_A"] / b_steps[0]["model_step_A"]
        print("\n=== vs baseline ===")
        print(f"  baseline: {args.baseline}")
        print(f"\n  {'metric':<36} {'baseline':>10} {'this run':>10} {'target':>10}")
        rows = [
            ("lag response (x)", b_resp, mo_resp, md_resp),
            ("bond RMS (A)", base["chemistry"]["model_bond_rms_A"], chem["model_bond_rms_A"], chem["md_bond_rms_A"]),
            ("mobility pearson", base["mobility"]["mobility_pearson"], mob["mobility_pearson"], 1.0),
            (
                "mobility spread",
                base["mobility"]["model_mobility_spread"],
                mob["model_mobility_spread"],
                mob["md_mobility_spread"],
            ),
            (
                "rollout bond RMS, last (A)",
                base["rollout"]["bond_rms_last_A"],
                roll["bond_rms_last_A"],
                chem["md_bond_rms_A"],
            ),
            (
                "rollout RMSD, last (A)",
                base["rollout"]["rmsd_last_A"],
                roll["rmsd_last_A"],
                roll["md_rmsd_over_same_time_A"],
            ),
            (
                "coverage: CA-RMSD mean (A)",
                base["coverage"]["model_rmsd_mean_A"],
                cov["model_rmsd_mean_A"],
                cov["md_rmsd_mean_A"],
            ),
            ("coverage: inside MD band", base["coverage"]["overlap_fraction"], cov["overlap_fraction"], 1.0),
            (
                "coverage: folded fraction",
                base["coverage"]["model_folded_fraction"],
                cov["model_folded_fraction"],
                cov["md_folded_fraction"],
            ),
        ]
        for label, vb, vn, tgt in rows:
            print(f"  {label:<36} {vb:>10.3f} {vn:>10.3f} {tgt:>10.3f}")
        print(
            "\n  Loss values are NOT comparable across weightings -- changing lambda rescales"
            "\n  the objective. Only these sample-level metrics are."
        )

    if args.out and parallel.is_main():
        # Several metrics now return their raw per-sample arrays so that a caller
        # can pool or bootstrap them. json does not know what an ndarray is, so
        # coerce on the way out rather than at each call site.
        def jsonable(o):
            if isinstance(o, dict):
                return {k: jsonable(v) for k, v in o.items()}
            if isinstance(o, (list, tuple)):
                return [jsonable(v) for v in o]
            if hasattr(o, "tolist"):
                return o.tolist()
            return o

        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(
                jsonable(
                    {
                        "steps": steps,
                        "lag_response": resp,
                        "semigroup": {k: v for k, v in sg.items() if k != "edges"},
                        "chemistry": chem,
                        "clashes": clash,
                        "mobility": mob,
                        "rollout": roll,
                        "coverage": cov,
                    }
                ),
                fh,
                indent=2,
            )
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
