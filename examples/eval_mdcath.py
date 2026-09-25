"""Score a trained operator against mdCATH on held-out domains.

The question is not "is the loss low" but "does a *sampled* step look like an MD
step". Four metrics, in increasing order of how hard they are to fake:

    step size      how far a step moves, per lag and temperature
    chemistry      bond-length deviation of sampled structures
    mobility       per-atom correlation -- does it know *which* atoms move?
    rollout        does it survive being fed its own output

See :mod:`md_operator.evaluation` for what each one does and does not prove.

    python examples/eval_mdcath.py runs/mdcath100/final.pt --domains 10
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from md_operator.data.mdcath import load_domain, select_domains
from md_operator.evaluation import (
    Sampler,
    bonded_geometry,
    infer_bonds,
    per_atom_mobility,
    rollout_stability,
    step_size_response,
)
from md_operator.training import Trainer

CACHE = "/homes/heng.ma/Research/pkgs/mol_ensemble_gen/cache/featurized"
MDCATH = "/nfs/lambda_stor_01/homes/heng.ma/dataset/mdcath"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkpoint")
    parser.add_argument("--domains", type=int, default=10, help="how many held-out domains to score")
    parser.add_argument("--temperatures", default="320,450")
    parser.add_argument("--lags", default="1,10,100")
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--ode-steps", type=int, default=24)
    parser.add_argument("--rollout-steps", type=int, default=50)
    parser.add_argument("--rollout-lag", type=int, default=10)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", default=None)
    parser.add_argument(
        "--baseline",
        default=None,
        help="a previous --out JSON; every metric is then printed against it",
    )
    args = parser.parse_args()

    temperatures = [int(t) for t in args.temperatures.split(",")]
    lags = [int(v) for v in args.lags.split(",")]

    model = Trainer.load_model(args.checkpoint, device=args.device)
    sampler = Sampler(model, device=args.device, n_samples=args.samples, ode_steps=args.ode_steps)

    # The training config held out the first 10 of this same seeded selection.
    held_out = select_domains(CACHE, mdcath_dir=MDCATH, n=100, seed=0)[: args.domains]
    print(f"checkpoint : {args.checkpoint}")
    print(f"held out   : {len(held_out)} domains, T={temperatures}, lags={lags} ns\n")

    steps, chem, mob, roll = [], [], [], []
    for n, domain in enumerate(held_out, 1):
        for temperature in temperatures:
            system, sources = load_domain(
                domain, cache_dir=CACHE, mdcath_dir=MDCATH, temperatures=(temperature,), replicas=(0,)
            )
            system = system.to(args.device)
            infer_bonds(system)
            source = sources[0]
            tag = {"domain": domain, "temperature_k": temperature}

            for row in step_size_response(sampler, system, source, lags=lags):
                steps.append({**tag, **row})
            chem.append({**tag, **bonded_geometry(sampler, system, source, lag=args.rollout_lag)})
            mob.append({**tag, **per_atom_mobility(sampler, system, source, lag=args.rollout_lag)})
            if temperature == temperatures[0]:
                roll.append(
                    {
                        **tag,
                        **rollout_stability(sampler, system, source, lag=args.rollout_lag, n_steps=args.rollout_steps),
                    }
                )
        print(f"  [{n}/{len(held_out)}] {domain}", flush=True)

    print("\n=== 1. step size vs lag ===")
    print(f"{'T (K)':>6} {'lag (ns)':>9} {'MD (A)':>9} {'model (A)':>10} {'ratio':>7}")
    for temperature in temperatures:
        for lag in lags:
            sub = [r for r in steps if r["temperature_k"] == temperature and r["lag_ns"] == lag]
            md, mo = np.mean([r["md_step_A"] for r in sub]), np.mean([r["model_step_A"] for r in sub])
            print(f"{temperature:>6} {lag:>9} {md:>9.2f} {mo:>10.2f} {mo / md:>7.2f}")

    def _response(key, lo, hi, rows):
        a = [r for r in rows if r[key] == lo]
        b = [r for r in rows if r[key] == hi]
        md = np.mean([r["md_step_A"] for r in b]) / np.mean([r["md_step_A"] for r in a])
        mo = np.mean([r["model_step_A"] for r in b]) / np.mean([r["model_step_A"] for r in a])
        return md, mo, 100.0 * (mo - 1) / (md - 1) if md > 1 else float("nan")

    print("\n=== 2. conditioning response (the headline number) ===")
    md, mo, pct = _response("lag_ns", lags[0], lags[-1], steps)
    print(f"  lag {lags[0]} -> {lags[-1]} ns : MD x{md:.2f}   model x{mo:.2f}   ({pct:.0f}% of required)")
    md, mo, pct = _response("temperature_k", temperatures[0], temperatures[-1], steps)
    print(f"  T {temperatures[0]} -> {temperatures[-1]} K : MD x{md:.2f}   model x{mo:.2f}   ({pct:.0f}% of required)")

    print("\n=== 3. chemistry: RMS bond deviation from the reference ===")
    for temperature in temperatures:
        sub = [r for r in chem if r["temperature_k"] == temperature]
        print(
            f"{temperature:>6} K   MD {np.mean([r['md_bond_rms_A'] for r in sub]):.3f} A"
            f"   model {np.mean([r['model_bond_rms_A'] for r in sub]):.3f} A"
            f"   isotropic control {np.mean([r['isotropic_bond_rms_A'] for r in sub]):.3f} A"
        )

    print("\n=== 4. per-atom mobility: does it know WHICH atoms move? ===")
    for temperature in temperatures:
        sub = [r for r in mob if r["temperature_k"] == temperature and np.isfinite(r.get("mobility_pearson", np.nan))]
        if not sub:
            continue
        print(
            f"{temperature:>6} K   pearson {np.mean([r['mobility_pearson'] for r in sub]):.3f}   "
            f"spearman {np.mean([r['mobility_spearman'] for r in sub]):.3f}   "
            f"(spread MD {np.mean([r['md_mobility_spread'] for r in sub]):.2f} vs "
            f"model {np.mean([r['model_mobility_spread'] for r in sub]):.2f})"
        )

    print(f"\n=== 5. rollout stability: {args.rollout_steps} steps x {args.rollout_lag} ns ===")
    print(
        f"  bond RMS   step 1 {np.mean([r['bond_rms_first_A'] for r in roll]):.3f} A"
        f"  ->  step {args.rollout_steps} {np.mean([r['bond_rms_last_A'] for r in roll]):.3f} A"
    )
    print(
        f"  RMSD       step 1 {np.mean([r['rmsd_first_A'] for r in roll]):.2f} A"
        f"  ->  step {args.rollout_steps} {np.mean([r['rmsd_last_A'] for r in roll]):.2f} A"
        f"   (MD over the same {args.rollout_steps * args.rollout_lag} ns: "
        f"{np.mean([r['md_rmsd_over_same_time_A'] for r in roll]):.2f} A)"
    )
    print(f"  all finite: {all(r['finite'] for r in roll)}")

    if args.baseline:
        with open(args.baseline, encoding="utf-8") as fh:
            base = json.load(fh)
        print("\n=== vs baseline ===")
        print(f"  baseline: {args.baseline}")
        print(f"\n  {'metric':<34} {'baseline':>10} {'this run':>10} {'target':>10}")

        b_md, b_mo, _ = _response("lag_ns", lags[0], lags[-1], base["steps"])
        _, n_mo, _ = _response("lag_ns", lags[0], lags[-1], steps)
        print(f"  {'lag response (x)':<34} {b_mo:>10.2f} {n_mo:>10.2f} {b_md:>10.2f}")

        b_md, b_mo, _ = _response("temperature_k", temperatures[0], temperatures[-1], base["steps"])
        _, n_mo, _ = _response("temperature_k", temperatures[0], temperatures[-1], steps)
        print(f"  {'temperature response (x)':<34} {b_mo:>10.2f} {n_mo:>10.2f} {b_md:>10.2f}")

        # `target` is either a key holding the MD reference for that metric, or a
        # literal where the ideal value is known outright (a perfect correlation).
        for label, rows_b, rows_n, key, target in [
            ("bond RMS (A)", base["chemistry"], chem, "model_bond_rms_A", "md_bond_rms_A"),
            ("mobility pearson", base["mobility"], mob, "mobility_pearson", 1.0),
            ("mobility spread", base["mobility"], mob, "model_mobility_spread", "md_mobility_spread"),
            # a rollout should end no less chemically valid than a single MD frame
            ("rollout bond RMS, last (A)", base["rollout"], roll, "bond_rms_last_A", "md_bond_rms_A"),
            ("rollout RMSD, last (A)", base["rollout"], roll, "rmsd_last_A", "md_rmsd_over_same_time_A"),
        ]:
            vb = np.nanmean([r[key] for r in rows_b if key in r])
            vn = np.nanmean([r[key] for r in rows_n if key in r])
            if isinstance(target, float):
                tgt = target
            else:
                pool = [r[target] for r in rows_n if target in r] or [r[target] for r in chem if target in r]
                tgt = np.nanmean(pool) if pool else float("nan")
            print(f"  {label:<34} {vb:>10.3f} {vn:>10.3f} {tgt:>10.3f}")

    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump({"steps": steps, "chemistry": chem, "mobility": mob, "rollout": roll}, fh, indent=2)
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
