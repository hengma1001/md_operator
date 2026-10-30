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

    def _response(key, lo, hi, rows, n_boot=20000, seed=0):
        """Response ratio with a 95% CI bootstrapped over domains.

        Domains are the unit of independence here, and they are paired between
        the two conditions -- the same domain contributes to both, so resample
        domain labels once and read both ends off the same draw. Reporting this
        without an interval is how the earlier 8%/9% figures happened.
        """
        doms = sorted({r["domain"] for r in rows})

        def per_domain(sel, field):
            out = []
            for d in doms:
                vals = [r[field] for r in rows if r["domain"] == d and r[key] == sel]
                out.append(np.mean(vals) if vals else np.nan)
            return np.asarray(out, dtype=float)

        md_lo, md_hi = per_domain(lo, "md_step_A"), per_domain(hi, "md_step_A")
        mo_lo, mo_hi = per_domain(lo, "model_step_A"), per_domain(hi, "model_step_A")
        md = np.nanmean(md_hi) / np.nanmean(md_lo)
        mo = np.nanmean(mo_hi) / np.nanmean(mo_lo)
        pct = 100.0 * (mo - 1) / (md - 1) if md > 1 else float("nan")

        rng = np.random.default_rng(seed)
        idx = rng.integers(0, len(doms), (n_boot, len(doms)))
        b_md = np.nanmean(md_hi[idx], 1) / np.nanmean(md_lo[idx], 1)
        b_mo = np.nanmean(mo_hi[idx], 1) / np.nanmean(mo_lo[idx], 1)
        b_pct = 100.0 * (b_mo - 1) / np.where(np.abs(b_md - 1) < 1e-6, np.nan, b_md - 1)
        ci = lambda a: tuple(float(v) for v in np.nanpercentile(a, [2.5, 97.5]))
        return md, mo, pct, {"md_ci": ci(b_md), "model_ci": ci(b_mo), "pct_ci": ci(b_pct), "n_domains": len(doms)}

    print("\n=== 2. conditioning response (the headline number) ===")
    for label, key, lo, hi in (
        (f"lag {lags[0]} -> {lags[-1]} ns", "lag_ns", lags[0], lags[-1]),
        (f"T {temperatures[0]} -> {temperatures[-1]} K", "temperature_k", temperatures[0], temperatures[-1]),
    ):
        md, mo, pct, ci = _response(key, lo, hi, steps)
        print(
            f"  {label:<22}: MD x{md:.2f} [{ci['md_ci'][0]:.2f}, {ci['md_ci'][1]:.2f}]"
            f"   model x{mo:.2f} [{ci['model_ci'][0]:.2f}, {ci['model_ci'][1]:.2f}]"
            f"   -> {pct:.0f}% [{ci['pct_ci'][0]:.0f}%, {ci['pct_ci'][1]:.0f}%] of required"
            f"   ({ci['n_domains']} domains)"
        )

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

        b_md, b_mo = _response("lag_ns", lags[0], lags[-1], base["steps"])[:2]
        n_mo = _response("lag_ns", lags[0], lags[-1], steps)[1]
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
            # several metrics return raw per-sample ndarrays, which json cannot write
            def rows(rs):
                return [{k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in r.items()} for r in rs]

            dumped = {"steps": rows(steps), "chemistry": rows(chem), "mobility": rows(mob), "rollout": roll}
            json.dump(dumped, fh, indent=2)
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
