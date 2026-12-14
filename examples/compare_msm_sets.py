"""Paired difference of two rollout sets' MSM kinetics on the MD states (second minus first).

    PYTHONPATH=examples python examples/compare_msm_sets.py --system cln025 runs/cln025_1us runs/cln025_1us_1ns

Both sets are placed on the MD microstates exactly as in msm_model.py and
estimated at ``--lag`` ns. Starts are paired by order (a 1 ns set's starts sit
up to 4 ns before a 5 ns set's); one bootstrap resample of start indices is
applied to both sets, so the interval is on the paired difference. Also
reports each set's raw folded fraction (C-alpha RMSD < 2.5 A over the
microsecond, from summary.json) with the paired MD's. Writes
``runs/msm/<system>/compare_<a>_<b>.json``.
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np

import build_msm
import msm_model

warnings.filterwarnings("ignore", category=UserWarning)
KEYS = ("pcca_folded_population", "t2_us", "tau_fold_us", "tau_unfold_us", "folded_fraction")


def groups(path: Path, feat, ca) -> tuple[list[list[np.ndarray]], float, np.ndarray, np.ndarray]:
    import mdtraj as md

    by_start: dict[int, list[np.ndarray]] = {}
    fold: dict[int, list[float]] = {}
    md_fold: dict[int, float] = {}
    dt = None
    for seed_dir in sorted(path.glob("seed*")):
        summ = json.loads((seed_dir / "summary.json").read_text())
        dt = summ["lag_ns"]
        npz = np.load(seed_dir / "rmsd.npz")
        top = md.load(str(seed_dir / "topology_heavy.pdb")).topology
        for i, s in enumerate(npz["starts"]):
            x = md.load(str(seed_dir / f"model_start{i}.xtc"), top=top).xyz[:, ca] * 10.0
            by_start.setdefault(int(s), []).append(feat.assign(x))
            fold.setdefault(int(s), []).append(float((npz["model"][i] < build_msm.FOLDED_A).mean()))
            md_fold[int(s)] = float((npz["md"][i] < build_msm.FOLDED_A).mean())
    keys = sorted(by_start)
    return ([by_start[k] for k in keys], dt, np.array([np.mean(fold[k]) for k in keys]),
            np.array([md_fold[k] for k in keys]))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("first")
    p.add_argument("second")
    p.add_argument("--system", required=True, choices=build_msm.SYSTEMS)
    p.add_argument("--lag", type=float, default=200.0)
    p.add_argument("--n-boot", type=int, default=500)
    args = p.parse_args()

    d = Path("runs/msm") / args.system
    feat = build_msm.load(d / "featurizer.pkl")
    folded_set, frac_f = np.load(d / "folded_set.npy"), np.load(d / "frac_folded_state.npy")
    ca, _ = build_msm.ca_indices(args.system)
    ga, dta, fa, mda = groups(Path(args.first), feat, ca)
    gb, dtb, fb, mdb = groups(Path(args.second), feat, ca)
    if len(ga) != len(gb):
        raise SystemExit("sets have different numbers of starts")

    def est(g, dt, pick):
        return msm_model.estimate([x for i in pick for x in g[i]], round(args.lag / dt), folded_set, frac_f, dt)

    n = len(ga)
    a, b = est(ga, dta, range(n)), est(gb, dtb, range(n))
    rng = np.random.default_rng(0)
    diffs = {k: [] for k in KEYS}
    for _ in range(args.n_boot):
        pick = rng.integers(0, n, n)
        ra, rb = est(ga, dta, pick), est(gb, dtb, pick)
        if ra is None or rb is None:
            continue
        for k in KEYS:
            diffs[k].append(rb[k] - ra[k])
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else None
    both = a is not None and b is not None  # None: a set's basins never connect, so it has no folding process
    out = {"system": args.system, "first": args.first, "second": args.second, "lag_ns": args.lag,
           "n_ok": len(diffs["t2_us"]), "first_est": a, "second_est": b,
           "diff": {k: b[k] - a[k] for k in KEYS} if both else None,
           "diff_ci": {k: ci(v) for k, v in diffs.items()} if both else None}
    idx = rng.integers(0, n, (5000, n))
    out["raw_folded"] = {"first": float(fa.mean()), "second": float(fb.mean()),
                         "md_first": float(mda.mean()), "md_second": float(mdb.mean()),
                         "diff": float((fb - fa).mean()), "diff_ci": ci((fb - fa)[idx].mean(1))}
    print(f"{args.system}: {args.second} minus {args.first}, lag {args.lag:g} ns, {out['n_ok']} resamples")
    if not both:
        print("  no paired MSM difference: " + " and ".join(
            f"{x} has no two-state estimate" for x, e in ((args.first, a), (args.second, b)) if e is None))
    for k in KEYS if both and out["n_ok"] else ():
        print(f"  {k:24s} {a[k]:8.3f} -> {b[k]:8.3f}  diff {out['diff'][k]:+.3f} "
              f"[{out['diff_ci'][k][0]:+.3f}, {out['diff_ci'][k][1]:+.3f}]")
    rf = out["raw_folded"]
    print(f"  raw folded (RMSD<2.5)    {rf['first']:.3f} -> {rf['second']:.3f}  diff {rf['diff']:+.3f} "
          f"[{rf['diff_ci'][0]:+.3f}, {rf['diff_ci'][1]:+.3f}]  paired MD {rf['md_first']:.3f} / {rf['md_second']:.3f}")
    (d / f"compare_{Path(args.first).name}_{Path(args.second).name}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
