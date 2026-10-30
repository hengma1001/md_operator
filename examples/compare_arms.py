"""Paired comparison of training arms that differ in one setting, over seeds.

Each arm is a list of run directories, one per training seed, each holding the
``history.json`` the trainer wrote and an ``eval.json`` from ``eval_bba.py
--out``. The first arm is the reference; every other arm is reported as its
difference from it.

    python examples/compare_arms.py \\
        --arm edm      runs/flowab/edm_s0      runs/flowab/edm_s1      runs/flowab/edm_s2 \\
        --arm velocity runs/flowab/velocity_s0 runs/flowab/velocity_s1 runs/flowab/velocity_s2

The design is paired twice over, and the analysis uses both:

* **by seed** -- runs at the same position in each arm share a training seed,
  hence identical initial weights and data order; only the arm's setting
  differs. So the comparison is a per-seed difference, not a difference of
  arm means.
* **by start** -- the evaluator draws every checkpoint's samples from the same
  start frames with the same noise seeds, so within one seed the difference is
  bootstrapped over shared start indices.

Two intervals are reported for the pooled difference, and the verdict uses
their union. The hierarchical bootstrap (seed pairs, then units) captures both
sources of spread, but with three seeds it can draw only ten distinct seed
combinations and understates the between-seed tail. The t interval across the
per-seed differences is honest about three seeds and nothing else. Neither is
trustworthy alone at this sample size, which is the point of showing both.

Coverage is scored on rollout frames, which are autocorrelated within a
rollout; its within-seed interval resamples frames and is too narrow. Read the
seed-level spread for it, not the frame bootstrap.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats

N_BOOT = 4000
#: Non-inferiority margins, fixed before any run (docs/flow_ab_protocol.md).
#: A guardrail *holds* when the whole decision interval sits on the safe side
#: of the margin, is *breached* when the whole interval sits past it, and is
#: *inconclusive* otherwise -- which is not the same as holding.
GUARDRAILS = {
    # metric: (how a difference is made "worse"-positive, margin as a function of the reference)
    "bond_rms_A": (lambda d, ref: d, lambda ref: 0.10 * ref),       # at most 10% more bond error
    "contact_mean_A": (lambda d, ref: -d, lambda ref: 0.10),        # closest contact at most 0.1 A closer
    "semigroup_ratio": (None, lambda ref: 0.03),                    # |ratio - 1| at most 0.03 further from 1
}


# --------------------------------------------------------------- metrics --
# Each metric is (units, statistic): ``units`` pulls the per-unit arrays out of
# one eval.json, and ``statistic(arrays, idx)`` evaluates it on resampled unit
# indices, shared across every model so the comparison stays paired.


def _lag_units(ev):
    s, l = ev["steps"][0], ev["steps"][-1]
    return [np.asarray(s["model_steps_A"]), np.asarray(l["model_steps_A"]),
            np.asarray(s["md_steps_A"]), np.asarray(l["md_steps_A"])]


def _lag_stat(a, idx):
    i_s, i_l = idx
    model = a[1][i_l].mean(-1) / a[0][i_s].mean(-1)
    md = a[3][i_l].mean(-1) / a[2][i_s].mean(-1)
    return (model - 1.0) / (md - 1.0)


def _single(key_path):
    def units(ev):
        o = ev
        for k in key_path:
            o = o[k]
        return [np.asarray(o, dtype=float)]

    return units


def _mean_stat(a, idx):
    return a[0][idx[0]].mean(-1)


def _semigroup_units(ev):
    return [np.asarray(ev["semigroup"]["composed_values_A"]), np.asarray(ev["semigroup"]["direct_values_A"])]


def _semigroup_stat(a, idx):
    return a[0][idx[0]].mean(-1) / a[1][idx[0]].mean(-1)


def _mobility_units(ev):
    return [np.asarray(ev["mobility"]["md_profile_A"]), np.asarray(ev["mobility"]["model_profile_A"])]


def _mobility_stat(a, idx):
    x, y = a[0][idx[0]], a[1][idx[0]]
    x = x - x.mean(-1, keepdims=True)
    y = y - y.mean(-1, keepdims=True)
    return (x * y).sum(-1) / np.sqrt((x * x).sum(-1) * (y * y).sum(-1))


def _coverage_units(ev):
    c = ev["coverage"]
    r = np.asarray(c["model_rmsd_A"])
    return [(r < 2.5).astype(float), ((r >= c["md_rmsd_p1_A"]) & (r <= c["md_rmsd_p99_A"])).astype(float)]


METRICS = {
    # name: (units, statistic, index groups, higher is better?)
    "lag_fraction": (_lag_units, _lag_stat, 2, True),
    "bond_rms_A": (_single(("chemistry", "model_bond_rms_per_start_A")), _mean_stat, 1, False),
    "semigroup_ratio": (_semigroup_units, _semigroup_stat, 1, None),
    "contact_mean_A": (_single(("clashes", "model_worst_A")), _mean_stat, 1, True),
    "mobility_pearson": (_mobility_units, _mobility_stat, 1, True),
    "folded_fraction": (lambda ev: _coverage_units(ev)[:1], _mean_stat, 1, None),
    "inside_md_band": (lambda ev: _coverage_units(ev)[1:], _mean_stat, 1, True),
}


def _index_sets(arrays, groups, rng):
    """One shared resample per unit group: the lag metric has two (short, long)."""
    if groups == 2:
        n_s, n_l = len(arrays[0]), len(arrays[1])
        return (rng.integers(0, n_s, (N_BOOT, n_s)), rng.integers(0, n_l, (N_BOOT, n_l)))
    n = len(arrays[0])
    return (rng.integers(0, n, (N_BOOT, n)),)


def _identity(arrays, groups):
    if groups == 2:
        return (np.arange(len(arrays[0])), np.arange(len(arrays[1])))
    return (np.arange(len(arrays[0])),)


def _check_paired(name, ref, other):
    """The MD side must be bit-identical, or the evaluator did not pair the starts."""
    if name == "lag_fraction":
        for k in (2, 3):
            if not np.array_equal(ref[k], other[k]):
                raise SystemExit("lag_fraction: MD steps differ between evals -- starts are not paired")
    elif any(len(a) != len(b) for a, b in zip(ref, other)):
        raise SystemExit(f"{name}: unit counts differ between evals -- re-run with the same settings")


# ------------------------------------------------------------- reporting --


def _val_grid(history):
    """Last validation row's fixed-sigma errors, keyed by the sigma/sigma_data ratio."""
    rows = [r for r in history if any(k.startswith("val_rmse_A@") for k in r)]
    if not rows:
        return {}
    last = rows[-1]
    return {k[len("val_rmse_A@"):]: v for k, v in last.items() if k.startswith("val_rmse_A@")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--arm", nargs="+", action="append", required=True, metavar=("NAME", "RUN_DIR"),
                        help="an arm name followed by its run directories, in seed order")
    parser.add_argument("--eval-name", default="eval.json")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    arms = {a[0]: [Path(d) for d in a[1:]] for a in args.arm}
    names = list(arms)
    if len(names) < 2:
        raise SystemExit("need at least two arms")
    n_seeds = {len(v) for v in arms.values()}
    if len(n_seeds) != 1:
        raise SystemExit(f"arms have different seed counts {sorted(n_seeds)}; pairing is by seed position")
    n_seeds = n_seeds.pop()
    evals = {a: [json.loads((d / args.eval_name).read_text()) for d in dirs] for a, dirs in arms.items()}
    hists = {a: [json.loads((d / "history.json").read_text()) for d in dirs] for a, dirs in arms.items()}
    ref = names[0]
    report: dict = {"arms": {a: [str(d) for d in v] for a, v in arms.items()}, "reference": ref, "metrics": {}}

    print(f"reference arm: {ref}   seeds per arm: {n_seeds}   paired by seed position and by start\n")
    for metric, (units, stat, groups, better) in METRICS.items():
        rng = np.random.default_rng(0)
        u = {a: [units(ev) for ev in evals[a]] for a in names}
        for a in names[1:]:
            for s in range(n_seeds):
                _check_paired(metric, u[ref][s], u[a][s])
        for s in range(1, n_seeds):
            _check_paired(metric, u[ref][0], u[ref][s])
        idx = _index_sets(u[ref][0], groups, rng)
        point = {a: np.array([float(stat(x, _identity(x, groups))) for x in u[a]]) for a in names}
        boot = {a: np.stack([stat(x, idx) for x in u[a]]) for a in names}  # [seed, boot]

        print(f"=== {metric} ===")
        for a in names:
            vals = "  ".join(f"{v:.4f}" for v in point[a])
            print(f"  {a:<10} per seed {vals}   mean {point[a].mean():.4f}")
        entry = {"per_seed": {a: point[a].tolist() for a in names}, "differences": {}}
        for a in names[1:]:
            d_seed = point[a] - point[ref]
            d_boot = boot[a] - boot[ref]  # paired by seed and by start
            within = [np.nanpercentile(d_boot[s], [2.5, 97.5]) for s in range(n_seeds)]
            pick = rng.integers(0, n_seeds, (N_BOOT, n_seeds))
            col = rng.integers(0, N_BOOT, (N_BOOT, n_seeds))
            hier = np.nanmean(d_boot[pick, col], axis=1)
            h_ci = np.nanpercentile(hier, [2.5, 97.5])
            if n_seeds > 1:
                half = stats.t.ppf(0.975, n_seeds - 1) * d_seed.std(ddof=1) / np.sqrt(n_seeds)
                t_ci = np.array([d_seed.mean() - half, d_seed.mean() + half])
            else:
                t_ci = np.array([np.nan, np.nan])
            # the union of the two, i.e. at least as wide as either
            wide = h_ci if not np.isfinite(t_ci).all() else np.array([min(h_ci[0], t_ci[0]), max(h_ci[1], t_ci[1])])
            excludes_zero = bool(wide[0] > 0 or wide[1] < 0)
            for s in range(n_seeds):
                print(f"    {a} - {ref}, seed {s}: {d_seed[s]:+.4f}  [{within[s][0]:+.4f}, {within[s][1]:+.4f}]")
            print(f"    pooled {d_seed.mean():+.4f}   hierarchical [{h_ci[0]:+.4f}, {h_ci[1]:+.4f}]"
                  f"   t over seeds [{t_ci[0]:+.4f}, {t_ci[1]:+.4f}]"
                  f"   -> {'excludes 0' if excludes_zero else 'includes 0'}")
            entry["differences"][a] = {
                "per_seed": d_seed.tolist(),
                "per_seed_ci": [w.tolist() for w in within],
                "mean": float(d_seed.mean()),
                "hierarchical_ci": h_ci.tolist(),
                "t_ci": t_ci.tolist(),
                "decision_ci": wide.tolist(),
                "excludes_zero": excludes_zero,
                "higher_is_better": better,
            }
            if metric in GUARDRAILS:
                worse, margin = GUARDRAILS[metric]
                m = margin(point[ref].mean())
                if worse is None:  # semigroup: compare distances from 1, per resample
                    w_boot = np.abs(boot[a] - 1.0) - np.abs(boot[ref] - 1.0)
                    w_seed = np.abs(point[a] - 1.0) - np.abs(point[ref] - 1.0)
                    w_hier = np.nanmean(w_boot[pick, col], axis=1)
                    w_lo, w_hi = np.nanpercentile(w_hier, [2.5, 97.5])
                    if n_seeds > 1:
                        half = stats.t.ppf(0.975, n_seeds - 1) * w_seed.std(ddof=1) / np.sqrt(n_seeds)
                        w_lo, w_hi = min(w_lo, w_seed.mean() - half), max(w_hi, w_seed.mean() + half)
                else:
                    w_lo, w_hi = sorted(worse(np.asarray(wide), point[ref].mean()))
                state = "held" if w_hi < m else ("BREACHED" if w_lo > m else "inconclusive")
                entry["differences"][a]["guardrail"] = {"margin": m, "worse_ci": [float(w_lo), float(w_hi)],
                                                        "state": state}
                print(f"    guardrail: worse by [{w_lo:+.4f}, {w_hi:+.4f}] against a margin of {m:.4f} -> {state}")
        if metric in ("folded_fraction", "inside_md_band"):
            print("    (frame bootstrap is too narrow here -- frames within a rollout are correlated)")
        report["metrics"][metric] = entry
        print()

    print("=== validation error at fixed noise levels (last checkpoint, A; same draws for every run) ===")
    grids = {a: [_val_grid(h) for h in hists[a]] for a in names}
    levels = list(grids[ref][0]) if grids[ref] and grids[ref][0] else []
    if levels:
        print(f"  {'sigma/sigma_d':>13} " + " ".join(f"{a:>12}" for a in names)
              + " " + " ".join(f"{a + '-' + ref:>18}" for a in names[1:]))
        report["val_grid"] = {}
        for lvl in levels:
            means = {a: float(np.mean([g[lvl] for g in grids[a]])) for a in names}
            ref_vals = np.array([g[lvl] for g in grids[ref]])
            diffs = {a: np.array([g[lvl] for g in grids[a]]) - ref_vals for a in names[1:]}
            print(f"  {lvl:>13} " + " ".join(f"{means[a]:>12.4f}" for a in names)
                  + " " + " ".join(f"{d.mean():>+10.4f} ({(d < 0).sum()}/{len(d)} lower)" for d in diffs.values()))
            report["val_grid"][lvl] = {"mean": means, "diff_per_seed": {a: d.tolist() for a, d in diffs.items()}}
    else:
        print("  none -- these runs predate the fixed-grid validation")

    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2))
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
