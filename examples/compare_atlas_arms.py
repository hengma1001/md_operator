"""Paired comparison of eval_atlas.py outputs, chain by chain.

    python examples/compare_atlas_arms.py \\
        spectral=runs/atlas_fno_spectral/eval_val_fno_ab_5ns.json \\
        pointwise=runs/atlas_fno_pointwise/eval_val_fno_ab_5ns.json \\
        baseline=runs/atlas_flowfull/eval_val_fno_ab_5ns.json \\
        --pairs spectral-pointwise,pointwise-baseline,spectral-baseline

Every difference is A - B over the chains both evaluations scored, with a
bootstrap that draws the same chains for both arms (10,000 resamples). It
covers which chains were held out, not training noise between seeds.

Endpoints (docs/atlas_fno.md): lag fraction 0.2 -> 20 ns, median per-chain CA
RMSF Pearson r, bond RMS, and length dependence: the Spearman correlation with
chain length of the per-chain difference in RMSF Pearson and in the 20 ns step
(model / MD), plus the same differences in the longest third of the chains.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
from scipy.stats import spearmanr

N_BOOT = 10_000


def load(path: str) -> dict[str, dict]:
    return {c["name"]: c for c in json.load(open(path))["chains"]}


def lag_fraction(rows: list[dict]) -> float:
    md = np.array([r["md_step_A"] for r in rows])
    mo = np.array([r["model_step_A"] for r in rows])
    return float((mo[:, 1].mean() / mo[:, 0].mean() - 1) / (md[:, 1].mean() / md[:, 0].mean() - 1))


METRICS = {
    "lag_fraction": lag_fraction,
    "rmsf_pearson_median": lambda rows: float(np.median([r["rmsf_pearson"] for r in rows])),
    "bond_rms_A": lambda rows: float(np.mean([r["model_bond_rms_A"] for r in rows])),
    "rmsf_scale_median": lambda rows: float(np.median([r["rmsf_scale"] for r in rows])),
    "contact_A": lambda rows: float(np.mean([r["model_contact_A"] for r in rows])),
}


def long_step(r: dict) -> float:
    return r["model_step_A"][1] / r["md_step_A"][1]


def ci(x: np.ndarray) -> list[float]:
    if len(x) == 0:  # e.g. a constant difference, where Spearman is undefined
        return [float("nan"), float("nan")]
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def compare(a: dict, b: dict) -> dict:
    names = sorted(set(a) & set(b))
    ra, rb = [a[n] for n in names], [b[n] for n in names]
    idx = np.random.default_rng(0).integers(0, len(names), (N_BOOT, len(names)))
    out = {"n_chains": len(names)}
    for key, f in METRICS.items():
        d = f(ra) - f(rb)
        boot = np.array([f([ra[i] for i in k]) - f([rb[i] for i in k]) for k in idx])
        out[key] = {"a": f(ra), "b": f(rb), "diff": d, "ci": ci(boot)}

    length = np.array([a[n]["n_residues"] for n in names])
    per = {"rmsf_pearson": np.array([x["rmsf_pearson"] - y["rmsf_pearson"] for x, y in zip(ra, rb)]),
           "step_20ns_ratio": np.array([long_step(x) - long_step(y) for x, y in zip(ra, rb)])}
    long3 = np.argsort(length)[-(len(names) // 3):]
    rng = np.random.default_rng(1)
    for key, d in per.items():
        rho = spearmanr(length, d).statistic
        boot = []
        for k in idx:
            s = spearmanr(length[k], d[k]).statistic
            if np.isfinite(s):
                boot.append(s)
        lb = d[long3][rng.integers(0, len(long3), (N_BOOT, len(long3)))].mean(1)
        out[f"length_{key}"] = {
            "spearman_vs_length": float(rho), "spearman_ci": ci(np.array(boot)),
            "longest_third_mean_diff": float(d[long3].mean()), "longest_third_ci": ci(lb),
            "longest_third_residues": [int(length[long3].min()), int(length[long3].max())],
            "all_mean_diff": float(d.mean()),
        }
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("arms", nargs="+", help="name=path/to/eval.json")
    p.add_argument("--pairs", required=True, help="comma-separated a-b")
    p.add_argument("--out", default=None)
    args = p.parse_args()
    arms = {s.split("=", 1)[0]: load(s.split("=", 1)[1]) for s in args.arms}
    res = {}
    for pair in args.pairs.split(","):
        x, y = pair.split("-")
        res[pair] = compare(arms[x], arms[y])
        print(f"\n=== {x} - {y} ({res[pair]['n_chains']} chains)")
        for key in METRICS:
            r = res[pair][key]
            print(f"  {key:22s} {r['a']:.4f} vs {r['b']:.4f}  diff {r['diff']:+.4f} "
                  f"[{r['ci'][0]:+.4f}, {r['ci'][1]:+.4f}]")
        for key in ("rmsf_pearson", "step_20ns_ratio"):
            r = res[pair][f"length_{key}"]
            print(f"  length x {key:16s} spearman {r['spearman_vs_length']:+.3f} "
                  f"[{r['spearman_ci'][0]:+.3f}, {r['spearman_ci'][1]:+.3f}]  longest third "
                  f"({r['longest_third_residues'][0]}-{r['longest_third_residues'][1]} res) "
                  f"{r['longest_third_mean_diff']:+.4f} [{r['longest_third_ci'][0]:+.4f}, "
                  f"{r['longest_third_ci'][1]:+.4f}]  all {r['all_mean_diff']:+.4f}")
    if args.out:
        open(args.out, "w").write(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
