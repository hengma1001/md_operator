"""Score zero-shot fast-folder rollouts against paired MD and the specialist runs.

    python examples/compare_zero_shot.py runs/zs_msr --specialist runs/{system}_1us

Both arguments are ``long_rollout.py`` set directories holding ``seed*/rmsd.npz``
(the specialist path takes ``{system}``). Per start, the sampling seeds are
averaged, so a start counts once; intervals are 95% bootstraps over starts.
Specialists ran at 5 ns steps; their traces are subsampled to the zero-shot step
before any autocorrelation is computed. Writes ``<zs>/compare.json`` (or
``--out``). Another zero-shot set can stand in as the reference, e.g.
``runs/zs_atlas --specialist runs/zs_msr/{system} --out runs/zs_atlas/compare_vs_msr.json``;
the "specialist" fields then hold that set.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

SYSTEMS = ("cln025", "bba", "nug2")
FOLDED_A = 2.5


def load(path: Path, every_ns: float | None = None) -> dict:
    runs = [np.load(d / "rmsd.npz") for d in sorted(path.glob("seed*")) if d.is_dir()]
    s = json.loads((sorted(d for d in path.glob("seed*") if d.is_dir())[0] / "summary.json").read_text())
    stride = 1 if every_ns is None else round(every_ns / s["lag_ns"])
    model = np.stack([r["model"][:, stride - 1:: stride] for r in runs])  # [seed, start, t]
    return {"model": model, "md": runs[0]["md"][:, stride - 1:: stride], "tail": runs[0]["tail"],
            "lag_ns": s["lag_ns"] * stride, "bond": float(np.mean([json.loads((d / "summary.json").read_text())
                                                                     ["final_bond_rms_A"] for d in sorted(path.glob("seed*")) if d.is_dir()]))}


def lag1(x: np.ndarray) -> np.ndarray:
    """Per-trajectory lag-1 autocorrelation of [..., t]."""
    x = x - x.mean(-1, keepdims=True)
    return (x[..., :-1] * x[..., 1:]).mean(-1) / x.var(-1)


def boot(f, n: int, n_boot: int = 10_000, seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed)
    b = [f(rng.integers(0, n, n)) for _ in range(n_boot)]
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("zs")
    p.add_argument("--specialist", default="runs/{system}_1us")
    p.add_argument("--out", default=None, help="default <zs>/compare.json")
    args = p.parse_args()
    out = {}
    for sysname in SYSTEMS:
        z = load(Path(args.zs) / sysname)
        sp = load(Path(args.specialist.format(system=sysname)), every_ns=z["lag_ns"])
        n = z["md"].shape[0]
        zf, mf, sf = ((z["model"] < FOLDED_A).mean((0, 2)), (z["md"] < FOLDED_A).mean(1),
                      (sp["model"] < FOLDED_A).mean((0, 2)))
        spf = (sp["md"] < FOLDED_A).mean(1)
        dz = z["model"].mean((0, 2)) - z["md"].mean(1)  # per-start paired mean-RMSD difference
        ds = sp["model"].mean((0, 2)) - sp["md"].mean(1)
        az, am = np.nanmean(lag1(z["model"]), 0), lag1(z["md"])
        p99 = np.percentile(z["tail"], 99)
        r = {
            "lag_ns": z["lag_ns"], "n_starts": n, "n_seeds": z["model"].shape[0],
            "bond_rms_A": z["bond"], "specialist_bond_rms_A": sp["bond"],
            "tail_p99_A": float(p99), "frac_above_tail_p99": float((z["model"] > p99).mean()),
            "md_paired_frac_above_tail_p99": float((z["md"] > p99).mean()),
            "folded": {"zero_shot": float(zf.mean()), "md": float(mf.mean()), "specialist": float(sf.mean()),
                       "specialist_md": float(spf.mean()),
                       "zero_shot_minus_md": float((zf - mf).mean()), "zero_shot_minus_md_ci": boot(lambda i: (zf - mf)[i].mean(), n)},
            "mean_rmsd": {"zero_shot": float(z["model"].mean()), "md": float(z["md"].mean()),
                          "specialist": float(sp["model"].mean()),
                          "zero_shot_minus_md": float(dz.mean()), "zero_shot_minus_md_ci": boot(lambda i: dz[i].mean(), n),
                          "specialist_minus_md": float(ds.mean()), "specialist_minus_md_ci": boot(lambda i: ds[i].mean(), n),
                          "abs_gap_zero_shot_minus_specialist": float(abs(dz.mean()) - abs(ds.mean())),
                          "abs_gap_zero_shot_minus_specialist_ci": boot(lambda i: abs(dz[i].mean()) - abs(ds[i].mean()), n)},
            "lag1_autocorr": {"zero_shot": float(np.nanmean(az)), "md": float(np.nanmean(am)),
                              "specialist": float(np.nanmean(lag1(sp["model"]))),
                              "zero_shot_minus_md": float(np.nanmean(az - am)),
                              "zero_shot_minus_md_ci": boot(lambda i: np.nanmean((az - am)[i]), n)},
            "per_start": {"zero_shot_folded": zf.tolist(), "md_folded": mf.tolist(),
                          "md_start_rmsd_A": z["md"][:, 0].tolist(), "zero_shot_mean_rmsd": z["model"].mean((0, 2)).tolist(),
                          "md_mean_rmsd": z["md"].mean(1).tolist()},
        }
        out[sysname] = r
        print(sysname, json.dumps({k: v for k, v in r.items() if k != "per_start"}, indent=1))
    Path(args.out or Path(args.zs) / "compare.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
