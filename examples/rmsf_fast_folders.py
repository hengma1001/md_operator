"""Per-residue C-alpha RMSF of 1 us rollouts against the paired MD, for one or more rollout sets.

    PYTHONPATH=examples python examples/rmsf_fast_folders.py --system cln025 runs/cln025_1us runs/cln025_1us_1ns

Each rollout set is a ``long_rollout.py`` output directory with ``seed*/``. Every
trajectory -- model or MD -- gets its own RMSF over its microsecond: C-alpha
superposed onto the trajectory's mean structure (two rounds), RMS deviation
per residue. Per start, the model's seeds are averaged, so a start counts once
whatever the number of seeds (pooling 3 seeds against 1 MD run inflated the
ATLAS RMSF by ~0.06, see rmsf-excess notes in atlas_protocol.md).

All sets are scored on the same 5 ns frames (``--every-ns``): a 1 ns set is
subsampled, and the paired MD is the microsecond after each start at that
spacing. Sets are paired by start order; each is scored against the MD after
its own starts (a 1 ns set's starts sit up to 4 ns before a 5 ns set's). Statistics: scale = median over residues of model / MD RMSF, Pearson
r over residues, both with 95% bootstraps over starts; and for the second and
later sets, the paired difference from the first set (same starts, same
resamples). Writes ``runs/msm/<system>/rmsf.json``.
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np

import build_msm
import long_rollout

warnings.filterwarnings("ignore", category=UserWarning)


def rmsf(x: np.ndarray) -> np.ndarray:
    """[T, nCA, 3] -> [nCA] RMSF about the superposed mean (two rounds)."""
    ref = x[0]
    for _ in range(2):
        xs = superpose(x, ref)
        ref = xs.mean(0)
    return np.sqrt(((xs - ref) ** 2).sum(-1).mean(0))


def superpose(x: np.ndarray, ref: np.ndarray) -> np.ndarray:
    xc = x - x.mean(1, keepdims=True)
    r = ref - ref.mean(0)
    h = np.einsum("nai,aj->nij", xc, r)
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(u @ vt))
    u[:, :, -1] *= d[:, None]
    return np.einsum("nai,nij->naj", xc, u @ vt)


def load_set(path: Path, ca: np.ndarray, every_ns: float) -> tuple[np.ndarray, dict[int, list[np.ndarray]], float]:
    import mdtraj as md

    per_start: dict[int, list[np.ndarray]] = {}
    lag_ns = None
    for seed_dir in sorted(path.glob("seed*")):
        summary = json.loads((seed_dir / "summary.json").read_text())
        lag_ns = summary["lag_ns"]
        stride = round(every_ns / lag_ns)
        starts = np.load(seed_dir / "rmsd.npz")["starts"]
        top = md.load(str(seed_dir / "topology_heavy.pdb")).topology
        for i, s in enumerate(starts):
            x = md.load(str(seed_dir / f"model_start{i}.xtc"), top=top).xyz[:, ca] * 10.0
            x = x[stride - 1:: stride]  # frames at every_ns, 2 every_ns, ...
            per_start.setdefault(int(s), []).append(rmsf(x))
    keys = np.array(sorted(per_start))
    return keys, per_start, lag_ns


def stats(model: np.ndarray, md: np.ndarray) -> tuple[float, float]:
    """model, md: [nStart, nCA] -> (median residue ratio of start-means, Pearson r)."""
    m, d = model.mean(0), md.mean(0)
    return float(np.median(m / d)), float(np.corrcoef(m, d)[0, 1])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("sets", nargs="+", help="rollout directories; the first is the baseline for differences")
    p.add_argument("--system", required=True, choices=build_msm.SYSTEMS)
    p.add_argument("--every-ns", type=float, default=5.0)
    p.add_argument("--n-boot", type=int, default=5000)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    _, _, _, traj_path, _ = long_rollout.SYSTEMS[args.system]
    traj = np.load(traj_path, mmap_mode="r")
    ca, _ = build_msm.ca_indices(args.system)
    step = round(args.every_ns / 0.2)

    sets = {}
    for s in args.sets:
        keys, per_start, lag_ns = load_set(Path(s), ca, args.every_ns)
        sets[s] = (keys, np.stack([np.mean(per_start[k], 0) for k in keys]), lag_ns,
                   min(len(v) for v in per_start.values()))
    keys = sets[args.sets[0]][0]
    for s, v in sets.items():
        # long_rollout.py puts the first start at range start + lag, so a 1 ns set's starts sit up
        # to 20 frames (4 ns) before a 5 ns set's; pair by order, each against its own paired MD
        if len(v[0]) != len(keys) or np.abs(v[0] - keys).max() > 25:
            raise SystemExit(f"{s}: starts do not pair with {args.sets[0]}")
    span = 1000.0  # ns
    md_by_set = {s: np.stack([rmsf(np.asarray(traj[k + step: k + step + round(span / 0.2): step][:, ca],
                                              dtype=np.float32)) for k in v[0]]) for s, v in sets.items()}
    md_rmsf = md_by_set[args.sets[0]]
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(keys), (args.n_boot, len(keys)))
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    out = {"system": args.system, "every_ns": args.every_ns, "n_starts": int(len(keys)),
           "md_mean_rmsf_A": float(md_rmsf.mean()), "md_rmsf_per_residue_A": md_rmsf.mean(0).tolist(), "sets": {}}
    base = None
    for s, (_, model, lag_ns, n_seeds) in sets.items():
        md_s = md_by_set[s]
        sc, r = stats(model, md_s)
        boots = np.array([stats(model[i], md_s[i]) for i in idx])
        entry = {"lag_ns": lag_ns, "starts": sets[s][0].tolist(), "md_mean_rmsf_A": float(md_s.mean()), "seeds_per_start": n_seeds, "scale": sc, "scale_ci": ci(boots[:, 0]),
                 "pearson": r, "pearson_ci": ci(boots[:, 1]), "mean_rmsf_A": float(model.mean()),
                 "rmsf_per_residue_A": model.mean(0).tolist()}
        if base is None:
            base = (model, boots)
        else:
            entry["minus_first"] = {"scale": sc - base_sc, "scale_ci": ci(boots[:, 0] - base[1][:, 0]),
                                    "pearson": r - base_r, "pearson_ci": ci(boots[:, 1] - base[1][:, 1])}
        if s == args.sets[0]:
            base_sc, base_r = sc, r
        out["sets"][s] = entry
        line = (f"{s:28s} lag {lag_ns:g} ns  scale {sc:.3f} [{entry['scale_ci'][0]:.3f}, {entry['scale_ci'][1]:.3f}]"
                f"  r {r:.3f} [{entry['pearson_ci'][0]:.3f}, {entry['pearson_ci'][1]:.3f}]")
        if "minus_first" in entry:
            mf = entry["minus_first"]
            line += (f"  | minus first: scale {mf['scale']:+.3f} [{mf['scale_ci'][0]:+.3f}, {mf['scale_ci'][1]:+.3f}]"
                     f"  r {mf['pearson']:+.3f} [{mf['pearson_ci'][0]:+.3f}, {mf['pearson_ci'][1]:+.3f}]")
        print(line, flush=True)
    print(f"MD mean RMSF {md_rmsf.mean():.2f} A over {len(keys)} starts")
    dest = Path(args.out) if args.out else Path("runs/msm") / args.system / "rmsf.json"
    dest.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
