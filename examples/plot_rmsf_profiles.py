"""Per-residue CA RMSF on a few MSR_cath2 validation domains: model vs MD.

Reads the eval JSON (model and MD runs 1-3 profiles) and adds MD's own spread:
RMSF of disjoint 3-run sets drawn from the remaining runs (4, 5, 6, ...), the same
trajectory count the model and the reference line use. Needs only numpy and
matplotlib (the mamba `md` env); CA indices come from the PDB, with heavy atoms
taken in file order as in prepare_msr_cath2.py.

    python examples/plot_rmsf_profiles.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

MD_C, MODEL_C = "#3A78B8", "#C9692A"  # validated pair shared with plot_msm.py
BAND_C = "#B9CDE3"
INK, MUTED, GRID = "#1F1F1E", "#6B6A66", "#E6E4DF"
# two per MD-RMSF tercile (rigid, middle, flexible), nearest the tercile's median r and scale
DOMAINS = ["cath2_3lzcA02", "cath2_2f5tX01", "cath2_2jt1A00", "cath2_2rnrB00", "cath2_2x3fA01", "cath2_5d1oA01"]
TERCILE = ["rigid", "rigid", "middle", "middle", "flexible", "flexible"]


def ca_heavy_index(pdb: str) -> np.ndarray:
    idx, k = [], 0
    for ln in Path(pdb).read_text().splitlines():
        if not ln.startswith(("ATOM", "HETATM")):
            continue
        el = ln[76:78].strip() or ln[12:16].strip()[0]
        if el == "H":
            continue
        if ln[12:16].strip() == "CA":
            idx.append(k)
        k += 1
    return np.array(idx)


def _align(x: np.ndarray, ref: np.ndarray) -> np.ndarray:
    xc, rc = x - x.mean(1, keepdims=True), ref - ref.mean(0)
    u, _, vt = np.linalg.svd(np.einsum("nai,aj->nij", xc, rc))
    d = np.sign(np.linalg.det(u @ vt))
    u[:, :, -1] *= d[:, None]
    return np.einsum("nai,nij->naj", xc, u @ vt)


def rmsf(frames: np.ndarray) -> np.ndarray:
    """Same as eval_atlas.rmsf: align to frame 0, then to the mean."""
    a = _align(frames, frames[0])
    a = _align(a, a.mean(0))
    return np.sqrt(((a - a.mean(0)) ** 2).sum(-1).mean(0))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default="runs/msr_cath2_flowfull/eval_val_final.json")
    ap.add_argument("--prepared-dir", default="data/msr_cath2")
    ap.add_argument("--out", default="docs/figures/msr_cath2_rmsf_profiles.png")
    args = ap.parse_args()
    chains = {c["name"]: c for c in json.load(open(args.eval))["chains"]}
    man = {c["name"]: c for c in json.load(open(Path(args.prepared_dir) / "manifest.json"))["chains"]}

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
    fig, axes = plt.subplots(3, 2, figsize=(11, 8.2), facecolor="white")
    for ax, name, ter in zip(axes.flat, DOMAINS, TERCILE):
        c, m = chains[name], man[name]
        ca = ca_heavy_index(m["topology"])
        runs = [np.load(r["path"], mmap_mode="r")[:, ca].astype(np.float64) for r in m["runs"]]
        md_ref = np.asarray(c["md_rmsf_A"])
        check = rmsf(np.concatenate(runs[:3]))
        assert np.allclose(check, md_ref, atol=2e-3), (name, np.abs(check - md_ref).max())
        sets = np.array([rmsf(np.concatenate(runs[k:k + 3])) for k in range(3, len(runs) - 2, 3)])
        lo, hi = np.percentile(sets, [10, 90], axis=0)
        model = np.asarray(c["model_rmsf_A"])
        x = np.arange(1, len(md_ref) + 1)
        ax.fill_between(x, lo, hi, color=BAND_C, lw=0, label="MD, other 3-run sets (10th–90th percentile)")
        ax.plot(x, md_ref, color=MD_C, lw=2, label="MD, runs 1–3 (reference)")
        ax.plot(x, model, color=MODEL_C, lw=2, label="model, 9 × 1 µs rollouts")
        inside = np.mean((model >= lo) & (model <= hi))
        ax.set_title(f"{name.removeprefix('cath2_')}  ·  {ter}  ·  r {c['rmsf_pearson']:.2f} (MD self "
                     f"{c['md_self_pearson']:.2f})  ·  scale {c['rmsf_scale']:.2f}  ·  {inside:.0%} in band",
                     fontsize=9, color=INK, loc="left")
        ax.set_xlim(1, len(x))
        ax.set_ylim(0, None)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        print(f"{name}: {len(runs)} runs, {len(sets)} sets, model in band {inside:.0%}, "
              f"model/band-median {np.median(model / np.median(sets, 0)):.2f}")
    for ax in axes[-1]:
        ax.set_xlabel("residue")
    for ax in axes[:, 0]:
        ax.set_ylabel("CA RMSF (Å)")
    h, lab = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(args.out, dpi=160)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
