"""Figure for the stratified swarm (docs/msm.md).

    /nfs/lambda_stor_01/homes/heng.ma/mamba/envs/md/bin/python examples/plot_swarm.py

Reads ``runs/msm_swarm/<system>/summary.json`` (from ``msm_swarm.py analyze``)
and ``runs/msm/<system>/{tics.npy, folded_set.npy, tica_model.npz}``. Rows:

1. per start microstate, P(in the other PCCA+ set one lag later), model
   against MD swarm, at the 200 ns lag;
2. the same excess (model - MD swarm) on the microstate centres in TICA
   space, over MD's free-energy contours;
3. model / MD-swarm ratio of t2, tau_fold and tau_unfold with the 95%
   bootstrap over start states.

Writes ``docs/figures/msm_swarm.png``.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

INK, MUTED, GRID = "#1F1F1E", "#6B6A66", "#E6E4DF"
FOLD_C, UNF_C = "#C9692A", "#3A78B8"  # validated pair, as in plot_long_rollout.py
SYSTEMS = [("cln025", "Chignolin"), ("bba", "BBA"), ("nug2", "NuG2")]
LAG = "200.0"


def main() -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
    fig, axes = plt.subplots(3, 3, figsize=(12, 11.5), facecolor="white",
                             gridspec_kw={"height_ratios": [1, 1, 0.55]})
    for c, (s, label) in enumerate(SYSTEMS):
        j = json.loads((Path("runs/msm_swarm") / s / "summary.json").read_text())["lags"][LAG]
        pm = np.array(j["crossing_per_state"]["model"])
        pd = np.array(j["crossing_per_state"]["md_swarm"])
        ok = (pm >= 0) & (pd >= 0)
        folded = np.isin(np.arange(len(pm)), np.load(Path("runs/msm") / s / "folded_set.npy"))

        ax = axes[0, c]
        ax.plot([0, 1], [0, 1], color=MUTED, lw=0.8, ls=(0, (3, 3)))
        for sel, col, name in ((~folded & ok, UNF_C, "unfolded-set states"), (folded & ok, FOLD_C, "folded-set states")):
            ax.scatter(pd[sel], pm[sel], s=14, color=col, alpha=0.75, lw=0, label=name)
        ax.set_xlim(-0.02, 1.02), ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel("MD swarm: P(other set after 200 ns)")
        if c == 0:
            ax.set_ylabel("model: P(other set after 200 ns)")
            ax.legend(frameon=False, fontsize=8, loc="upper left")
        r = j["crossing_summary"]["pearson_over_states"]
        ax.text(0.98, 0.03, f"r = {r:.2f}", transform=ax.transAxes, ha="right", fontsize=8.5, color=MUTED)
        ax.set_title(f"{label}: crossing per start state", loc="left", fontsize=10, color=INK)
        ax.grid(color=GRID, lw=0.6)

        ax = axes[1, c]
        y = np.load(Path("runs/msm") / s / "tics.npy")
        cen = np.load(Path("runs/msm") / s / "tica_model.npz")["centers"]
        lo, hi = np.percentile(y, 0.05, axis=0), np.percentile(y, 99.95, axis=0)
        edges = [np.linspace(lo[i], hi[i], 81) for i in range(2)]
        h, _, _ = np.histogram2d(y[:, 0], y[:, 1], bins=edges)
        with np.errstate(divide="ignore"):
            f = -np.log(h / h.sum())
        f = (f - f[np.isfinite(f)].min()).T
        xc, yc = 0.5 * (edges[0][1:] + edges[0][:-1]), 0.5 * (edges[1][1:] + edges[1][:-1])
        ax.contour(xc, yc, np.where(np.isfinite(f), f, 9), levels=[1, 3, 5, 7], colors=MUTED, linewidths=0.6)
        ex = np.where(ok, pm - pd, np.nan)
        lim = 0.6
        sc = ax.scatter(cen[ok, 0], cen[ok, 1], c=ex[ok], cmap="RdBu_r", vmin=-lim, vmax=lim, s=28,
                        edgecolors=np.where(folded[ok], INK, "none"), linewidths=0.7)
        ax.scatter(cen[~ok, 0], cen[~ok, 1], s=10, marker="x", color=MUTED, lw=0.6)
        fig.colorbar(sc, ax=ax, label="model − MD swarm", shrink=0.85)
        ax.set_xlabel("IC1"), ax.set_ylabel("IC2")
        ax.set_title(f"{label}: excess crossing (outlined: folded set)", loc="left", fontsize=10, color=INK)

        ax = axes[2, c]
        keys = [("t2_us", "relaxation t2"), ("tau_fold_us", "τ fold"), ("tau_unfold_us", "τ unfold")]
        ratio_ci = j["model_vs_md_swarm"]
        for k, (key, _) in enumerate(keys):
            val = j["model"][key] / j["md_swarm"][key]
            lo_, hi_ = ratio_ci[key]
            ax.plot([min(lo_, val), max(hi_, val)], [k, k], color=INK, lw=2, solid_capstyle="round")
            ax.plot(val, k, "o", color=INK, ms=7, mec="white", mew=1.5)
            ax.text(max(hi_, val) * 1.15, k, f"{val:.2f}×", va="center", fontsize=8, color=MUTED)
        ax.axvline(1, color=MUTED, lw=0.8, ls=(0, (3, 3)))
        ax.set_xscale("log")
        ax.set_xlim(0.015, 30)
        ax.set_yticks(range(len(keys)), [n for _, n in keys])
        ax.invert_yaxis()
        ax.set_xlabel("model / MD swarm (95% interval)")
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_title(f"{label}: kinetics ratio", loc="left", fontsize=10, color=INK)
    for ax in axes.flat:
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    fig.tight_layout()
    out = Path("docs/figures/msm_swarm.png")
    fig.savefig(out, dpi=150)
    print(out)


if __name__ == "__main__":
    main()
