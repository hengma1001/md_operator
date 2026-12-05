"""Figure for examples/long_rollout.py: CA-RMSD traces and distributions.

    python examples/plot_long_rollout.py runs/bba_1us/seed0 runs/bba_1us/seed1 runs/bba_1us/seed2 --out runs/bba_1us/rmsd_1us.png

Top: small multiples for up to eight starts (evenly picked; one per held-out
block for NuG2), the real MD microsecond (every 0.2 ns) against the seed-0
model rollout from the same start (every 5 ns). Bottom: the CA-RMSD
distribution of all model frames (every seed) against all held-out MD, with
the folded threshold.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

MD_C, MODEL_C = "#3A78B8", "#C9692A"  # validated pair (dataviz validate_palette: all checks pass)
INK, MUTED, GRID = "#1F1F1E", "#6B6A66", "#E6E4DF"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("runs", nargs="+")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    data = [np.load(Path(r) / "rmsd.npz") for r in args.runs]
    summ = [json.loads((Path(r) / "summary.json").read_text()) for r in args.runs]
    d0, thr = data[0], summ[0]["folded_threshold_A"]
    n = d0["model"].shape[0]
    shown = list(range(0, n, max(1, n // 8)))[:8]
    rows = (len(shown) + 3) // 4
    s0 = summ[0]
    name = f"CA-RMSD to {s0.get('native', '1FME').removesuffix('_native')} (Å)"
    model_all = np.concatenate([d["model"].ravel() for d in data])
    top = max(np.percentile(d0["md_dense"], 99.9), np.percentile(model_all, 99.5))
    ymax = float(np.ceil(top / 2) * 2)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
    fig = plt.figure(figsize=(12, 2.4 * rows + 2.4), facecolor="white")
    gs = fig.add_gridspec(rows + 1, 4, height_ratios=[1] * rows + [1.25], hspace=0.55, wspace=0.12)
    for j, i in enumerate(shown):
        ax = fig.add_subplot(gs[j // 4, j % 4])
        ax.axhspan(0, thr, color=GRID, lw=0, zorder=0)
        ax.plot(d0["t_dense_ns"], d0["md_dense"][i], color=MD_C, lw=0.6, alpha=0.9)
        ax.plot(d0["t_model_ns"], d0["model"][i], color=MODEL_C, lw=1.4)
        ax.set_ylim(0, ymax)
        ax.set_xlim(0, d0["t_dense_ns"][-1])
        ax.set_xticks([0, 500, 1000])
        for lab, ha in zip(ax.get_xticklabels(), ("left", "center", "right")):
            lab.set_horizontalalignment(ha)
        ax.grid(axis="y", color=GRID, lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_title(f"start {i + 1}: frame {int(d0['starts'][i]):,}", fontsize=8.5, color=MUTED, loc="left")
        if j % 4:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel("CA-RMSD (Å)")
        if j // 4 == rows - 1:
            ax.set_xlabel("time from start (ns)")
        else:
            ax.set_xticklabels([])

    ax = fig.add_subplot(gs[rows, :])
    hmax = float(np.ceil(max(model_all.max(), d0["tail"].max())))  # every frame counted
    bins = np.linspace(0, hmax, 101)
    ax.hist(d0["tail"], bins=bins, density=True, histtype="stepfilled", color=MD_C, alpha=0.25, lw=0)
    ax.hist(d0["tail"], bins=bins, density=True, histtype="step", color=MD_C, lw=1.6)
    ax.hist(model_all, bins=bins, density=True, histtype="step", color=MODEL_C, lw=2.0)
    ax.axvline(thr, color=MUTED, lw=0.8, ls=(0, (3, 3)))
    ax.grid(axis="y", color=GRID, lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_xlabel(name)
    ax.set_ylabel("density")
    mt = summ[0]["md_tail"]
    fm = np.mean([(d["model"] < thr).mean() for d in data])
    ax.legend(
        [plt.Line2D([], [], color=MD_C, lw=1.6), plt.Line2D([], [], color=MODEL_C, lw=2.0)],
        [f"MD, held-out {s0.get('held_out_us', 22.3):.0f} µs: mean {mt['mean_rmsd_A']:.2f} Å, folded {100 * mt['folded_fraction']:.1f}%",
         f"model, {len(data) * n} × 1 µs: mean {model_all.mean():.2f} Å, folded {100 * fm:.1f}%"],
        frameon=False, loc="upper right", fontsize=8.5, labelcolor=INK,
    )
    ax.text(thr + 0.15, ax.get_ylim()[1] * 0.92, f"folded < {thr} Å", color=MUTED, fontsize=8)
    fig.legend(
        [plt.Line2D([], [], color=MD_C, lw=1.2), plt.Line2D([], [], color=MODEL_C, lw=1.6),
         plt.Rectangle((0, 0), 1, 1, color=GRID, lw=0)],
        ["MD (DESRES, every 0.2 ns)", "model rollout, seed 0 (every 5 ns)", f"folded < {thr} Å"],
        loc="upper left", bbox_to_anchor=(0.118, 1 - 0.27 / fig.get_figheight()), ncol=3, frameon=False, fontsize=9, labelcolor=INK,
    )
    fig.suptitle(f"{s0.get('label', 'BBA (1FME)')}, 1 µs: model rollouts vs the DESRES trajectory", x=0.125, ha="left",
                 fontsize=12, color=INK, fontweight="bold")
    fig.savefig(args.out, dpi=160, bbox_inches="tight")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
