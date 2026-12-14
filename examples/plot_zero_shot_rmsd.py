"""CA-RMSD traces on the fast folders: DESRES MD, the specialist and the zero-shot MSR_cath2 model.

    python examples/plot_zero_shot_rmsd.py   # mamba `md` env (numpy + matplotlib)

One row per system. Four starts, evenly spaced through each system's starts (not
picked), show the real MD microsecond, the specialist rollout (seed 0, 5 ns
steps) and the zero-shot rollout (seed 0, 10 ns steps), all three drawn every
10 ns: MD at 0.2 ns looks jumpier from the sampling alone, which would
exaggerate the zero-shot model's lack of motion. The specialist's starts sit up
to 5 ns before the zero-shot's; its trace is shifted onto the zero-shot clock. The right-hand panel is the CA-RMSD distribution
sharing the row's y axis: all held-out MD, and every frame of every seed of
each model.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# validated with dataviz validate_palette --pairs all: worst CVD dE 8.0, normal 18.7
MD_C, SPEC_C, ZS_C = "#3A78B8", "#C9692A", "#2E9E6B"
INK, MUTED, GRID = "#1F1F1E", "#6B6A66", "#E6E4DF"
SYSTEMS = [("cln025", "Chignolin", "340 K, 10 res"), ("bba", "BBA", "325 K, 28 res"), ("nug2", "NuG2", "350 K, 56 res")]
N_SHOWN = 4


def load(d: Path) -> tuple[list, list]:
    seeds = sorted(p for p in d.glob("seed*") if p.is_dir())
    return [np.load(s / "rmsd.npz") for s in seeds], [json.loads((s / "summary.json").read_text()) for s in seeds]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--zs", default="runs/zs_msr/{system}")
    p.add_argument("--specialist", default="runs/{system}_1us")
    p.add_argument("--out", default="docs/figures/zero_shot_fast_folders_rmsd.png")
    args = p.parse_args()

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
    fig = plt.figure(figsize=(13.5, 8.6), facecolor="white")
    gs = fig.add_gridspec(3, N_SHOWN + 1, width_ratios=[1] * N_SHOWN + [1.15], hspace=0.42, wspace=0.1)
    for row, (sysname, label, cond) in enumerate(SYSTEMS):
        zd, zs = load(Path(args.zs.format(system=sysname)))
        sd, ss = load(Path(args.specialist.format(system=sysname)))
        thr = zs[0]["folded_threshold_A"]
        n = zd[0]["model"].shape[0]
        shown = list(range(0, n, n // N_SHOWN))[:N_SHOWN]
        z_all = np.concatenate([d["model"].ravel() for d in zd])
        s_all = np.concatenate([d["model"].ravel() for d in sd])
        tail = zd[0]["tail"]
        ymax = float(np.ceil(max(np.percentile(tail, 99.9), z_all.max(), s_all.max()) / 2) * 2)
        z_start, s_start = np.asarray(zs[0]["starts"]), np.asarray(ss[0]["starts"])
        for j, i in enumerate(shown):
            ax = fig.add_subplot(gs[row, j])
            ax.axhspan(0, thr, color=GRID, lw=0, zorder=0)
            ax.plot(zd[0]["t_model_ns"], zd[0]["md"][i], color=MD_C, lw=1.2)  # MD at the zero-shot's times
            shift = (s_start[i] - z_start[i]) * 0.2  # ns; <= 0
            k = round(zs[0]["lag_ns"] / ss[0]["lag_ns"])  # specialist subsampled to the same spacing
            ax.plot(sd[0]["t_model_ns"][k - 1::k] + shift, sd[0]["model"][i][k - 1::k], color=SPEC_C, lw=1.2)
            ax.plot(zd[0]["t_model_ns"], zd[0]["model"][i], color=ZS_C, lw=1.8)
            ax.set_ylim(0, ymax)
            ax.set_xlim(0, 1000)
            ax.set_xticks([0, 500, 1000])
            for lab, ha in zip(ax.get_xticklabels(), ("left", "center", "right")):
                lab.set_horizontalalignment(ha)
            ax.grid(axis="y", color=GRID, lw=0.6)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.set_title(f"start {i + 1} of {n}", fontsize=8.5, color=MUTED, loc="left")
            if j:
                ax.set_yticklabels([])
            else:
                ax.set_ylabel(f"{label}  ({cond})\nCA-RMSD to native (Å)", color=INK)
            if row == len(SYSTEMS) - 1:
                ax.set_xlabel("time from start (ns)")
        ax = fig.add_subplot(gs[row, N_SHOWN])
        bins = np.linspace(0, ymax, 61)
        ax.axhspan(0, thr, color=GRID, lw=0, zorder=0)
        ax.hist(tail, bins=bins, density=True, orientation="horizontal", histtype="stepfilled", color=MD_C, alpha=0.2, lw=0)
        ax.hist(tail, bins=bins, density=True, orientation="horizontal", histtype="step", color=MD_C, lw=1.4)
        ax.hist(s_all, bins=bins, density=True, orientation="horizontal", histtype="step", color=SPEC_C, lw=1.4)
        ax.hist(z_all, bins=bins, density=True, orientation="horizontal", histtype="step", color=ZS_C, lw=2.0)
        ax.set_ylim(0, ymax)
        ax.set_yticklabels([])
        ax.grid(axis="x", color=GRID, lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_title("folded:  " + "  ·  ".join(f"{k} {100 * (x < thr).mean():.0f}%" for k, x in
                                                (("MD", tail), ("spec.", s_all), ("zero-shot", z_all))),
                     fontsize=8.5, color=MUTED, loc="left")
        if row == len(SYSTEMS) - 1:
            ax.set_xlabel("density (all frames)")
    fig.legend(
        [plt.Line2D([], [], color=MD_C, lw=1.2), plt.Line2D([], [], color=SPEC_C, lw=1.4),
         plt.Line2D([], [], color=ZS_C, lw=2.0), plt.Rectangle((0, 0), 1, 1, color=GRID, lw=0)],
        ["MD (DESRES; histogram = all held-out frames)",
         "specialist, trained on this system (5 ns steps)", "zero-shot MSR_cath2 model (10 ns steps)", "folded < 2.5 Å"],
        loc="lower center", ncol=4, frameon=False, fontsize=9, labelcolor=INK, bbox_to_anchor=(0.5, 0.0),
    )
    fig.suptitle("Fast folders, 1 µs rollouts: specialist vs zero-shot MSR_cath2 model (traces every 10 ns)", x=0.125, y=0.95,
                 ha="left", fontsize=12, color=INK, fontweight="bold")
    fig.subplots_adjust(bottom=0.1, top=0.9)
    fig.savefig(args.out, dpi=160, bbox_inches="tight")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
