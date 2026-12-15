"""CA-RMSD traces on the fast folders: DESRES MD against one or two model sets.

    python examples/plot_zero_shot_rmsd.py   # mamba `md` env (numpy + matplotlib)

    # the two zero-shot models side by side, no specialist
    python examples/plot_zero_shot_rmsd.py --specialist none \
        --second 'runs/zs_atlas/{system}' --second-label "zero-shot ATLAS model" \
        --starts span --out docs/figures/zero_shot_atlas_fast_folders_rmsd.png

One row per system. Four starts per system show the real MD microsecond and each
model's rollout (seed 0), all drawn every 10 ns: MD at 0.2 ns looks jumpier from
the sampling alone, which would exaggerate a model's lack of motion. Every model
trace is subsampled to the reference set's step (``--zs``) and shifted onto its
clock, since a 5 ns set's starts sit up to 5 ns earlier. The right-hand panel is
the CA-RMSD distribution sharing the row's y axis: all held-out MD, and every
frame of every seed of each model.

``--starts stride`` (default) takes every ``n // 4``-th start, so start n is not
reached; ``span`` takes four evenly spaced from the first start to the last,
which on NuG2 includes an end-of-trajectory island start. Neither picks.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# validated with dataviz validate_palette --pairs all: worst CVD dE 8.0, normal 17.3
MD_C, SPEC_C, ZS_C, ATLAS_C = "#3A78B8", "#C9692A", "#2E9E6B", "#B5478B"
INK, MUTED, GRID = "#1F1F1E", "#6B6A66", "#E6E4DF"
SYSTEMS = [("cln025", "Chignolin", "340 K, 10 res"), ("bba", "BBA", "325 K, 28 res"), ("nug2", "NuG2", "350 K, 56 res")]
N_SHOWN = 4


def load(d: Path) -> tuple[list, list]:
    seeds = sorted(p for p in d.glob("seed*") if p.is_dir())
    return [np.load(s / "rmsd.npz") for s in seeds], [json.loads((s / "summary.json").read_text()) for s in seeds]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--zs", default="runs/zs_msr/{system}", help="reference model set; sets the time grid")
    p.add_argument("--zs-label", default="zero-shot MSR_cath2 model (10 ns steps)")
    p.add_argument("--specialist", default="runs/{system}_1us", help="'none' to omit")
    p.add_argument("--second", default=None, help="a second model set, drawn on top")
    p.add_argument("--second-label", default="second model")
    p.add_argument("--starts", default="stride", choices=("stride", "span"))
    p.add_argument("--title", default=None)
    p.add_argument("--out", default="docs/figures/zero_shot_fast_folders_rmsd.png")
    args = p.parse_args()

    # (path template, label, colour, linewidth); the reference set is always first
    series = [(args.zs, args.zs_label, ZS_C, 1.8)]
    if args.specialist.lower() != "none":
        series.insert(0, (args.specialist, "specialist, trained on this system (5 ns steps)", SPEC_C, 1.2))
    if args.second:
        series.append((args.second, args.second_label, ATLAS_C, 1.8))

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
    fig = plt.figure(figsize=(13.5, 8.6), facecolor="white")
    gs = fig.add_gridspec(3, N_SHOWN + 1, width_ratios=[1] * N_SHOWN + [1.15], hspace=0.42, wspace=0.1)
    for row, (sysname, label, cond) in enumerate(SYSTEMS):
        zd, zs = load(Path(args.zs.format(system=sysname)))
        sets = [load(Path(tpl.format(system=sysname))) for tpl, *_ in series]
        thr = zs[0]["folded_threshold_A"]
        n = zd[0]["model"].shape[0]
        shown = (list(range(0, n, n // N_SHOWN))[:N_SHOWN] if args.starts == "stride"
                 else np.linspace(0, n - 1, N_SHOWN).round().astype(int).tolist())
        alls = [np.concatenate([d["model"].ravel() for d in sd]) for sd, _ in sets]
        tail = zd[0]["tail"]
        ymax = float(np.ceil(max(np.percentile(tail, 99.9), *(a.max() for a in alls)) / 2) * 2)
        z_start = np.asarray(zs[0]["starts"])
        for j, i in enumerate(shown):
            ax = fig.add_subplot(gs[row, j])
            ax.axhspan(0, thr, color=GRID, lw=0, zorder=0)
            ax.plot(zd[0]["t_model_ns"], zd[0]["md"][i], color=MD_C, lw=1.2)  # MD at the reference set's times
            for (sd, ss), (_, _, colour, lw) in zip(sets, series):
                k = round(zs[0]["lag_ns"] / ss[0]["lag_ns"])  # subsample to the reference spacing
                shift = (np.asarray(ss[0]["starts"])[i] - z_start[i]) * 0.2  # ns; <= 0
                ax.plot(sd[0]["t_model_ns"][k - 1::k] + shift, sd[0]["model"][i][k - 1::k], color=colour, lw=lw)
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
        for a, (_, _, colour, lw) in zip(alls, series):
            ax.hist(a, bins=bins, density=True, orientation="horizontal", histtype="step", color=colour, lw=lw + 0.2)
        ax.set_ylim(0, ymax)
        ax.set_yticklabels([])
        ax.grid(axis="x", color=GRID, lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        short = {SPEC_C: "spec.", ZS_C: "zero-shot" if not args.second else "MSR_cath2", ATLAS_C: "ATLAS"}
        ax.set_title("folded:  " + "  ·  ".join(f"{k} {100 * (x < thr).mean():.0f}%" for k, x in
                                                [("MD", tail)] + [(short[c], a) for a, (_, _, c, _) in zip(alls, series)]),
                     fontsize=8.5, color=MUTED, loc="left")
        if row == len(SYSTEMS) - 1:
            ax.set_xlabel("density (all frames)")
    fig.legend(
        [plt.Line2D([], [], color=MD_C, lw=1.2)]
        + [plt.Line2D([], [], color=c, lw=lw + 0.2) for _, _, c, lw in series]
        + [plt.Rectangle((0, 0), 1, 1, color=GRID, lw=0)],
        ["MD (DESRES; histogram = all held-out frames)"] + [lab for _, lab, _, _ in series] + ["folded < 2.5 Å"],
        loc="lower center", ncol=4, frameon=False, fontsize=9, labelcolor=INK, bbox_to_anchor=(0.5, 0.0),
    )
    fig.suptitle(args.title or "Fast folders, 1 µs rollouts: specialist vs zero-shot MSR_cath2 model (traces every 10 ns)",
                 x=0.125, y=0.95, ha="left", fontsize=12, color=INK, fontweight="bold")
    fig.subplots_adjust(bottom=0.1, top=0.9)
    fig.savefig(args.out, dpi=160, bbox_inches="tight")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
