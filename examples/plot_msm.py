"""Figure for docs/msm.md: MD implied timescales, and folding / unfolding times of MD vs model.

    /nfs/lambda_stor_01/homes/heng.ma/mamba/envs/md/bin/python examples/plot_msm.py            # 5 ns steps
    /nfs/lambda_stor_01/homes/heng.ma/mamba/envs/md/bin/python examples/plot_msm.py --step 1   # 1 ns steps

Reads ``runs/msm/<system>/{its.npz, summary.json, model_<system>_1us[_1ns].json}``;
writes ``docs/figures/msm_fast_folders[_1ns].png``. Needs only numpy and matplotlib
(the project .venv has no matplotlib).
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

MD_C, MODEL_C = "#3A78B8", "#C9692A"  # same validated pair as plot_long_rollout.py
INK, MUTED, GRID = "#1F1F1E", "#6B6A66", "#E6E4DF"
SYSTEMS = [("cln025", "Chignolin"), ("bba", "BBA"), ("nug2", "NuG2")]
LAG = "200.0"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=int, choices=(5, 1), default=5, help="rollout step (ns)")
    step = ap.parse_args().step
    suffix = "" if step == 5 else "_1ns"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.4), facecolor="white")
    for c, (s, label) in enumerate(SYSTEMS):
        d = Path("runs/msm") / s
        its = np.load(d / "its.npz")
        md_sum = json.loads((d / "summary.json").read_text())["msm"]
        model = json.loads((d / f"model_{s}_1us{suffix}.json").read_text())["lags"][LAG]

        ax = axes[0, c]
        lags = its["lags_ns"]
        for i in range(3):
            lo, hi = np.percentile(its["its_samples_ns"][i], [2.5, 97.5], axis=1)
            ax.fill_between(lags, lo / 1000, hi / 1000, color=MD_C, alpha=0.18 if i == 0 else 0.08, lw=0)
            ax.plot(lags, its["its_ns"][i] / 1000, color=MD_C if i == 0 else MUTED, lw=2 if i == 0 else 1,
                    marker="o", ms=3)
        ax.fill_between(lags, 1e-4, lags / 1000, color=GRID, lw=0)  # t < lag is not resolvable
        ax.axvline(float(LAG), color=MUTED, lw=0.8, ls=(0, (3, 3)))
        ax.set_xscale("log"), ax.set_yscale("log")
        ax.set_ylim(lags[0] / 1000 * 0.8, its["its_ns"][0].max() / 1000 * 3)
        ax.set_xlabel("MSM lag (ns)")
        if c == 0:
            ax.set_ylabel("implied timescale (µs)")
        ax.set_title(f"{label}: MD implied timescales", loc="left", fontsize=10, color=INK)
        ax.text(float(LAG) * 1.08, ax.get_ylim()[0] * 1.3, "lag used", color=MUTED, fontsize=8)
        ax.grid(color=GRID, lw=0.6, which="major")

        ax = axes[1, c]
        keys = [("tau_fold_us", "τ fold"), ("tau_unfold_us", "τ unfold"), ("t2_us", "relaxation t2")]
        y = np.arange(len(keys))
        for k, (key, _) in enumerate(keys):
            for off, val, ci, col in ((-0.14, md_sum[key], md_sum["ci_block"][key], MD_C),
                                      (0.14, model["model"][key], model["model_ci"][key], MODEL_C)):
                lo, hi = min(ci[0], val), max(ci[1], val)  # point can sit outside a skewed bootstrap
                ax.plot([lo, hi], [k + off] * 2, color=col, lw=2, solid_capstyle="round")
                ax.plot(val, k + off, "o", color=col, ms=7, mec="white", mew=1.5)
        ax.set_yticks(y, [n for _, n in keys])
        ax.invert_yaxis()
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())  # minor labels collide on narrow ranges
        ax.set_xlabel("µs (95% interval)")
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_title(f"{label}: MSM at 200 ns lag", loc="left", fontsize=10, color=INK)
    for ax in axes.flat:
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    handles = [plt.Line2D([], [], color=MD_C, marker="o", lw=2, label="MD (full trajectory)"),
               plt.Line2D([], [], color=MODEL_C, marker="o", lw=2, label=f"model (1 µs rollouts, {step} ns steps)")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    out = Path(f"docs/figures/msm_fast_folders{suffix}.png")
    fig.savefig(out, dpi=160)
    print(out)


if __name__ == "__main__":
    main()
