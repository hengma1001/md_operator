"""TICA landscapes of the fast folders: MD free energy, what the ICs mean, and where the model goes.

    # 1. project model rollouts onto the MSM's TICA (project .venv: needs deeptime, mdtraj)
    PYTHONPATH=examples .venv/bin/python examples/plot_tica.py project
    # 2. plot (mamba env md: matplotlib)
    /nfs/lambda_stor_01/homes/heng.ma/mamba/envs/md/bin/python examples/plot_tica.py plot

Coordinates are the 2 kinetic-map ICs of ``build_msm.py`` (inverse C-alpha
distances, TICA lag 5 ns), fitted on the whole MD trajectory. Rows:

1. MD free energy -ln p(IC1, IC2) in kT, with the 200 microstate centres
   marked by PCCA+ set (folded filled, unfolded open);
2. MD mean C-alpha RMSD to native per bin -- which direction is folding;
3. model, 5 ns steps (``runs/<system>_1us``), and
4. model, 1 ns steps (``runs/<system>_1us_1ns``): free energy of the frames
   the 1 us rollouts visited, over MD's contours. These rollouts start from
   8-16 frames, so their density is not an equilibrium estimate (see
   ``msm_swarm.py`` for the stratified one).

``project`` writes ``runs/msm/<system>/tica_model.npz``; ``plot`` writes
``docs/figures/tica_fast_folders.png``.

Zero-shot (MSR_cath2 model, ``runs/zs_msr/<system>``, and ATLAS model,
``runs/zs_atlas/<system>``, both 10 ns steps) against the specialist 5 ns
rollouts subsampled to 10 ns:

    PYTHONPATH=examples .venv/bin/python examples/plot_tica.py project_zs
    /nfs/lambda_stor_01/homes/heng.ma/mamba/envs/md/bin/python examples/plot_tica.py plot_zs

``project_zs`` writes ``runs/msm/<system>/tica_zs.npz`` (ICs plus a start index
per frame); ``plot_zs`` writes ``docs/figures/tica_fast_folders_zero_shot.png``
and ``runs/zs_msr/tica_coverage.json``: the fraction of frames in bins MD puts
above 7 kT or never visits, with 95% bootstraps over starts (seeds pooled per
start). The reference is MD's own 1 us window after each start at the same 10 ns
spacing ("md"; biased low, since those frames are part of the landscape), and
zero-shot minus specialist / MD (and ATLAS minus MSR_cath2) differences are
paired by start.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

SYSTEMS = [("cln025", "Chignolin"), ("bba", "BBA"), ("nug2", "NuG2")]
SETS = [("1us", "model, 5 ns steps"), ("1us_1ns", "model, 1 ns steps")]


def project() -> None:
    import warnings

    import mdtraj as md

    import build_msm

    warnings.filterwarnings("ignore", category=UserWarning)
    for s, _ in SYSTEMS:
        feat = build_msm.load(Path("runs/msm") / s / "featurizer.pkl")
        ca, _ = build_msm.ca_indices(s)
        out = {"centers": feat.centers[:, :2]}
        for tag, _ in SETS:
            ys = []
            for sd in sorted(Path(f"runs/{s}_{tag}").glob("seed*")):
                top = md.load(str(sd / "topology_heavy.pdb")).topology
                for f in sorted(sd.glob("model_start*.xtc")):
                    ys.append(feat.tics(md.load(str(f), top=top).xyz[:, ca] * 10.0)[:, :2])
            out[tag] = np.concatenate(ys).astype(np.float32)
            print(s, tag, out[tag].shape, flush=True)
        np.savez(Path("runs/msm") / s / "tica_model.npz", **out)


ZS_SETS = [("spec", "runs/{s}_1us", 2, "specialist, 10 ns spacing"),
           ("zs", "runs/zs_msr/{s}", 1, "zero-shot MSR_cath2, 10 ns steps"),
           ("atlas", "runs/zs_atlas/{s}", 1, "zero-shot ATLAS, 10 ns steps")]


def project_zs() -> None:
    import warnings

    import mdtraj as md

    import build_msm

    warnings.filterwarnings("ignore", category=UserWarning)
    for s, _ in SYSTEMS:
        feat = build_msm.load(Path("runs/msm") / s / "featurizer.pkl")
        ca, _ = build_msm.ca_indices(s)
        out = {"centers": feat.centers[:, :2]}
        for key, root, k, _ in ZS_SETS:
            ys, st = [], []
            for sd in sorted(p for p in Path(root.format(s=s)).glob("seed*") if p.is_dir()):
                top = md.load(str(sd / "topology_heavy.pdb")).topology
                for f in sorted(sd.glob("model_start*.xtc"), key=lambda f: int(f.stem[11:])):
                    # frames exclude the start; [k-1::k] puts the 5 ns specialist on the 10 ns grid
                    y = feat.tics(md.load(str(f), top=top).xyz[k - 1::k, ca] * 10.0)[:, :2]
                    ys.append(y)
                    st.append(np.full(len(y), int(f.stem[11:])))
            out[f"{key}_y"] = np.concatenate(ys).astype(np.float32)
            out[f"{key}_start"] = np.concatenate(st)
            print(s, key, out[f"{key}_y"].shape, flush=True)
        np.savez(Path("runs/msm") / s / "tica_zs.npz", **out)


def free_energy(y: np.ndarray, edges) -> np.ndarray:
    h, _, _ = np.histogram2d(y[:, 0], y[:, 1], bins=edges)
    p = h / h.sum()
    with np.errstate(divide="ignore"):
        f = -np.log(p)
    return (f - f[np.isfinite(f)].min()).T  # [y, x] for imshow/contour


def plot() -> None:
    import matplotlib.pyplot as plt

    INK, MUTED = "#1F1F1E", "#6B6A66"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
    fig, axes = plt.subplots(4, 3, figsize=(12, 14.5), facecolor="white")
    fmax = 8.0
    for c, (s, label) in enumerate(SYSTEMS):
        d = Path("runs/msm") / s
        y = np.load(d / "tics.npy")
        rmsd = np.load(d / "rmsd.npy")
        folded = np.load(d / "folded_set.npy")
        m = np.load(d / "tica_model.npz")
        allpts = np.concatenate([y] + [m[t] for t, _ in SETS])
        lo, hi = np.percentile(allpts, 0.05, axis=0), np.percentile(allpts, 99.95, axis=0)
        pad = 0.05 * (hi - lo)
        edges = [np.linspace(lo[i] - pad[i], hi[i] + pad[i], 81) for i in range(2)]
        ext = [edges[0][0], edges[0][-1], edges[1][0], edges[1][-1]]
        xc = 0.5 * (edges[0][1:] + edges[0][:-1])
        yc = 0.5 * (edges[1][1:] + edges[1][:-1])
        f_md = free_energy(y, edges)

        ax = axes[0, c]
        im = ax.imshow(np.clip(f_md, 0, fmax), origin="lower", extent=ext, aspect="auto", cmap="Blues_r",
                       vmin=0, vmax=fmax)
        cen = m["centers"]
        isf = np.isin(np.arange(len(cen)), folded)
        ax.scatter(cen[~isf, 0], cen[~isf, 1], s=9, facecolors="none", edgecolors=INK, lw=0.6, label="unfolded set")
        ax.scatter(cen[isf, 0], cen[isf, 1], s=9, color="#C9692A", lw=0, label="folded set")
        ax.set_title(f"{label}: MD free energy", loc="left", fontsize=10, color=INK)
        if c == 0:
            ax.legend(frameon=False, fontsize=7.5, loc="best", title="microstate centres", title_fontsize=7.5)
        fig.colorbar(im, ax=ax, label="kT", shrink=0.85)

        ax = axes[1, c]
        sums, _, _ = np.histogram2d(y[:, 0], y[:, 1], bins=edges, weights=rmsd)
        cnt, _, _ = np.histogram2d(y[:, 0], y[:, 1], bins=edges)
        with np.errstate(invalid="ignore"):
            mr = (sums / cnt).T
        im = ax.imshow(mr, origin="lower", extent=ext, aspect="auto", cmap="Greens_r",
                       vmin=0, vmax=np.nanpercentile(mr, 98))
        ax.set_title(f"{label}: MD mean Cα-RMSD", loc="left", fontsize=10, color=INK)
        fig.colorbar(im, ax=ax, label="Å to native", shrink=0.85)

        for r, (tag, name) in enumerate(SETS, start=2):
            ax = axes[r, c]
            im = ax.imshow(np.clip(free_energy(m[tag], edges), 0, fmax), origin="lower", extent=ext,
                           aspect="auto", cmap="Blues_r", vmin=0, vmax=fmax)
            ax.contour(xc, yc, np.where(np.isfinite(f_md), f_md, fmax + 1), levels=[1, 3, 5, 7],
                       colors=INK, linewidths=0.6, alpha=0.7)
            ax.set_title(f"{label}: {name}", loc="left", fontsize=10, color=INK)
            ax.text(0.02, 0.02, f"{len(m[tag]):,} frames; lines: MD 1/3/5/7 kT", transform=ax.transAxes,
                    fontsize=7.5, color=MUTED)
            fig.colorbar(im, ax=ax, label="kT", shrink=0.85)
        for r in range(4):
            axes[r, c].set_xlabel("IC1")
            axes[r, c].set_ylabel("IC2")
    fig.tight_layout()
    out = Path("docs/figures/tica_fast_folders.png")
    fig.savefig(out, dpi=150)
    print(out)


def plot_zs() -> None:
    import json

    import matplotlib.pyplot as plt

    INK, MUTED = "#1F1F1E", "#6B6A66"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
    nr = 1 + len(ZS_SETS)
    fig, axes = plt.subplots(nr, 3, figsize=(12, 3.65 * nr), facecolor="white")
    fmax, cut = 8.0, 7.0
    rng = np.random.default_rng(0)
    report = {}
    for c, (s, label) in enumerate(SYSTEMS):
        d = Path("runs/msm") / s
        y = np.load(d / "tics.npy")
        folded = np.load(d / "folded_set.npy")
        m = np.load(d / "tica_zs.npz")
        allpts = np.concatenate([y] + [m[f"{k}_y"] for k, *_ in ZS_SETS])
        lo, hi = np.percentile(allpts, 0.05, axis=0), np.percentile(allpts, 99.95, axis=0)
        pad = 0.05 * (hi - lo)
        edges = [np.linspace(lo[i] - pad[i], hi[i] + pad[i], 81) for i in range(2)]
        ext = [edges[0][0], edges[0][-1], edges[1][0], edges[1][-1]]
        xc = 0.5 * (edges[0][1:] + edges[0][:-1])
        yc = 0.5 * (edges[1][1:] + edges[1][:-1])
        f_md = free_energy(y, edges)
        outside = ~(np.isfinite(f_md) & (f_md <= cut))  # [y, x]

        ax = axes[0, c]
        im = ax.imshow(np.clip(f_md, 0, fmax), origin="lower", extent=ext, aspect="auto", cmap="Blues_r",
                       vmin=0, vmax=fmax)
        cen = m["centers"]
        isf = np.isin(np.arange(len(cen)), folded)
        ax.scatter(cen[~isf, 0], cen[~isf, 1], s=9, facecolors="none", edgecolors=INK, lw=0.6, label="unfolded set")
        ax.scatter(cen[isf, 0], cen[isf, 1], s=9, color="#C9692A", lw=0, label="folded set")
        ax.set_title(f"{label}: MD free energy", loc="left", fontsize=10, color=INK)
        if c == 0:
            ax.legend(frameon=False, fontsize=7.5, loc="best", title="microstate centres", title_fontsize=7.5)
        fig.colorbar(im, ax=ax, label="kT", shrink=0.85)

        def per_start(yy, st):
            ix = np.clip(np.digitize(yy[:, 0], edges[0]) - 1, 0, 79)
            iy = np.clip(np.digitize(yy[:, 1], edges[1]) - 1, 0, 79)
            out_f = outside[iy, ix]
            return np.array([out_f[st == i].mean() for i in np.unique(st)])

        # MD's own window after each start: frame j of a rollout is start + 10 (j+1) ns; tics are at 1 ns
        md_starts = json.loads(next(Path(f"runs/zs_msr/{s}").glob("seed0/summary.json")).read_text())["starts"]
        md_y = np.concatenate([y[a // 5 + 10: a // 5 + 1001: 10] for a in md_starts])
        md_st = np.repeat(np.arange(len(md_starts)), 100)
        per = {"md": per_start(md_y, md_st)}
        for key, *_ in ZS_SETS:
            per[key] = per_start(m[f"{key}_y"], m[f"{key}_start"])
        n = len(per["md"])
        idx = rng.integers(0, n, (2000, n))

        def summ(v):
            b = v[idx].mean(1)
            return {"mean": float(v.mean()), "ci": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]}

        report[s] = {k: {"frac_outside_7kT": summ(v), "n_starts": n} for k, v in per.items()}
        for key in ("zs", "atlas"):
            report[s][f"{key}_minus_spec"] = summ(per[key] - per["spec"])
            report[s][f"{key}_minus_md"] = summ(per[key] - per["md"])
        report[s]["atlas_minus_zs"] = summ(per["atlas"] - per["zs"])
        for r, (key, _, _, name) in enumerate(ZS_SETS, start=1):
            yy, st = m[f"{key}_y"], m[f"{key}_start"]
            starts = np.unique(st)
            ax = axes[r, c]
            im = ax.imshow(np.clip(free_energy(yy, edges), 0, fmax), origin="lower", extent=ext,
                           aspect="auto", cmap="Blues_r", vmin=0, vmax=fmax)
            ax.contour(xc, yc, np.where(np.isfinite(f_md), f_md, fmax + 1), levels=[1, 3, 5, 7],
                       colors=INK, linewidths=0.6, alpha=0.7)
            ax.set_title(f"{label}: {name}", loc="left", fontsize=10, color=INK)
            q, qm = report[s][key]["frac_outside_7kT"], report[s]["md"]["frac_outside_7kT"]
            ax.text(0.02, 0.02, f"{len(yy):,} frames, {len(starts)} starts; lines: MD 1/3/5/7 kT\n"
                    f"outside MD 7 kT: {100 * q['mean']:.1f}% [{100 * q['ci'][0]:.1f}, {100 * q['ci'][1]:.1f}]"
                    f"  (MD windows {100 * qm['mean']:.1f}%)",
                    transform=ax.transAxes, fontsize=7.5, color=INK,
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.85))
            fig.colorbar(im, ax=ax, label="kT", shrink=0.85)
        for r in range(nr):
            axes[r, c].set_xlabel("IC1")
            axes[r, c].set_ylabel("IC2")
    fig.tight_layout()
    out = Path("docs/figures/tica_fast_folders_zero_shot.png")
    fig.savefig(out, dpi=150)
    Path("runs/zs_msr/tica_coverage.json").write_text(json.dumps(report, indent=1))
    print(out)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    {"project": project, "plot": plot, "project_zs": project_zs, "plot_zs": plot_zs}[sys.argv[1]]()
