"""Convert BioEmu's MSR_cath2 MD set into per-run heavy-atom ``.npy`` files plus a manifest.

    python examples/prepare_msr_cath2.py /nfs/.../dataset/bioemu_cath/MSR_cath2 --out data/msr_cath2 --workers 48

Same on-disk layout as ATLAS (``topology.pdb``, ``dataset.json``,
``trajs/run###_protein.cmprsd.xtc``), and the same output, so the CLI's
``atlas:`` block reads it unchanged (``examples/prepare_atlas.py``). What
differs, from a survey of all 40,984 runs (2026-12-11):

* 1,043 domains, 51-199 residues, amber ff99sb-ildn, 300 K, **one frame per
  10 ns**, about 40 runs x 101 frames (1 us) each.
* **Time stamps reset** inside 36% of runs (the counter restarts on a restart).
  The coordinates are continuous across a reset: the reset step is the size of
  an ordinary 10 ns step (median ratio 0.98), well below a 300 ns gap (0.65).
  So frames are kept **in file order** and ``time`` is ignored, except that a
  run with a positive gap other than 10 ns (18 runs: spliced segments) is
  dropped.
* Three domains have no runs; runs shorter than ``--min-frames`` are dropped
  (two one-frame runs).

``manifest.json`` records, per domain, residue and heavy-atom counts, the
superposed heavy-atom RMS displacement at lags of 1, 2, 5, 10 and 25 frames
(10-250 ns) pooled over runs, and the dropped runs with the reason.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from prepare_atlas import _kabsch_rmsd

LAGS = (1, 2, 5, 10, 25)
FRAME_PS = 10_000.0


def _one(job: tuple[str, str, int]) -> dict:
    sys_dir, out, min_frames = Path(job[0]), Path(job[1]), job[2]
    import mdtraj as md

    from md_operator.data.features import from_pdb

    meta = json.loads((sys_dir / "dataset.json").read_text())
    if float(meta["save_traj_ns"]) * 1000.0 != FRAME_PS:
        raise ValueError(f"save_traj_ns {meta['save_traj_ns']}, expected 10")
    top = sys_dir / "topology.pdb"
    system, _ = from_pdb(top)
    mtop = md.load_topology(str(top))
    heavy = mtop.select("not element H")
    runs, dropped, disp = [], [], {lag: [] for lag in LAGS}
    for xtc in sorted((sys_dir / "trajs").glob("*.xtc")):
        traj = md.load(str(xtc), top=mtop, atom_indices=heavy)
        xyz = traj.xyz * 10.0
        if xyz.shape[1] != system.num_atoms:
            raise ValueError(f"{xtc}: {xyz.shape[1]} atoms, topology heavy atoms {system.num_atoms}")
        dt = np.round(np.diff(traj.time), 1)
        if xyz.shape[0] < min_frames:
            dropped.append({"file": xtc.name, "reason": f"{xyz.shape[0]} frames"})
            continue
        if ((dt > 0) & (dt != FRAME_PS)).any():
            dropped.append({"file": xtc.name, "reason": f"irregular gap {sorted(set(dt[dt > 0].tolist()))}"})
            continue
        path = out / f"{sys_dir.name}_{xtc.name.split('_')[0]}.npy"
        np.save(path, xyz.astype(np.float32))
        runs.append({"path": str(path), "n_frames": int(xyz.shape[0]), "time_resets": int((dt <= 0).sum())})
        for lag in LAGS:
            starts = np.arange(0, xyz.shape[0] - lag, max(1, (xyz.shape[0] - lag) // 10))
            disp[lag].append(_kabsch_rmsd(xyz[starts], xyz[starts + lag]))
    if not runs:
        raise ValueError("no usable runs")
    return {
        "name": sys_dir.name,
        "topology": str(top),
        "n_residues": int(mtop.n_residues),
        "n_atoms": int(system.num_atoms),
        "temperature_k": float(meta["temperature_K"]),
        "frame_interval_ps": FRAME_PS,
        "force_field": meta.get("force_field"),
        "runs": runs,
        "dropped_runs": dropped,
        "rms_displacement_A": {str(lag): float(np.sqrt(np.mean(np.concatenate(v) ** 2))) for lag, v in disp.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("msr_dir")
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--min-frames", type=int, default=51, help="2 x lag_frames_max + 1 at lag 25")
    parser.add_argument("--limit", type=int, default=None, help="first N domains only (smoke test)")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    doms = sorted(p for p in Path(args.msr_dir).iterdir() if (p / "dataset.json").exists())[: args.limit]
    entries, failed = [], []
    with ProcessPoolExecutor(args.workers) as pool:
        futures = {pool.submit(_one, (str(d), str(out), args.min_frames)): d.name for d in doms}
        for i, (fut, name) in enumerate(futures.items(), start=1):
            try:
                entries.append(fut.result())
            except Exception as exc:  # noqa: BLE001 - record and carry on; reported below
                failed.append({"name": name, "error": repr(exc)})
            if i % 100 == 0:
                print(f"{i}/{len(doms)}", flush=True)
    entries.sort(key=lambda e: e["name"])
    (out / "manifest.json").write_text(json.dumps({"chains": entries, "failed": failed}, indent=1))
    pooled = {lag: np.sqrt(np.mean([e["rms_displacement_A"][str(lag)] ** 2 for e in entries])) for lag in LAGS}
    n_runs = sum(len(e["runs"]) for e in entries)
    n_drop = sum(len(e["dropped_runs"]) for e in entries)
    print(f"{len(entries)} domains, {n_runs} runs written; {n_drop} runs dropped; {len(failed)} domains failed")
    print("pooled RMS displacement (A) by lag in frames:", {k: round(float(v), 2) for k, v in pooled.items()})


if __name__ == "__main__":
    main()
