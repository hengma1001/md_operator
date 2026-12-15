"""Convert any BioEmu-layout MD release into per-run heavy-atom ``.npy`` files plus a manifest.

    python examples/prepare_bioemu.py /nfs/.../dataset/bioemu_cath/ONE_cath1 --out data/one_cath1 --workers 48
    python examples/prepare_bioemu.py /nfs/.../dataset/bioemu_megasim/MSR_megasim_merge --out data/megasim --workers 48

The layout is one directory per system holding ``dataset.json``,
``topology.pdb`` and ``trajs/*.xtc``. This is the same input and the same
output as ``prepare_msr_cath2.py``, generalized on the three things that differ
between releases:

* **Frame interval** comes from ``save_traj_ns`` instead of being fixed at
  10 ns, and the irregular-gap check uses that value.
* **Run file names** differ per release (``run001_protein.cmprsd.xtc``,
  ``1b43A02_0.cmprsd.xtc``, ``aggr_trj_reseed_run0.cmprsd.xtc``,
  ``trj_mutant_folded.xtc``). Output names are ``<system>_r<k>.npy`` by run
  index, so no two runs of a system can collide -- the MSR script's
  ``xtc.name.split('_')[0]`` would map every ONE_cath1 run of a system onto one
  path.
* **Temperature** is read per system (295 K for megasim, 300 K elsewhere) and
  recorded, so a temperature-conditioned model sees the real value.

Already-prepared releases are not re-converted: ``data/msr_cath2`` was written
by ``prepare_msr_cath2.py`` and its manifest is in this same format.

``--resume`` skips systems whose ``.npy`` files all exist, so an interrupted
conversion continues. ``manifest.json`` records per system the residue and
heavy-atom counts, the superposed heavy-atom RMS displacement at each lag in
``--lags``, and any dropped run with its reason.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from prepare_atlas import _kabsch_rmsd


def _one(job: tuple[str, str, int, tuple[int, ...], bool]) -> dict:
    sys_dir, out, min_frames, lags, resume = Path(job[0]), Path(job[1]), job[2], job[3], job[4]
    import mdtraj as md

    from md_operator.data.features import from_pdb

    meta = json.loads((sys_dir / "dataset.json").read_text())
    frame_ps = float(meta["save_traj_ns"]) * 1000.0
    top = sys_dir / "topology.pdb"
    system, _ = from_pdb(top)
    mtop = md.load_topology(str(top))
    heavy = mtop.select("not element H")
    runs, dropped, disp = [], [], {lag: [] for lag in lags}
    for k, xtc in enumerate(sorted((sys_dir / "trajs").glob("*.xtc")), start=1):
        path = out / f"{sys_dir.name}_r{k}.npy"
        resets, stamp_unit = None, None
        if resume and path.exists():
            xyz = np.load(path, mmap_mode="r")
        else:
            traj = md.load(str(xtc), top=mtop, atom_indices=heavy)
            xyz = traj.xyz * 10.0
            if xyz.shape[1] != system.num_atoms:
                raise ValueError(f"{xtc}: {xyz.shape[1]} atoms, topology heavy atoms {system.num_atoms}")
            # Frame order, not time stamps: BioEmu runs restart their clock mid-file
            # (36% of MSR_cath2 runs) while the coordinates stay continuous. A
            # positive gap that is not the usual one means spliced segments,
            # which would put a real discontinuity inside a training window.
            #
            # The usual gap is read off the file rather than assumed: every
            # release says save_traj_ns 10, but the megasim mutants write their
            # stamps in nanoseconds (gap 10) where the others use picoseconds
            # (gap 10000). Comparing against frame_ps would drop all 21,458 of
            # them as irregular. The physical interval still comes from
            # save_traj_ns; only the stamp unit is in question, so it is
            # recorded per run instead of being silently absorbed.
            dt = np.round(np.diff(traj.time), 1)
            pos = dt[dt > 0]
            step = float(np.median(pos)) if len(pos) else frame_ps
            if len(pos) and (pos != step).any():
                dropped.append({"file": xtc.name, "reason": f"irregular gap {sorted(set(pos.tolist()))[:6]}"})
                continue
            if step not in (frame_ps, frame_ps / 1000.0):
                dropped.append({"file": xtc.name,
                                "reason": f"stamp step {step} is neither {frame_ps} ps nor {frame_ps / 1000.0} ns"})
                continue
            stamp_unit = "ps" if step == frame_ps else "ns"
            resets = int((dt <= 0).sum())
            if xyz.shape[0] >= min_frames:
                np.save(path, xyz.astype(np.float32))
        if xyz.shape[0] < min_frames:
            dropped.append({"file": xtc.name, "reason": f"{xyz.shape[0]} frames"})
            continue
        runs.append({"path": str(path), "n_frames": int(xyz.shape[0]),
                     **({"time_resets": resets, "stamp_unit": stamp_unit} if resets is not None else {})})
        for lag in lags:
            if xyz.shape[0] <= lag:
                continue
            starts = np.arange(0, xyz.shape[0] - lag, max(1, (xyz.shape[0] - lag) // 10))
            disp[lag].append(_kabsch_rmsd(np.asarray(xyz[starts]), np.asarray(xyz[starts + lag])))
    if not runs:
        raise ValueError("no usable runs")
    return {
        "name": sys_dir.name,
        "topology": str(top),
        "n_residues": int(mtop.n_residues),
        "n_atoms": int(system.num_atoms),
        "temperature_k": float(meta["temperature_K"]),
        "frame_interval_ps": frame_ps,
        "force_field": meta.get("force_field"),
        "runs": runs,
        "dropped_runs": dropped,
        "rms_displacement_A": {str(lag): (float(np.sqrt(np.mean(np.concatenate(v) ** 2))) if v else None)
                               for lag, v in disp.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("src_dir", help="directory of system directories (each with dataset.json)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--min-frames", type=int, default=11,
                        help="drop runs shorter than this; must exceed history_len * lag_frames_max")
    parser.add_argument("--lags", type=int, nargs="+", default=[1, 2, 5, 10, 25],
                        help="lags in frames at which to measure RMS displacement")
    parser.add_argument("--limit", type=int, default=None, help="first N systems only (smoke test)")
    parser.add_argument("--resume", action="store_true", help="reuse .npy files that already exist")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    doms = sorted(p for p in Path(args.src_dir).iterdir() if (p / "dataset.json").exists())[: args.limit]
    print(f"{len(doms)} systems in {args.src_dir}", flush=True)
    entries, failed = [], []
    lags = tuple(args.lags)
    with ProcessPoolExecutor(args.workers) as pool:
        futures = {pool.submit(_one, (str(d), str(out), args.min_frames, lags, args.resume)): d.name for d in doms}
        for i, (fut, name) in enumerate(futures.items(), start=1):
            try:
                entries.append(fut.result())
            except Exception as exc:  # noqa: BLE001 - record and carry on; reported below
                failed.append({"name": name, "error": repr(exc)})
            if i % 200 == 0:
                print(f"{i}/{len(doms)}", flush=True)
    entries.sort(key=lambda e: e["name"])
    (out / "manifest.json").write_text(json.dumps({"chains": entries, "failed": failed}, indent=1))
    pooled = {lag: np.sqrt(np.mean([e["rms_displacement_A"][str(lag)] ** 2 for e in entries
                                    if e["rms_displacement_A"][str(lag)] is not None])) for lag in lags}
    n_runs = sum(len(e["runs"]) for e in entries)
    n_drop = sum(len(e["dropped_runs"]) for e in entries)
    n_frames = sum(r["n_frames"] for e in entries for r in e["runs"])
    fi = {e["frame_interval_ps"] for e in entries}
    print(f"{len(entries)} systems, {n_runs} runs, {n_frames} frames written; "
          f"{n_drop} runs dropped; {len(failed)} systems failed")
    print(f"frame interval(s) ps: {sorted(fi)}; temperatures: {sorted({e['temperature_k'] for e in entries})}")
    print("pooled RMS displacement (A) by lag in frames:", {k: round(float(v), 2) for k, v in pooled.items()})


if __name__ == "__main__":
    main()
