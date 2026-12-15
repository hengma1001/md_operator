"""Index mdCATH into the manifest format, without converting a single coordinate.

    python examples/prepare_mdcath.py /nfs/.../dataset/mdcath --out data/mdcath --workers 32

mdCATH ships one HDF5 per CATH domain holding five temperatures x five replicas
of ~450 ns at one frame per nanosecond, all-atom with hydrogens. Converting that
to ``.npy`` the way ATLAS and the BioEmu sets are converted would cost roughly
900 GB, and this filesystem has about 2 TB free. It is also unnecessary: the
frames can be read lazily from HDF5 at training time.

So this script writes only what the loader cannot derive cheaply:

* ``<out>/top/<domain>.pdb`` -- the **heavy-atom** topology, sliced out of the
  ``pdbProteinAtoms`` blob stored in the file. The blob's atom order matches the
  ``coords`` axis exactly, so ``element != 'H'`` is both the heavy-atom
  selection of the PDB and the column selection of ``coords`` (checked per
  domain, and the run is dropped if they disagree).
* ``<out>/heavy_indices.npz`` -- one int32 array per domain, those column
  indices, so training does not reopen 5,000 files to re-derive them.
* ``<out>/manifest.json`` -- the same shape the ``atlas:`` block already reads,
  except that a run points at ``(h5, domain, temperature_k, replica)`` instead
  of a ``.npy`` path, and carries its own ``temperature_k``. One entry per
  domain, so a split by name keeps all five temperatures of a domain on the
  same side.

``--disp-sample N`` measures the superposed heavy-atom RMS displacement on N
randomly chosen domains only (default 300). It is used to set ``sigma_data``,
which needs a pooled number, not a per-domain one, and reading frames for all
5,398 domains would dominate the run time. It is reported per temperature,
because on mdCATH temperature moves the step size more than lag does.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from prepare_atlas import _kabsch_rmsd

LAGS = (1, 5, 25, 100)
TEMPERATURES = (320, 348, 379, 413, 450)


def _one(job: tuple[str, str, bool]) -> dict:
    h5_path, out, measure = Path(job[0]), Path(job[1]), job[2]
    import h5py
    import mdtraj as md

    from md_operator.data.features import from_pdb

    domain = h5_path.stem.replace("mdcath_dataset_", "")
    top_path = out / "top" / f"{domain}.pdb"
    with h5py.File(h5_path, "r") as f:
        g = f[domain]
        element = np.array([e.decode() if isinstance(e, bytes) else e for e in g["element"][:]])
        heavy = np.where(element != "H")[0].astype(np.int32)
        if not top_path.exists():
            blob = g["pdbProteinAtoms"][()]
            txt = blob.decode() if isinstance(blob, bytes) else str(blob)
            tmp = top_path.with_suffix(".tmp.pdb")
            tmp.write_text(txt)
            traj = md.load(str(tmp))
            sel = traj.topology.select("not element H")
            if not np.array_equal(sel, heavy):
                tmp.unlink(missing_ok=True)
                raise ValueError(f"{domain}: PDB heavy selection ({len(sel)}) != coords heavy columns ({len(heavy)})")
            traj.atom_slice(sel).save_pdb(str(top_path))
            tmp.unlink(missing_ok=True)
        system, _ = from_pdb(top_path)
        if system.num_atoms != len(heavy):
            raise ValueError(f"{domain}: from_pdb {system.num_atoms} atoms, heavy columns {len(heavy)}")

        runs, disp = [], {t: {lag: [] for lag in LAGS} for t in TEMPERATURES}
        for t in TEMPERATURES:
            if str(t) not in g:
                continue
            for rep in sorted(g[str(t)].keys(), key=int):
                dset = g[str(t)][rep]["coords"]
                if dset.shape[1] != len(element):
                    raise ValueError(f"{domain} {t}/{rep}: {dset.shape[1]} atom columns, element has {len(element)}")
                runs.append({"h5": str(h5_path), "domain": domain, "temperature_k": float(t),
                             "replica": int(rep), "n_frames": int(dset.shape[0])})
                if measure:
                    n = int(dset.shape[0])
                    for lag in LAGS:
                        if n <= lag:
                            continue
                        starts = np.arange(0, n - lag, max(1, (n - lag) // 5))
                        a = dset[starts][:, heavy].astype(np.float32)
                        b = dset[starts + lag][:, heavy].astype(np.float32)
                        disp[t][lag].append(_kabsch_rmsd(a, b))
        n_res = int(g.attrs.get("numResidues", 0))
    if not runs:
        raise ValueError("no replicas")
    return {
        "name": domain,
        "topology": str(top_path),
        "n_residues": n_res or int(system.num_tokens),
        "n_atoms": int(system.num_atoms),
        "frame_interval_ps": 1000.0,
        "force_field": "charmm22star",
        "runs": runs,
        "rms_displacement_A": ({str(t): {str(lag): (float(np.sqrt(np.mean(np.concatenate(v) ** 2))) if v else None)
                                         for lag, v in by_lag.items()}
                                for t, by_lag in disp.items()} if measure else None),
        "_heavy": heavy,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mdcath_dir")
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--disp-sample", type=int, default=300,
                        help="measure RMS displacement on this many random domains (0 = none)")
    parser.add_argument("--limit", type=int, default=None, help="first N domains only (smoke test)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    out = Path(args.out)
    (out / "top").mkdir(parents=True, exist_ok=True)
    files = sorted(Path(args.mdcath_dir).glob("mdcath_dataset_*.h5"))[: args.limit]
    rng = np.random.default_rng(args.seed)
    measured = set(rng.choice(len(files), size=min(args.disp_sample, len(files)), replace=False).tolist())
    print(f"{len(files)} domains; measuring displacement on {len(measured)}", flush=True)

    entries, failed, heavy_map = [], [], {}
    with ProcessPoolExecutor(args.workers) as pool:
        futures = {pool.submit(_one, (str(p), str(out), i in measured)): p.stem for i, p in enumerate(files)}
        for i, (fut, name) in enumerate(futures.items(), start=1):
            try:
                e = fut.result()
                heavy_map[e["name"]] = e.pop("_heavy")
                e.pop("heavy_indices", None)
                entries.append(e)
            except Exception as exc:  # noqa: BLE001 - record and carry on; reported below
                failed.append({"name": name, "error": repr(exc)})
            if i % 200 == 0:
                print(f"{i}/{len(files)}", flush=True)

    entries.sort(key=lambda e: e["name"])
    np.savez_compressed(out / "heavy_indices.npz", **heavy_map)
    (out / "manifest.json").write_text(json.dumps({"chains": entries, "failed": failed}, indent=1))

    n_runs = sum(len(e["runs"]) for e in entries)
    n_frames = sum(r["n_frames"] for e in entries for r in e["runs"])
    print(f"{len(entries)} domains, {n_runs} runs, {n_frames} frames indexed; {len(failed)} failed")
    print(f"simulated time: {n_frames / 1e6:.1f} ms at 1 ns per frame")
    for t in TEMPERATURES:
        vals = {lag: [e["rms_displacement_A"][str(t)][str(lag)] for e in entries
                      if e["rms_displacement_A"] and e["rms_displacement_A"][str(t)][str(lag)] is not None]
                for lag in LAGS}
        if vals[LAGS[0]]:
            print(f"  {t} K RMS displacement (A):",
                  {lag: round(float(np.sqrt(np.mean(np.square(v)))), 2) for lag, v in vals.items() if v})


if __name__ == "__main__":
    main()
