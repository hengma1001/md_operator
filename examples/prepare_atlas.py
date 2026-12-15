"""Convert the ATLAS MD dataset into per-run heavy-atom ``.npy`` files plus a manifest.

    python examples/prepare_atlas.py /nfs/.../dataset/atlas_md --out data/atlas --workers 32

The input is one directory per chain (``16pk_A/``) holding ``topology.pdb``,
``dataset.json`` and ``trajs/run00{1,2,3}_protein.xtc``: 3 x 100 ns at 300 K,
CHARMM36m, one frame per 0.2 ns. Each run becomes ``<out>/<chain>_r<k>.npy``,
``[T, A, 3]`` float32 Angstrom in the heavy-atom order of ``from_pdb``, so the
CLI's ``atlas:`` block can memory-map it.

``manifest.json`` records, per chain, the residue and heavy-atom counts and the
superposed heavy-atom RMS displacement at lags of 1, 5, 25 and 100 frames
(0.2-20 ns), pooled over runs. ``sigma_data`` for the displacement target is
set from those, not guessed.

The 82-chain ATLAS test split is not in this directory and is not touched here.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

LAGS = (1, 5, 25, 100)


def _kabsch_rmsd(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per-pair RMSD of ``b`` onto ``a`` after optimal superposition; [N, A, 3] each."""
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    h = np.einsum("nai,naj->nij", b, a)
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(np.einsum("nij,njk->nik", u, vt)))
    u[:, :, -1] *= d[:, None]
    rot = np.einsum("nij,njk->nik", u, vt)
    b_rot = np.einsum("nai,nij->naj", b, rot)
    return np.sqrt(((b_rot - a) ** 2).sum(-1).mean(-1))


def _one(job: tuple[str, str, bool]) -> dict:
    chain_dir, out, resume = Path(job[0]), Path(job[1]), (job[2] if len(job) > 2 else False)
    import mdtraj as md

    from md_operator.data.features import from_pdb

    meta = json.loads((chain_dir / "dataset.json").read_text())
    top = chain_dir / "topology.pdb"
    system, _ = from_pdb(top)
    heavy = md.load(str(top)).topology.select("not element H")
    runs, disp = [], {lag: [] for lag in LAGS}
    for k, xtc in enumerate(sorted((chain_dir / "trajs").glob("*.xtc")), start=1):
        path = out / f"{chain_dir.name}_r{k}.npy"
        if resume and path.exists():
            xyz = np.load(path, mmap_mode="r")
        else:
            traj = md.load(str(xtc), top=str(top))
            xyz = (traj.xyz[:, heavy] if traj.n_atoms != len(heavy) else traj.xyz) * 10.0
        if xyz.shape[1] != system.num_atoms:
            raise ValueError(f"{xtc}: {xyz.shape[1]} atoms, topology heavy atoms {system.num_atoms}")
        if not path.exists():
            np.save(path, xyz.astype(np.float32))
        runs.append({"path": str(path), "n_frames": int(xyz.shape[0])})
        for lag in LAGS:
            starts = np.arange(0, xyz.shape[0] - lag, max(1, (xyz.shape[0] - lag) // 50))
            disp[lag].append(_kabsch_rmsd(np.asarray(xyz[starts]), np.asarray(xyz[starts + lag])))
    return {
        "name": chain_dir.name,
        "topology": str(top),
        "n_residues": len(meta["sequence"]),
        "n_atoms": int(system.num_atoms),
        "temperature_k": float(meta["temperature"]),
        "frame_interval_ps": 1000.0 * float(meta["save_traj_ns"]),
        "runs": runs,
        "rms_displacement_A": {str(lag): float(np.sqrt(np.mean(np.concatenate(v) ** 2))) for lag, v in disp.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("atlas_dir")
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--limit", type=int, default=None, help="first N chains only (smoke test)")
    parser.add_argument("--resume", action="store_true",
                        help="reuse .npy files that already exist; converts only chains not yet written")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    chains = sorted(p for p in Path(args.atlas_dir).iterdir() if (p / "dataset.json").exists())[: args.limit]
    entries, failed = [], []
    with ProcessPoolExecutor(args.workers) as pool:
        futures = {pool.submit(_one, (str(c), str(out), args.resume)): c.name for c in chains}
        for i, (fut, name) in enumerate(futures.items(), start=1):
            try:
                entries.append(fut.result())
            except Exception as exc:  # noqa: BLE001 - record and carry on; reported below
                failed.append({"name": name, "error": repr(exc)})
            if i % 100 == 0:
                print(f"{i}/{len(chains)}", flush=True)
    entries.sort(key=lambda e: e["name"])
    (out / "manifest.json").write_text(json.dumps({"chains": entries, "failed": failed}, indent=1))
    pooled = {lag: np.sqrt(np.mean([e["rms_displacement_A"][str(lag)] ** 2 for e in entries])) for lag in LAGS}
    print(f"{len(entries)} chains written, {len(failed)} failed")
    print("pooled RMS displacement (A) by lag in frames:", {k: round(float(v), 2) for k, v in pooled.items()})


if __name__ == "__main__":
    main()
