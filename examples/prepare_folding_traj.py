"""Flatten a multi-segment DESRES folding trajectory into one coordinate array.

The D. E. Shaw fast-folding trajectories ship as a directory of DCD segments
plus a PDB. This walks them in order, selects heavy atoms, converts nanometres
to Angstrom, and writes a single ``[T, A, 3]`` float32 ``.npy`` that
:class:`~md_operator.data.trajectory.WindowDataset` can memory-map -- so a
224 microsecond trajectory costs disk rather than RAM.

    python examples/prepare_folding_traj.py \\
        /nfs/.../FoldingTraj/1FME-0/1FME-0-protein \\
        --out data/1FME-0_heavy.npy

Why this is the right data for this package, where mdCATH was not: it is one
system (no transferability demand), at 200 ps resolution rather than 1 ns, and
long enough to contain many reversible folding events -- so the transition
statistics the propagator is asked to learn are actually present.
"""

from __future__ import annotations

import argparse
import glob
import os
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("traj_dir", help="directory holding the .dcd segments and the .pdb")
    parser.add_argument("--pdb", default=None, help="topology; defaults to the single .pdb in traj_dir")
    parser.add_argument("--pattern", default="*.dcd")
    parser.add_argument("--out", required=True)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--all-atoms", action="store_true", help="keep hydrogens (default: heavy atoms only)")
    args = parser.parse_args()

    import mdtraj as md

    def _real(paths):
        # DESRES archives carry macOS AppleDouble siblings (._name), which sort
        # first and are binary; picking one up fails with a UnicodeDecodeError
        # several steps later, where it is not obvious what happened.
        return [p for p in paths if not Path(p).name.startswith("._")]

    traj_dir = Path(args.traj_dir)
    pdb = Path(args.pdb) if args.pdb else Path(_real(sorted(traj_dir.glob("*.pdb")))[0])
    segments = _real(sorted(glob.glob(str(traj_dir / args.pattern))))
    if not segments:
        raise SystemExit(f"no files matching {args.pattern} in {traj_dir}")

    topology = md.load(str(pdb)).topology
    selection = None if args.all_atoms else topology.select("not element H")
    n_atoms = topology.n_atoms if selection is None else len(selection)
    print(f"{pdb.name}: {topology.n_residues} residues, {topology.n_atoms} atoms -> {n_atoms} kept")
    print(f"{len(segments)} segments, stride {args.stride}")

    # one pass to size the output, so the result is a flat memmap rather than a
    # list of arrays held in RAM
    counts = []
    for path in segments:
        with md.formats.DCDTrajectoryFile(path) as fh:
            counts.append(len(fh))
    total = sum((c + args.stride - 1) // args.stride for c in counts)
    print(f"{sum(counts)} frames -> {total} after stride")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.float32, shape=(total, n_atoms, 3))

    written = 0
    carry = 0  # keeps the stride phase continuous across segment boundaries
    for i, path in enumerate(segments):
        chunk = md.load_dcd(path, top=str(pdb), atom_indices=selection)
        xyz = chunk.xyz[carry :: args.stride] * 10.0  # nm -> Angstrom
        out[written : written + len(xyz)] = xyz
        written += len(xyz)
        carry = (carry - len(chunk)) % args.stride
        if (i + 1) % 10 == 0 or i == len(segments) - 1:
            print(f"  [{i + 1}/{len(segments)}] {written}/{total} frames", flush=True)
    out.flush()

    size_gb = os.path.getsize(out_path) / 1e9
    print(f"wrote {out_path}  {out.shape}  {size_gb:.2f} GB")


if __name__ == "__main__":
    main()
