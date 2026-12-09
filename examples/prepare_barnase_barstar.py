"""Prepare the barnase-barstar association trajectories (Plattner et al. 2017).

    python examples/prepare_barnase_barstar.py \\
        /homes/heng.ma/Research/FoldingTraj/barnase_barstar/amber-adaptive \\
        --out data/barnase_barstar

The source is 1,553 adaptive-sampling runs of 200 ns, one frame per ns, with
both proteins in one PDB chain (barnase 1-110, barstar 111-199) and with
coordinates wrapped into the periodic box. Each protein is whole in every
frame, but barstar can sit in any periodic image relative to barnase.

This writes, under ``--out``:

* ``topology_heavy.pdb``: heavy atoms only, split into two chains (A barnase,
  B barstar). As one chain, mdtraj would infer a peptide bond from barnase's
  C-terminus to barstar's N-terminus, and the model would see one protein.
* ``coords.npy``: ``[frames, atoms, 3]`` float32, Angstrom, all runs end to
  end (``offsets`` in the manifest; a few runs are shorter than 201 frames). Barstar is
  shifted by whole box vectors to the image whose centre of mass is nearest
  barnase's. The model works in open space, so this is the only image it can
  be compared with.
* ``frames.npz``: per frame (flat, same order), the centre-of-mass distance (Angstrom) and
  ``fnat``, the fraction of the crystal's interface residue contacts that are
  formed. Crystal contacts are barnase-barstar residue pairs with a heavy-atom
  distance < 4.5 A in 1BRS chains B and E; a contact is formed at < 6 A.
* ``manifest.json``: run names, box sizes, and the definitions above.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

N_BARNASE = 110
NATIVE_CUTOFF_A = 4.5
FORMED_CUTOFF_A = 6.0
NATIVE_PDB = "data/natives/1BRS.pdb"
NATIVE_CHAINS = ("B", "E")  # a bound pair; barnase B is complete, barstar E lacks residue 1


def two_chain_topology(pdb: str):
    """Heavy-atom mdtraj topology with barnase and barstar as separate chains, and its atom indices."""
    import mdtraj as md

    ref = md.load(pdb)
    src = ref.topology
    heavy = src.select("not element H")
    top = md.Topology()
    chains = [top.add_chain(), top.add_chain()]
    keep = set(heavy.tolist())
    for res in src.residues:
        ch = chains[0] if res.index < N_BARNASE else chains[1]
        new = top.add_residue(res.name, ch, resSeq=res.resSeq if res.index < N_BARNASE else res.resSeq - N_BARNASE)
        for a in res.atoms:
            if a.index in keep:
                top.add_atom(a.name, a.element, new)
    top.create_standard_bonds()
    return top, heavy, ref.xyz[0][heavy] * 10.0


def residue_groups(top) -> list[np.ndarray]:
    return [np.array([a.index for a in r.atoms]) for r in top.residues]


def native_contacts(top) -> np.ndarray:
    """[(barnase residue index, barstar residue index)] in contact in the crystal, by residue number."""
    import mdtraj as md

    x = md.load(NATIVE_PDB)
    t = x.topology
    xyz = x.xyz[0] * 10.0
    res = {}
    for cid in NATIVE_CHAINS:
        res[cid] = {r.resSeq: np.array([a.index for a in r.atoms if a.element.symbol != "H"])
                    for c in t.chains if c.chain_id == cid for r in c.residues if r.is_protein}
    sim = list(top.residues)
    by_num = [{r.resSeq: r.index for r in sim if r.chain.index == k} for k in (0, 1)]
    pairs = []
    for i, ai in res[NATIVE_CHAINS[0]].items():
        for j, aj in res[NATIVE_CHAINS[1]].items():
            d = np.linalg.norm(xyz[ai][:, None] - xyz[aj][None], axis=-1).min()
            if d < NATIVE_CUTOFF_A and i in by_num[0] and j in by_num[1]:
                pairs.append((by_num[0][i], by_num[1][j]))
    return np.array(pairs)


def frame_features(xyz: np.ndarray, groups: list[np.ndarray], contacts: np.ndarray, n_a: int) -> tuple:
    """COM distance [T] and fnat [T] for heavy-atom frames [T, A, 3] (already imaged)."""
    com_a = xyz[:, :n_a].mean(1)
    com_b = xyz[:, n_a:].mean(1)
    dist = np.linalg.norm(com_b - com_a, axis=-1)
    formed = np.zeros((len(xyz), len(contacts)), dtype=bool)
    for k, (i, j) in enumerate(contacts):
        d = np.linalg.norm(xyz[:, groups[i]][:, :, None] - xyz[:, groups[j]][:, None], axis=-1)
        formed[:, k] = d.min((1, 2)) < FORMED_CUTOFF_A
    return dist, formed.mean(1)


def _load(args):
    path, pdb, heavy, n_a, groups, contacts = args
    import mdtraj as md

    t = md.load(path, top=pdb, atom_indices=heavy)
    xyz = t.xyz * 10.0
    box = t.unitcell_lengths * 10.0  # orthorhombic
    shift = xyz[:, :n_a].mean(1) - xyz[:, n_a:].mean(1)
    xyz[:, n_a:] += (np.round(shift / box) * box)[:, None]
    dist, fnat = frame_features(xyz, groups, contacts, n_a)
    return Path(path).name, xyz.astype(np.float32), dist, fnat, box[0].tolist()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("src")
    p.add_argument("--out", default="data/barnase_barstar")
    p.add_argument("--workers", type=int, default=16)
    args = p.parse_args()

    src = Path(args.src)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pdb = str(src / "protein-ref.pdb")
    top, heavy, ref_xyz = two_chain_topology(pdb)
    n_a = sum(1 for a in top.atoms if a.residue.chain.index == 0)
    groups = residue_groups(top)
    contacts = native_contacts(top)
    print(f"{top.n_atoms} heavy atoms ({n_a} barnase), {len(contacts)} crystal interface contacts")

    import mdtraj as md

    md.Trajectory(ref_xyz[None] / 10.0, top).save_pdb(str(out / "topology_heavy.pdb"))
    runs = sorted(str(f) for f in src.glob("*.xtc"))
    names, xyzs, dists, fnats, boxes = [], [], [], [], []
    jobs = [(r, pdb, heavy, n_a, groups, contacts) for r in runs]
    with ProcessPoolExecutor(args.workers) as ex:
        for k, (name, xyz, dist, fnat, box) in enumerate(ex.map(_load, jobs, chunksize=4)):
            names.append(name); xyzs.append(xyz); dists.append(dist); fnats.append(fnat); boxes.append(box)
            if (k + 1) % 200 == 0:
                print(f"{k + 1}/{len(runs)}", flush=True)
    lengths = np.array([len(x) for x in xyzs])
    offsets = np.concatenate([[0], np.cumsum(lengths)[:-1]])
    np.save(out / "coords.npy", np.concatenate(xyzs))
    np.savez(out / "frames.npz", com_dist_A=np.concatenate(dists), fnat=np.concatenate(fnats),
             run=np.repeat(np.arange(len(runs)), lengths), frame=np.concatenate([np.arange(n) for n in lengths]))
    (out / "manifest.json").write_text(json.dumps({
        "source": str(src), "runs": names, "lengths": lengths.tolist(), "offsets": offsets.tolist(), "boxes_A": boxes, "frame_interval_ps": 1000.0,
        "n_barnase_atoms": n_a, "native_pdb": NATIVE_PDB, "native_chains": NATIVE_CHAINS,
        "native_cutoff_A": NATIVE_CUTOFF_A, "formed_cutoff_A": FORMED_CUTOFF_A,
        "contacts": contacts.tolist(),
    }, indent=1))
    print("done")


if __name__ == "__main__":
    main()
