"""Turning a topology into the atom-level features the propagator reads.

The feature layout is ESMFold2's, because the backbone weights are: 389 channels
per atom, laid out as reference position (3), formal charge (1), mask (1),
one-hot atomic number (128) and one-hot PDB atom-name characters (4 x 64). Any
deviation would desynchronize a warm-started ``atom_linear`` from its input.

One choice worth spelling out: ``ref_pos`` holds the reference conformer in
*per-residue local* coordinates (each residue centred on its own centroid), not
lab coordinates. That is what ESMFold2's spatial rotary embedding was trained on
-- it encodes intra-residue geometry while ``ref_space_uid`` separates residues
-- and feeding whole-system coordinates there instead would put the embedding far
outside its trained range. The live simulation frame reaches the network through
the coordinate channels of the atom encoder, which is where it belongs.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from ..system import SystemConditioning

__all__ = [
    "AA_THREE_TO_INDEX",
    "atom_name_char_features",
    "element_one_hot",
    "from_mdtraj_topology",
    "from_pdb",
    "local_reference_conformer",
    "synthetic_system",
]

MAX_ATOMIC_NUMBER = 128
CHAR_VOCAB_SIZE = 64
MAX_CHARS = 4

#: Residue-type ids. 20 canonical amino acids, then common variants, then UNK.
_AA_ORDER = ("ALA CYS ASP GLU PHE GLY HIS ILE LYS LEU MET ASN PRO GLN ARG SER THR VAL TRP TYR").split()
AA_THREE_TO_INDEX: dict[str, int] = {name: i for i, name in enumerate(_AA_ORDER)}
# protonation and naming variants map onto their parent residue
AA_THREE_TO_INDEX.update(
    {"HID": 6, "HIE": 6, "HIP": 6, "HSD": 6, "HSE": 6, "HSP": 6, "CYX": 1, "CYM": 1, "ASH": 2, "GLH": 3, "LYN": 8}
)
UNK_RESTYPE = 20
_NUCLEIC = {"A": 21, "C": 22, "G": 23, "U": 24, "DA": 25, "DC": 26, "DG": 27, "DT": 28}
AA_THREE_TO_INDEX.update(_NUCLEIC)


def restype_index(resname: str) -> int:
    return AA_THREE_TO_INDEX.get(resname.strip().upper(), UNK_RESTYPE)


def element_one_hot(atomic_numbers: np.ndarray) -> Tensor:
    """``[A]`` atomic numbers -> ``[A, 128]`` one-hot, out-of-range clipped to 0."""
    z = np.clip(np.asarray(atomic_numbers, dtype=np.int64), 0, MAX_ATOMIC_NUMBER - 1)
    out = torch.zeros(len(z), MAX_ATOMIC_NUMBER, dtype=torch.float32)
    out[torch.arange(len(z)), torch.from_numpy(z)] = 1.0
    return out


def atom_name_char_features(names: list[str]) -> Tensor:
    """``[A, 4, 64]`` one-hot over the first four characters of each PDB atom name.

    The vocabulary is printable ASCII offset by 32, which is how the reference
    encodes it; names shorter than four characters are padded with the space
    character (index 0), which is also what a PDB record does.
    """
    out = torch.zeros(len(names), MAX_CHARS, CHAR_VOCAB_SIZE, dtype=torch.float32)
    for i, name in enumerate(names):
        padded = f"{name:<{MAX_CHARS}}"[:MAX_CHARS]
        for j, ch in enumerate(padded):
            out[i, j, min(max(ord(ch) - 32, 0), CHAR_VOCAB_SIZE - 1)] = 1.0
    return out


def local_reference_conformer(xyz: np.ndarray, residue_index: np.ndarray) -> Tensor:
    """Centre each residue's atoms on that residue's centroid.

    ``xyz`` is ``[A, 3]`` in Angstrom. The result is the per-residue local frame
    that ``ref_pos`` is supposed to hold.
    """
    xyz = np.asarray(xyz, dtype=np.float32)
    residue_index = np.asarray(residue_index, dtype=np.int64)
    n_res = int(residue_index.max()) + 1
    sums = np.zeros((n_res, 3), dtype=np.float64)
    counts = np.zeros(n_res, dtype=np.float64)
    np.add.at(sums, residue_index, xyz)
    np.add.at(counts, residue_index, 1.0)
    centroids = sums / np.maximum(counts, 1.0)[:, None]
    return torch.from_numpy((xyz - centroids[residue_index]).astype(np.float32))


#: SG-SG distance below which two cysteines are taken to be disulfide-bonded.
#: The covalent bond is ~2.04 A; non-bonded SG-SG contacts sit above 3.4 A.
DISULFIDE_MAX_A = 2.5


def _disulfides(atoms, ref_xyz: np.ndarray, existing: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """CYS SG-SG pairs within ``DISULFIDE_MAX_A`` in the reference, not already bonded.

    PDBs without CONECT/SSBOND records (ATLAS's topologies) give mdtraj no
    disulfide bonds. Left out, every disulfide reads as a 2.0 A non-bonded
    clash: 23% of ATLAS MD frames would fail a 2.3 A clash threshold on that
    alone, and a clash penalty or guidance would pull bonded sulfurs apart.
    """
    sg = [i for i, a in enumerate(atoms) if a.name == "SG" and a.residue.name in ("CYS", "CYX")]
    if len(sg) < 2:
        return []
    have = {tuple(sorted(p)) for p in existing}
    xyz = np.asarray(ref_xyz)[sg]
    d = np.linalg.norm(xyz[:, None] - xyz[None], axis=-1)
    out = []
    for a in range(len(sg)):
        for b in range(a + 1, len(sg)):
            if d[a, b] < DISULFIDE_MAX_A and (sg[a], sg[b]) not in have:
                out.append((sg[a], sg[b]))
    return out


def from_mdtraj_topology(
    topology,
    ref_xyz: np.ndarray,
    *,
    atom_indices: np.ndarray | None = None,
    include_bonds: bool = True,
) -> SystemConditioning:
    """Build a batch-1 :class:`SystemConditioning` from an mdtraj topology.

    ``ref_xyz`` is ``[A, 3]`` in **Angstrom** (mdtraj stores nanometres, so scale
    before calling). ``atom_indices`` selects a subset -- typically heavy atoms --
    and the returned system is expressed purely in that subset's indexing, so the
    trajectory arrays must be sliced the same way.
    """
    atoms = list(topology.atoms)
    if atom_indices is not None:
        keep = np.asarray(atom_indices, dtype=np.int64)
        atoms = [atoms[i] for i in keep]
        ref_xyz = np.asarray(ref_xyz)[keep]
    ref_xyz = np.asarray(ref_xyz, dtype=np.float32)
    if ref_xyz.shape != (len(atoms), 3):
        raise ValueError(f"ref_xyz must be [{len(atoms)}, 3], got {tuple(ref_xyz.shape)}")

    # residue ids compacted over the selection so tokens are contiguous from 0
    raw_res = np.array([a.residue.index for a in atoms], dtype=np.int64)
    uniq, res_idx = np.unique(raw_res, return_inverse=True)
    residues = [topology.residue(int(r)) for r in uniq]

    z = np.array([(a.element.atomic_number if a.element is not None else 0) for a in atoms], dtype=np.int64)
    names = [a.name for a in atoms]
    n_atoms, n_res = len(atoms), len(residues)

    sysc = SystemConditioning(
        ref_pos=local_reference_conformer(ref_xyz, res_idx).unsqueeze(0),
        ref_charge=torch.zeros(1, n_atoms),
        ref_mask=torch.ones(1, n_atoms, dtype=torch.bool),
        ref_element=element_one_hot(z).unsqueeze(0),
        ref_atom_name_chars=atom_name_char_features(names).unsqueeze(0),
        ref_space_uid=torch.from_numpy(res_idx).unsqueeze(0),
        tok_idx=torch.from_numpy(res_idx).unsqueeze(0),
        reference_xyz=torch.from_numpy(ref_xyz).unsqueeze(0),
        restype=torch.tensor([[restype_index(r.name) for r in residues]], dtype=torch.long),
        residue_index=torch.tensor([[int(r.resSeq) for r in residues]], dtype=torch.long),
        asym_id=torch.tensor([[int(r.chain.index) for r in residues]], dtype=torch.long),
        entity_id=torch.tensor([[int(r.chain.index) for r in residues]], dtype=torch.long),
        sym_id=torch.zeros(1, n_res, dtype=torch.long),
        token_attention_mask=torch.ones(1, n_res, dtype=torch.bool),
    )

    if include_bonds:
        position = {id(a): i for i, a in enumerate(atoms)}
        pairs = [
            (position[id(b.atom1)], position[id(b.atom2)])
            for b in topology.bonds
            if id(b.atom1) in position and id(b.atom2) in position
        ]
        pairs += _disulfides(atoms, ref_xyz, pairs)
        if pairs:
            bonds = torch.tensor(pairs, dtype=torch.long).unsqueeze(0)
            lengths = torch.from_numpy(
                np.linalg.norm(ref_xyz[[p[0] for p in pairs]] - ref_xyz[[p[1] for p in pairs]], axis=-1).astype(
                    np.float32
                )
            ).unsqueeze(0)
            sysc.bonds = bonds
            sysc.bond_mask = torch.ones(1, bonds.shape[1], dtype=torch.bool)
            sysc.bond_lengths = lengths
    return sysc


def from_pdb(path: str | Path, *, heavy_only: bool = True) -> tuple[SystemConditioning, np.ndarray]:
    """Read a PDB with mdtraj and return ``(system, reference_xyz_angstrom)``."""
    try:
        import mdtraj as md
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError("from_pdb needs mdtraj: pip install mdtraj") from exc

    traj = md.load(str(path))
    xyz = traj.xyz[0] * 10.0  # nm -> Angstrom
    sel = traj.topology.select("not element H") if heavy_only else None
    if sel is not None:
        xyz_sel = xyz[sel]
    else:
        xyz_sel = xyz
    return from_mdtraj_topology(traj.topology, xyz, atom_indices=sel), xyz_sel


def synthetic_system(
    n_residues: int = 8,
    atoms_per_residue: int = 4,
    *,
    batch: int = 1,
    seed: int = 0,
    device: str | torch.device = "cpu",
) -> SystemConditioning:
    """A small, dependency-free system for tests and smoke runs.

    Geometry is a coarse helix so the reference conformer is not degenerate --
    a degenerate one makes Kabsch canonicalization ambiguous and would mask real
    equivariance bugs behind a coincidence.
    """
    g = torch.Generator().manual_seed(seed)
    n_atoms = n_residues * atoms_per_residue
    res_idx = torch.arange(n_residues).repeat_interleave(atoms_per_residue)

    angle = torch.arange(n_atoms, dtype=torch.float32) * 0.9
    xyz = torch.stack(
        [2.3 * torch.cos(angle), 2.3 * torch.sin(angle), 0.55 * torch.arange(n_atoms, dtype=torch.float32)], dim=-1
    )
    xyz = xyz + 0.1 * torch.randn(xyz.shape, generator=g)
    ref_pos = local_reference_conformer(xyz.numpy(), res_idx.numpy())

    z = torch.tensor([6, 6, 7, 8] * n_residues, dtype=torch.long)[:n_atoms]
    names = (["N", "CA", "C", "O"] * n_residues)[:n_atoms]

    sysc = SystemConditioning(
        ref_pos=ref_pos.unsqueeze(0),
        ref_charge=torch.zeros(1, n_atoms),
        ref_mask=torch.ones(1, n_atoms, dtype=torch.bool),
        ref_element=element_one_hot(z.numpy()).unsqueeze(0),
        ref_atom_name_chars=atom_name_char_features(names).unsqueeze(0),
        ref_space_uid=res_idx.unsqueeze(0),
        tok_idx=res_idx.unsqueeze(0),
        reference_xyz=xyz.unsqueeze(0),
        restype=torch.randint(0, 20, (1, n_residues), generator=g),
        residue_index=torch.arange(n_residues).unsqueeze(0),
        asym_id=torch.zeros(1, n_residues, dtype=torch.long),
        entity_id=torch.zeros(1, n_residues, dtype=torch.long),
        sym_id=torch.zeros(1, n_residues, dtype=torch.long),
        token_attention_mask=torch.ones(1, n_residues, dtype=torch.bool),
    )
    bonds = torch.stack([torch.arange(n_atoms - 1), torch.arange(1, n_atoms)], dim=-1).unsqueeze(0)
    sysc.bonds = bonds
    sysc.bond_mask = torch.ones(1, bonds.shape[1], dtype=torch.bool)
    sysc.bond_lengths = torch.linalg.norm(xyz[1:] - xyz[:-1], dim=-1).unsqueeze(0)
    if batch > 1:
        sysc = sysc.expand(batch)
    return sysc.to(device=device)
