"""Reading mdCATH into the operator's data model.

mdCATH ships one HDF5 per CATH domain, each holding five temperatures x five
replicas of ~450 ns of all-atom MD, written **one frame per nanosecond**::

    f[domain]                        attrs: numProteinAtoms, numResidues
    f[domain]/{z,element,resid,...}  per-atom topology
    f[domain]/{temp}/{repl}/coords   (frames, numProteinAtoms, 3) float32, Angstrom

Two things make this more than an h5py wrapper.

**The atom axis is not the model's.** mdCATH's coordinate order is the MD force
field's, hydrogens included; the propagator's is ESMFold2's per-residue heavy-atom
slot layout. ``mol-ensemble-gen featurize-cache`` already solved that alignment
and wrote the mapping next to the conditioning, so
:class:`MDCathTrajectory` replays it rather than re-deriving it -- a silent
misalignment here would corrupt every gradient while still training happily.

**A 1 ns frame interval is coarse for a propagator.** The shortest lag available
is 1 ns, by which point bond vibration and most sidechain rotation have long
decorrelated. What can be learned from this data is therefore a *coarse-grained*
propagator over the 1-100 ns band, and the velocity channel of the history
carries much less information than it would at picosecond spacing. That is a
property of the dataset, not of the model; nothing here pretends otherwise.

Frames are never bulk-loaded: :class:`MDCathTrajectory` looks like a
``[T, A, 3]`` array to :class:`~md_operator.data.trajectory.WindowDataset` but
reads only the handful of frames a window actually needs, so 100 domains cost
megabytes of RAM rather than the tens of gigabytes the slices would occupy.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from ..system import SystemConditioning
from .trajectory import TrajectorySource

__all__ = [
    "MDCATH_TEMPERATURES",
    "MDCathTrajectory",
    "domain_h5_path",
    "list_cached_domains",
    "load_domain",
    "load_domains",
    "select_domains",
]

#: The five temperatures every mdCATH domain is sampled at, in Kelvin.
MDCATH_TEMPERATURES = (320, 348, 379, 413, 450)

#: mdCATH writes one frame per nanosecond.
MDCATH_FRAME_INTERVAL_PS = 1000.0


def domain_h5_path(mdcath_dir: str | Path, domain: str) -> Path:
    return Path(mdcath_dir) / f"mdcath_dataset_{domain}.h5"


@dataclass(frozen=True)
class DomainInfo:
    """What ``meta.json`` says about a featurized domain, without opening the big file."""

    domain: str
    length: int  # residues == model tokens
    n_atoms: int  # model atom slots
    matched_fraction: float


def list_cached_domains(cache_dir: str | Path) -> list[DomainInfo]:
    """Enumerate the featurization cache by reading only each domain's ``meta.json``.

    Deliberately avoids touching ``conditioning.pt``: those are tens of megabytes
    each and the whole point of this call is to *choose* which ones to pay for.
    """
    root = Path(cache_dir)
    out: list[DomainInfo] = []
    for entry in sorted(root.iterdir()):
        meta = entry / "meta.json"
        if not (entry.is_dir() and meta.exists() and (entry / "conditioning.pt").exists()):
            continue
        try:
            spec = json.loads(meta.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if spec.get("length") is None or spec.get("n_atoms") is None:
            continue
        out.append(
            DomainInfo(
                domain=entry.name,
                length=int(spec["length"]),
                n_atoms=int(spec["n_atoms"]),
                matched_fraction=float(spec.get("matched_fraction", 1.0)),
            )
        )
    return out


class MDCathTrajectory:
    """A lazy ``[T, A, 3]`` view of one (domain, temperature, replica) in model slots.

    Quacks like the numpy array :class:`TrajectorySource` expects, but every read
    goes to HDF5 and is immediately remapped onto the model's atom axis. The file
    handle is opened on first use and cached per instance, so the object survives
    pickling into a DataLoader worker (which would choke on a live ``h5py.File``).
    """

    def __init__(
        self,
        h5_path: str | Path,
        domain: str,
        temperature: int,
        replica: int,
        atom_map: dict,
    ) -> None:
        self.h5_path = str(h5_path)
        self.domain = domain
        self.temperature = int(temperature)
        self.replica = int(replica)
        self.num_slots = int(atom_map["num_slots"])
        self._heavy = np.asarray(atom_map["heavy_indices"], dtype=np.int64)
        self._gather = np.asarray(atom_map["gather_md_row"], dtype=np.int64)
        self._slot = np.asarray(atom_map["slot_index"], dtype=np.int64)
        self._n_frames = int(atom_map["n_frames"])
        self._file = None
        self._dset = None

    # ---------------------------------------------------------- array-like --
    @property
    def shape(self) -> tuple[int, int, int]:
        return (self._n_frames, self.num_slots, 3)

    @property
    def ndim(self) -> int:
        return 3

    def __len__(self) -> int:
        return self._n_frames

    def _dataset(self):
        if self._dset is None:
            self._file = _shared_file(self.h5_path)
            self._dset = self._file[self.domain][str(self.temperature)][str(self.replica)]["coords"]
        return self._dset

    def __getitem__(self, index) -> np.ndarray:
        dset = self._dataset()
        scalar = isinstance(index, (int, np.integer))
        if scalar:
            rows = np.array([int(index)])
        elif isinstance(index, slice):
            rows = np.arange(*index.indices(self._n_frames))
        else:
            rows = np.asarray(index, dtype=np.int64)

        # h5py fancy-indexing requires strictly increasing, unique indices, which
        # a window already satisfies -- but the array-like contract does not, so
        # read the sorted unique set and let `inverse` put the rows back in the
        # caller's order, duplicates included.
        uniq, inverse = np.unique(rows, return_inverse=True)
        raw = dset[uniq, :, :].astype(np.float32)

        heavy = raw[:, self._heavy, :]
        out = np.zeros((raw.shape[0], self.num_slots, 3), dtype=np.float32)
        out[:, self._slot, :] = heavy[:, self._gather, :]

        restored = out[inverse]
        return restored[0] if scalar else restored

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["_file"] = None  # h5py handles do not survive pickling
        state["_dset"] = None
        return state


#: One HDF5 handle per file per process. A 100-domain run builds ~500
#: trajectories over ~100 files; opening a handle per trajectory would burn five
#: times the file descriptors for no benefit, and in a DataLoader with several
#: workers that gets close to the default ``ulimit -n``. Keyed by pid so a
#: forked worker never inherits and reuses its parent's handle, which HDF5 does
#: not support.
_OPEN_FILES: dict[tuple[int, str], object] = {}


def _shared_file(path: str):
    import os

    import h5py

    key = (os.getpid(), path)
    handle = _OPEN_FILES.get(key)
    if handle is None:
        handle = h5py.File(path, "r")
        _OPEN_FILES[key] = handle
    return handle


def _load_atom_map(cache_dir: Path, domain: str) -> dict:
    path = cache_dir / domain / "atom_map.npz"
    if not path.exists():
        raise FileNotFoundError(f"no atom map at {path}; run mol-ensemble-gen featurize-cache first")
    with np.load(path) as data:
        return {k: data[k] for k in data.files}


def load_domain(
    domain: str,
    *,
    cache_dir: str | Path,
    mdcath_dir: str | Path,
    temperatures=MDCATH_TEMPERATURES,
    replicas=(0,),
    dtype: torch.dtype = torch.float32,
    with_bonds: bool = False,
) -> tuple[SystemConditioning, list[TrajectorySource]]:
    """Load one domain's conditioning plus a source per (temperature, replica).

    All the sources share one :class:`SystemConditioning` *object*, which the
    collation exploits: a batch drawn from a single domain then expands one
    system instead of concatenating N copies of an ``O(L^2 c_z)`` pair tensor.

    ``with_bonds`` infers connectivity from the reference structure. The
    ESMFold2 conditioning cache carries none -- the denoiser never needed any --
    so the bonded-geometry auxiliary loss and the chemistry metric are both
    unusable on mdCATH without it.
    """
    import h5py

    cache_dir = Path(cache_dir)
    system = SystemConditioning.from_esmfold2_cache(cache_dir, domain, dtype=dtype)
    amap = _load_atom_map(cache_dir, domain)

    h5_path = domain_h5_path(mdcath_dir, domain)
    if not h5_path.exists():
        raise FileNotFoundError(f"no mdCATH file at {h5_path}")

    sources: list[TrajectorySource] = []
    with h5py.File(h5_path, "r") as fh:
        group = fh[domain]
        for temperature in temperatures:
            tkey = str(temperature)
            if tkey not in group:
                continue
            for replica in replicas:
                rkey = str(replica)
                if rkey not in group[tkey] or "coords" not in group[tkey][rkey]:
                    continue
                n_frames = int(group[tkey][rkey]["coords"].shape[0])
                traj = MDCathTrajectory(
                    h5_path,
                    domain,
                    temperature,
                    replica,
                    {**amap, "n_frames": n_frames},
                )
                sources.append(
                    TrajectorySource(
                        coords=traj,
                        system=system,
                        frame_interval_ps=MDCATH_FRAME_INTERVAL_PS,
                        temperature_k=float(temperature),
                        name=f"{domain}_T{temperature}_r{replica}",
                    )
                )
    if not sources:
        raise ValueError(f"{domain}: no usable (temperature, replica) found in {h5_path}")

    # The reference conformer for canonicalization: frame 0 of the first source,
    # in model slots. Shared by every source of this domain so all of its windows
    # live in one consistent frame.
    system.reference_xyz = torch.from_numpy(np.asarray(sources[0].coords[0])).unsqueeze(0)
    # Slots the atom map never filled carry no MD coordinate and must not enter
    # the loss; the cached ref_mask already marks ESMFold2 padding, so combine.
    present = torch.zeros(system.num_atoms, dtype=torch.bool)
    present[torch.from_numpy(np.asarray(amap["present_mask"]).nonzero()[0])] = True
    system.ref_mask = system.ref_mask & present.unsqueeze(0)
    if with_bonds:
        from ..evaluation import infer_bonds

        infer_bonds(system)
    return system, sources


def load_domains(
    domains,
    *,
    cache_dir: str | Path,
    mdcath_dir: str | Path,
    temperatures=MDCATH_TEMPERATURES,
    replicas=(0,),
    with_bonds: bool = False,
    on_error: str = "skip",
    verbose: bool = True,
) -> list[TrajectorySource]:
    """Load many domains, returning one flat list of sources.

    ``on_error="skip"`` keeps going past a domain whose cache or HDF5 is missing
    or malformed and reports the count at the end -- across thousands of domains
    a handful of bad ones is normal and should not abort a training run.
    """
    sources: list[TrajectorySource] = []
    failed: list[tuple[str, str]] = []
    for domain in domains:
        try:
            _, domain_sources = load_domain(
                domain,
                cache_dir=cache_dir,
                mdcath_dir=mdcath_dir,
                temperatures=temperatures,
                replicas=replicas,
                with_bonds=with_bonds,
            )
        except Exception as exc:  # pylint: disable=broad-exception-caught
            if on_error != "skip":
                raise
            failed.append((domain, f"{type(exc).__name__}: {exc}"))
            continue
        sources.extend(domain_sources)
    if verbose:
        print(f"[mdcath] loaded {len(sources)} trajectories from {len(domains) - len(failed)} domains")
        if failed:
            print(f"[mdcath] skipped {len(failed)}: " + ", ".join(f"{d} ({e})" for d, e in failed[:5]))
    return sources


def select_domains(
    cache_dir: str | Path,
    *,
    mdcath_dir: str | Path | None = None,
    n: int = 100,
    min_residues: int = 40,
    max_residues: int = 100,
    min_matched: float = 0.98,
    seed: int = 0,
) -> list[str]:
    """Pick ``n`` featurized domains inside a size band, deterministically.

    Three filters, each for a concrete reason:

    * ``max_residues`` bounds the ``O(L^2 c_z)`` pair tensor, which is the only
      part of the model whose cost is superlinear in sequence length and the
      thing that decides whether a batch fits.
    * ``min_residues`` drops the fragment end of mdCATH -- the distribution runs
      down to 8 residues, and a handful of atoms contributes gradient noise
      rather than protein dynamics.
    * ``min_matched`` drops domains whose MD topology did not align cleanly onto
      the model's atom slots; the unmatched slots are masked out of the loss
      anyway, so a poorly matched domain is mostly padding.

    Pass ``mdcath_dir`` to also require that the domain's trajectory exists. The
    featurization cache is shared with other datasets -- it holds ``cath2_*``
    entries from the BioEmu release that have no mdCATH HDF5 -- so without this
    check a request for ``n`` domains quietly yields fewer.

    The draw is seeded and sorted, so the same arguments always give the same
    list -- a training run's data is reproducible from its config alone.
    """
    candidates = [
        info.domain
        for info in list_cached_domains(cache_dir)
        if min_residues <= info.length <= max_residues and info.matched_fraction >= min_matched
    ]
    if mdcath_dir is not None:
        candidates = [d for d in candidates if domain_h5_path(mdcath_dir, d).exists()]
    if len(candidates) < n:
        raise ValueError(
            f"only {len(candidates)} domains satisfy the filters, need {n}; "
            f"widen max_residues (currently {max_residues}) or lower min_matched"
        )
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(np.array(candidates), size=n, replace=False).tolist())
