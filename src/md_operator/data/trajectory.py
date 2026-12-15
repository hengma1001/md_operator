"""Datasets: cutting MD trajectories into (history, lag, target) windows.

The training signal for an operator family is not "the next frame" but a
*distribution over lags*: pairs separated by tau, for many tau, so the network
learns ``G_tau`` as a function of tau rather than memorizing one step size. Lags
are drawn log-uniformly by default, because the interesting physics -- bond
vibration, sidechain rotamer flips, loop motion, domain motion -- is spread over
decades of time, and a uniform draw would spend almost all its samples in the
slowest decade.

Frames are kept as whatever array was handed in (``np.memmap`` included) and only
the sampled window is materialized, so a multi-microsecond trajectory costs no
more memory than its windows.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset, Sampler

from ..system import SystemConditioning

__all__ = [
    "GroupedBatchSampler",
    "TrajectorySource",
    "WindowDataset",
    "collate_windows",
    "load_coordinates",
    "stack_systems",
]


def load_coordinates(path: str | Path, topology: str | Path | None = None, *, stride: int = 1) -> np.ndarray:
    """Load a trajectory as ``[T, A, 3]`` float32 **Angstrom**.

    ``.npy``/``.npz`` are assumed to be Angstrom already and are memory-mapped
    where possible. Anything else goes through mdtraj, whose nanometres are
    converted here -- a unit slip between the two is otherwise invisible until
    the model trains on displacements ten times too small.
    """
    path = Path(path)
    if path.suffix == ".npy":
        arr = np.load(path, mmap_mode="r")
    elif path.suffix == ".npz":
        with np.load(path) as z:
            key = "coords" if "coords" in z else list(z.keys())[0]
            arr = z[key]
    else:
        try:
            import mdtraj as md
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise ImportError(f"loading {path.suffix} trajectories needs mdtraj") from exc
        if topology is None:
            raise ValueError(f"{path.suffix} trajectories need a topology file")
        arr = md.load(str(path), top=str(topology), stride=stride).xyz * 10.0
        stride = 1  # already applied
    arr = arr[::stride]
    if arr.ndim != 3 or arr.shape[-1] != 3:
        raise ValueError(f"expected [T, A, 3] coordinates, got {arr.shape}")
    return arr


#: How many distinct systems to keep built at once, per process. Each is a few
#: megabytes; a DataLoader worker holds its own cache, so this multiplies by
#: ``num_workers``. 64 x ~4 MB is ~256 MB per worker, and with grouped batches
#: (``WindowDataset(group_size=...)``) the working set is a few per batch.
SYSTEM_CACHE_SIZE = 64


@functools.lru_cache(maxsize=SYSTEM_CACHE_SIZE)
def _cached_system(topology: str) -> SystemConditioning:
    from .features import from_pdb

    return from_pdb(topology)[0]


@dataclass
class TrajectorySource:
    """One trajectory plus the system it belongs to.

    ``coords`` is ``[T, A, 3]`` in Angstrom and may be a memmap. ``system`` is a
    batch-1 :class:`SystemConditioning` whose atom axis matches ``coords``.
    """

    coords: np.ndarray
    system: SystemConditioning | None
    frame_interval_ps: float
    temperature_k: float = 300.0
    name: str = ""
    #: Build the system from this PDB on first use instead of up front. A
    #: mixture over every corpus on disk is ~20,000 distinct systems, and a
    #: :class:`SystemConditioning` is ~4 MB (95% of it two one-hot tensors) and
    #: ~70 ms to build: eagerly that is ~49 GB and ~25 minutes per rank, before
    #: a single step. Built on demand and cached by path, it is neither.
    topology: str | None = None
    #: Which corpus this came from, for reporting and for weighting a mixture.
    dataset: str = ""
    #: Lag bounds **in frames** for this trajectory, overriding the
    #: :class:`WindowDataset` defaults. A mixture spans frame intervals from
    #: 0.2 ns (ATLAS) to 10 ns (the BioEmu sets), so one global bound in frames
    #: would mean a different physical lag band per corpus -- and a 101-frame
    #: MSR_cath2 run cannot hold the 100-frame window mdCATH wants.
    lag_frames_min: int | None = None
    lag_frames_max: int | None = None
    #: Relative probability of drawing a window from this trajectory. Uniform
    #: sampling follows run counts, which differ by more than an order of
    #: magnitude between corpora (40,963 MSR_cath2 runs against 3,915 ATLAS),
    #: so without this the mixture is decided by how each release was chunked.
    weight: float = 1.0

    def __post_init__(self) -> None:
        if self.coords.ndim != 3 or self.coords.shape[-1] != 3:
            raise ValueError(f"coords must be [T, A, 3], got {self.coords.shape}")
        if self.system is None and self.topology is None:
            raise ValueError("a TrajectorySource needs either a system or a topology to build one from")
        if self.frame_interval_ps <= 0:
            raise ValueError("frame_interval_ps must be positive")
        if self.system is not None:
            self._check(self.system)

    def _check(self, system: SystemConditioning) -> SystemConditioning:
        if system.num_atoms != self.coords.shape[1]:
            raise ValueError(
                f"{self.name or '<unnamed>'}: system has {system.num_atoms} atoms but the trajectory has "
                f"{self.coords.shape[1]}"
            )
        if system.reference_xyz is None:
            # the first frame is as good a canonical reference as any, and it
            # keeps every window of this trajectory in one consistent frame
            system.reference_xyz = torch.from_numpy(np.array(self.coords[0], dtype=np.float32)).unsqueeze(0)
        return system

    def get_system(self) -> SystemConditioning:
        """The system conditioning, built from ``topology`` on first use.

        Cached by path across the process, so the runs of one chain -- and two
        megasim views of one wild type -- share a single object rather than a
        copy each. The cache is bounded, so a mixture of 20,000 systems does
        not have to fit in memory at once.
        """
        if self.system is not None:
            return self.system
        return self._check(_cached_system(str(self.topology)))

    @property
    def num_frames(self) -> int:
        return int(self.coords.shape[0])


class WindowDataset(Dataset):
    """``(history, target, lag)`` windows drawn from a set of trajectories.

    Each item draws a lag ``tau``, then takes ``history_len`` frames **spaced
    ``tau`` apart** ending at the conditioning frame, and the target ``tau``
    further on. The lag is redrawn per item, which is the whole point -- one
    epoch sees the operator at many different tau.

    Spacing the history by the lag rather than by a fixed stride is not a detail:
    it is what makes the operator autoregressively consistent. During rollout the
    only frames available are the ones the model itself produced, which are
    ``tau`` apart, so a model trained on a fixed-stride history would be fed a
    velocity channel at the wrong time scale from its very first generated step.
    ``history_spacing="fixed"`` restores the naive behaviour for ablations.
    """

    def __init__(
        self,
        sources: list[TrajectorySource],
        *,
        history_len: int = 2,
        history_spacing: str = "lag",
        history_stride: int = 1,
        lag_frames_min: int = 1,
        lag_frames_max: int = 100,
        lag_sampling: str = "loguniform",
        samples_per_epoch: int | None = None,
        drop_short: bool = False,
        group_size: int = 1,
        seed: int = 0,
    ) -> None:
        if not sources:
            raise ValueError("WindowDataset needs at least one trajectory")
        if lag_sampling not in ("loguniform", "uniform", "fixed"):
            raise ValueError(f"unknown lag_sampling {lag_sampling!r}")
        if history_spacing not in ("lag", "fixed"):
            raise ValueError(f"unknown history_spacing {history_spacing!r}")
        if lag_frames_max < lag_frames_min:
            raise ValueError("lag_frames_max must be >= lag_frames_min")
        if lag_frames_min < 1:
            raise ValueError("lag_frames_min must be >= 1")
        self.sources = sources
        self.history_len = history_len
        self.history_spacing = history_spacing
        self.history_stride = history_stride
        self.lag_frames_min = lag_frames_min
        self.lag_frames_max = lag_frames_max
        self.lag_sampling = lag_sampling
        # Consecutive items share a source, so a batch touches batch/group_size
        # distinct systems instead of batch of them. That is what makes the
        # lazily built system cache hit: 64 random draws from 20,000 systems
        # would miss every time and spend ~70 ms each rebuilding.
        self.group_size = max(1, int(group_size))
        self.seed = seed

        # worst-case window, per source: a mixture has no single one, because
        # each corpus gets its own lag band in frames.
        self._bounds = [self._source_bounds(s) for s in sources]
        self.max_span = max(self._span(hi) for _, hi in self._bounds)
        spans = [self._span(hi) for _, hi in self._bounds]
        too_short = [(s, sp) for s, sp in zip(sources, spans) if s.num_frames - sp <= 0]
        if too_short and not drop_short:
            first, first_span = too_short[0]
            raise ValueError(
                f"trajectory {first.name or '<unnamed>'} has {first.num_frames} frames, too few for the "
                f"widest window ({first_span} frames at its lag_frames_max); "
                f"{len(too_short)} of {len(sources)} sources are too short -- lower lag_frames_max "
                f"or pass drop_short=True"
            )
        if too_short:
            # Across a corpus of thousands of trajectories a few short ones are
            # normal (mdCATH replicas range from ~130 to ~450 frames), and
            # aborting the run over them helps nobody.
            drop = {id(s) for s, _ in too_short}
            kept = [(s, b, sp) for s, b, sp in zip(sources, self._bounds, spans) if id(s) not in drop]
            print(f"[window] dropped {len(too_short)} of {len(sources)} trajectories too short for their lag band")
            if not kept:
                raise ValueError("every trajectory is shorter than the window its lag band needs")
            sources = [s for s, _, _ in kept]
            self.sources = sources
            self._bounds = [b for _, b, _ in kept]
            spans = [sp for _, _, sp in kept]
        self._spans = np.array(spans, dtype=np.int64)
        self._usable = np.array([s.num_frames - sp for s, sp in zip(sources, spans)], dtype=np.int64)
        self.samples_per_epoch = int(self._usable.sum()) if samples_per_epoch is None else int(samples_per_epoch)

        # Weighted source choice, as a cumulative distribution searched per item.
        w = np.array([float(s.weight) for s in sources], dtype=np.float64)
        if (w < 0).any() or not w.sum():
            raise ValueError("source weights must be non-negative with a positive sum")
        self._cum = np.cumsum(w / w.sum())
        self._cum[-1] = 1.0

    def _source_bounds(self, src: TrajectorySource) -> tuple[int, int]:
        lo = self.lag_frames_min if src.lag_frames_min is None else int(src.lag_frames_min)
        hi = self.lag_frames_max if src.lag_frames_max is None else int(src.lag_frames_max)
        if lo < 1 or hi < lo:
            raise ValueError(f"{src.name or '<unnamed>'}: bad lag band [{lo}, {hi}]")
        return lo, hi

    def _span(self, hi: int) -> int:
        if self.history_spacing == "lag":
            return self.history_len * hi
        return (self.history_len - 1) * self.history_stride + hi

    def __len__(self) -> int:
        return self.samples_per_epoch

    def _draw_lag(self, rng: np.random.Generator, bounds: tuple[int, int]) -> int:
        lo, hi = bounds
        if self.lag_sampling == "fixed" or lo == hi:
            return hi
        if self.lag_sampling == "uniform":
            return int(rng.integers(lo, hi + 1))
        # The upper limit is widened to hi + 0.999 so that rounding gives `hi`
        # its full share rather than half of one; the cost is that the draw can
        # round up to hi + 1, which is outside the band the window sizes were
        # checked against. A trajectory of exactly span(hi) + 1 frames then has
        # no legal start and `rng.integers(0, <=0)` raises. Clamped, because a
        # mixture has ~170,000 trajectories and some of them sit exactly on
        # that boundary -- an MSR_cath2 run of 51 frames with a band of
        # [1, 25] and a 2-frame history is one.
        drawn = int(round(float(np.exp(rng.uniform(np.log(lo), np.log(hi + 0.999))))))
        return min(hi, max(lo, drawn))

    def __getitem__(self, index: int) -> dict:
        # Seeded per item so the dataset is reproducible under any DataLoader
        # worker count -- worker-local RNG state is not.
        rng = np.random.default_rng((self.seed, 1, index))
        grng = np.random.default_rng((self.seed, 0, index // self.group_size))
        src_i = int(np.searchsorted(self._cum, grng.random(), side="right"))
        src_i = min(src_i, len(self.sources) - 1)
        src = self.sources[src_i]
        lag = self._draw_lag(rng, self._bounds[src_i])
        spacing = lag if self.history_spacing == "lag" else self.history_stride
        span = (self.history_len - 1) * spacing + lag
        start = int(rng.integers(0, src.num_frames - span))

        idx = start + np.arange(self.history_len) * spacing
        # np.array (not asarray/ascontiguousarray) so a read-only memmap slice
        # becomes a writable copy -- torch.from_numpy rejects the former
        history = np.array(src.coords[idx], dtype=np.float32)
        target = np.array(src.coords[idx[-1] + lag], dtype=np.float32)

        return {
            "history": torch.from_numpy(history).float(),
            "target": torch.from_numpy(target).float(),
            "lag_ps": torch.tensor(lag * src.frame_interval_ps, dtype=torch.float32),
            "temperature_k": torch.tensor(src.temperature_k, dtype=torch.float32),
            "source_index": src_i,
        }


# ---------------------------------------------------------------------------
# collation
# ---------------------------------------------------------------------------

_ATOM_FIELDS = (
    "ref_pos",
    "ref_charge",
    "ref_mask",
    "ref_element",
    "ref_atom_name_chars",
    "ref_space_uid",
    "tok_idx",
    "reference_xyz",
)
_TOKEN_FIELDS = ("s_inputs", "restype", "residue_index", "asym_id", "entity_id", "sym_id", "token_attention_mask")
_PAIR_FIELDS = ("z_trunk", "relative_position_encoding")
_BOND_FIELDS = ("bonds", "bond_mask", "bond_lengths")


class GroupedBatchSampler(Sampler):
    """Batches built from whole contiguous index groups, sharded across ranks.

    :class:`WindowDataset` with ``group_size > 1`` gives consecutive *indices*
    the same trajectory, which is what lets the lazily built system cache hit.
    A shuffling sampler destroys that: 64 indices drawn at random from a
    mixture of ~20,000 systems miss the cache on essentially every draw, and
    each miss is a ~70 ms topology parse.

    So the shuffling happens at the level of groups rather than items: the
    groups are permuted and then laid end to end, and batches are cut from that
    stream. Group *order* is random and reseeded per epoch, so the data is as
    shuffled as it was; what is preserved is that neighbours in the stream come
    from the same group, which bounds a batch to ``ceil(batch/group) + 1``
    distinct systems instead of ``batch``.

    Cutting from the stream rather than emitting whole groups means
    ``batch_size`` need not divide by ``group_size`` -- batches stay exactly
    ``batch_size`` long for any pair, and a batch smaller than a group is a
    slice of one group, i.e. a single system.

    Sharding is by group, not by strided index as :class:`DistributedSampler`
    does, because a stride of ``world_size`` would split every group across
    every rank and bring back the problem.
    """

    def __init__(self, n_items: int, group_size: int, batch_size: int, *,
                 rank: int = 0, world_size: int = 1, shuffle: bool = True, seed: int = 0) -> None:
        self.group_size = max(1, int(group_size))
        self.batch_size = int(batch_size)
        self.n_groups = int(n_items) // self.group_size
        self.rank, self.world_size = int(rank), max(1, int(world_size))
        self.shuffle, self.seed, self.epoch = bool(shuffle), int(seed), 0
        self._per_rank = self.n_groups // self.world_size
        self._len = self._per_rank * self.group_size // self.batch_size

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self._len

    def __iter__(self):
        order = np.arange(self.n_groups)
        if self.shuffle:
            np.random.default_rng((self.seed, self.epoch)).shuffle(order)
        mine = order[self.rank * self._per_rank: (self.rank + 1) * self._per_rank]
        for b in range(self._len):
            pos = np.arange(b * self.batch_size, (b + 1) * self.batch_size)
            yield (mine[pos // self.group_size] * self.group_size + pos % self.group_size).tolist()


def _pad_axis(t: Tensor, axis: int, size: int) -> Tensor:
    if t.shape[axis] == size:
        return t
    shape = list(t.shape)
    shape[axis] = size - t.shape[axis]
    return torch.cat([t, torch.zeros(shape, dtype=t.dtype, device=t.device)], dim=axis)


def stack_systems(systems: list[SystemConditioning]) -> SystemConditioning:
    """Batch batch-1 systems, zero-padding the atom, token and bond axes.

    Padded atoms get ``ref_mask == False`` and are routed to token 0, which is
    harmless: the atom-to-token pooling drops masked atoms, and the sliding-window
    attention measures its window in valid-atom rank so padding costs no budget.
    """
    if len(systems) == 1:
        return systems[0]
    for s in systems:
        if s.batch_size != 1:
            raise ValueError("stack_systems expects batch-1 systems")
    n_atoms = max(s.num_atoms for s in systems)
    n_tok = max(s.num_tokens for s in systems)
    n_bonds = max((s.bonds.shape[1] if s.bonds is not None else 0) for s in systems)

    out: dict = {}
    for f in fields(SystemConditioning):
        name = f.name
        vals = [getattr(s, name) for s in systems]
        if any(v is None for v in vals):
            out[name] = None
            continue
        if name in _ATOM_FIELDS:
            vals = [_pad_axis(v, 1, n_atoms) for v in vals]
        elif name in _TOKEN_FIELDS:
            vals = [_pad_axis(v, 1, n_tok) for v in vals]
        elif name in _PAIR_FIELDS:
            vals = [_pad_axis(_pad_axis(v, 1, n_tok), 2, n_tok) for v in vals]
        elif name in _BOND_FIELDS and n_bonds:
            vals = [_pad_axis(v, 1, n_bonds) for v in vals]
        out[name] = torch.cat(vals, dim=0)
    return SystemConditioning(**out)


def collate_windows(batch: list[dict], sources: list[TrajectorySource]) -> dict:
    """Collate dataset items into a batch, padding coordinates to the widest system.

    ``sources`` must be the list the items were drawn from, i.e.
    ``dataset.sources`` -- *not* the list handed to the constructor, which
    ``drop_short=True`` may have pruned. Pass the wrong one and every window is
    paired with another trajectory's conditioning, which is silent whenever the
    two happen to have the same atom count, so it is checked here.
    """
    systems = [sources[item["source_index"]].get_system() for item in batch]
    for item, s in zip(batch, systems):
        if s.num_atoms != item["history"].shape[1]:
            raise ValueError(
                f"window has {item['history'].shape[1]} atoms but source {item['source_index']} "
                f"({s.num_atoms} atoms) was looked up for it -- `sources` is not the list these items "
                f"came from; pass `dataset.sources`"
            )
    system = stack_systems(systems)
    n_atoms = system.num_atoms

    history = torch.stack([_pad_axis(item["history"], 1, n_atoms) for item in batch])
    target = torch.stack([_pad_axis(item["target"], 0, n_atoms) for item in batch])
    return {
        "system": system,
        "history": history,
        "target": target,
        "lag_ps": torch.stack([item["lag_ps"] for item in batch]),
        "temperature_k": torch.stack([item["temperature_k"] for item in batch]),
    }
