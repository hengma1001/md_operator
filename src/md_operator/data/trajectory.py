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

from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset

from ..system import SystemConditioning

__all__ = [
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


@dataclass
class TrajectorySource:
    """One trajectory plus the system it belongs to.

    ``coords`` is ``[T, A, 3]`` in Angstrom and may be a memmap. ``system`` is a
    batch-1 :class:`SystemConditioning` whose atom axis matches ``coords``.
    """

    coords: np.ndarray
    system: SystemConditioning
    frame_interval_ps: float
    temperature_k: float = 300.0
    name: str = ""

    def __post_init__(self) -> None:
        if self.coords.ndim != 3 or self.coords.shape[-1] != 3:
            raise ValueError(f"coords must be [T, A, 3], got {self.coords.shape}")
        if self.system.num_atoms != self.coords.shape[1]:
            raise ValueError(f"system has {self.system.num_atoms} atoms but the trajectory has {self.coords.shape[1]}")
        if self.frame_interval_ps <= 0:
            raise ValueError("frame_interval_ps must be positive")
        if self.system.reference_xyz is None:
            # the first frame is as good a canonical reference as any, and it
            # keeps every window of this trajectory in one consistent frame
            self.system.reference_xyz = torch.from_numpy(np.array(self.coords[0], dtype=np.float32)).unsqueeze(0)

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
        self.seed = seed

        # worst-case window: history span plus the target hop
        if history_spacing == "lag":
            self.max_span = history_len * lag_frames_max
        else:
            self.max_span = (history_len - 1) * history_stride + lag_frames_max
        too_short = [s for s in sources if s.num_frames - self.max_span <= 0]
        if too_short and not drop_short:
            first = too_short[0]
            raise ValueError(
                f"trajectory {first.name or '<unnamed>'} has {first.num_frames} frames, too few for the "
                f"widest window ({self.max_span} frames at lag_frames_max={lag_frames_max}); "
                f"{len(too_short)} of {len(sources)} sources are too short -- lower lag_frames_max "
                f"or pass drop_short=True"
            )
        if too_short:
            # Across a corpus of thousands of trajectories a few short ones are
            # normal (mdCATH replicas range from ~130 to ~450 frames), and
            # aborting the run over them helps nobody.
            keep = {id(s) for s in sources} - {id(s) for s in too_short}
            sources = [s for s in sources if id(s) in keep]
            print(f"[window] dropped {len(too_short)} trajectories shorter than {self.max_span + 1} frames")
            if not sources:
                raise ValueError(f"every trajectory is shorter than the widest window ({self.max_span} frames)")
            self.sources = sources
        self._usable = np.array([s.num_frames - self.max_span for s in sources], dtype=np.int64)
        self.samples_per_epoch = int(self._usable.sum()) if samples_per_epoch is None else int(samples_per_epoch)

    def __len__(self) -> int:
        return self.samples_per_epoch

    def _draw_lag(self, rng: np.random.Generator) -> int:
        lo, hi = self.lag_frames_min, self.lag_frames_max
        if self.lag_sampling == "fixed" or lo == hi:
            return hi
        if self.lag_sampling == "uniform":
            return int(rng.integers(lo, hi + 1))
        return int(round(float(np.exp(rng.uniform(np.log(lo), np.log(hi + 0.999))))))

    def __getitem__(self, index: int) -> dict:
        # Seeded per item so the dataset is reproducible under any DataLoader
        # worker count -- worker-local RNG state is not.
        rng = np.random.default_rng((self.seed, index))
        src_i = int(rng.integers(len(self.sources)))
        src = self.sources[src_i]
        lag = self._draw_lag(rng)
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
    """Collate dataset items into a batch, padding coordinates to the widest system."""
    systems = [sources[item["source_index"]].system for item in batch]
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
