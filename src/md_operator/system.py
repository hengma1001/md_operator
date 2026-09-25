"""The time-independent side of the problem: what molecule are we propagating?

Everything in here is a pure function of the topology and the reference conformer
-- it does not change from frame to frame or from lag to lag -- so it is built
once per system and replayed for every step of every trajectory. Keeping it in
one container (rather than as twenty loose kwargs, which is how the reference
denoiser takes it) is what makes the rollout loop and the dataset readable.

Two ways to fill it:

* :meth:`SystemConditioning.from_esmfold2_cache` reads the conditioning that
  ``mol-ensemble-gen featurize-cache`` already writes -- a real ESMFold2 trunk
  forward, which is much richer than anything this package could synthesize, and
  free if that cache exists.
* :func:`md_operator.data.features.from_mdtraj_topology` builds the atom-level
  features from a topology directly and leaves the token-level ones to the
  in-package :class:`~md_operator.model.conditioning.TopologyEncoder`.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path

import torch
from torch import Tensor

__all__ = ["SystemConditioning"]


@dataclass
class SystemConditioning:
    """Per-system conditioning tensors, batch-first.

    ``A`` is the padded atom count, ``L`` the token (residue) count. Atom-level
    fields are required; token-level ones may be ``None``, in which case the
    propagator's :class:`TopologyEncoder` synthesizes them from ``restype`` and
    the index fields.
    """

    # --- atom level (required) ------------------------------------------------
    ref_pos: Tensor  # [B, A, 3] reference conformer, in its own local frame
    ref_charge: Tensor  # [B, A]
    ref_mask: Tensor  # [B, A] True for real atoms
    ref_element: Tensor  # [B, A, 128] one-hot atomic number
    ref_atom_name_chars: Tensor  # [B, A, 4, 64] one-hot PDB atom-name characters
    ref_space_uid: Tensor  # [B, A] residue id shared by atoms of one residue
    tok_idx: Tensor  # [B, A] atom -> token index

    # --- token level (from a trunk cache, or synthesized) ---------------------
    s_inputs: Tensor | None = None  # [B, L, c_s_inputs]
    z_trunk: Tensor | None = None  # [B, L, L, c_z]
    relative_position_encoding: Tensor | None = None  # [B, L, L, c_z]
    token_attention_mask: Tensor | None = None  # [B, L]

    # --- token metadata (needed only when synthesizing the above) -------------
    restype: Tensor | None = None  # [B, L] residue type ids
    residue_index: Tensor | None = None  # [B, L]
    asym_id: Tensor | None = None  # [B, L] chain id
    entity_id: Tensor | None = None  # [B, L]
    sym_id: Tensor | None = None  # [B, L]

    #: ``[B, A, 3]`` global reference coordinates in Angstrom -- typically the
    #: first frame of the trajectory, or the deposited structure. Used *only* to
    #: define the canonical frame (see :mod:`md_operator.frames`); when it is
    #: absent the frame falls back to principal axes, which is equivariant but
    #: less stable for near-spherical systems.
    reference_xyz: Tensor | None = None

    # --- optional extras ------------------------------------------------------
    #: Covalent bonds as ``[B, n_bonds, 2]`` atom indices, with ``bond_mask``
    #: marking real entries. Only used by the bonded-geometry auxiliary loss.
    bonds: Tensor | None = None
    bond_mask: Tensor | None = None
    #: ``[B, n_bonds]`` equilibrium bond lengths in Angstrom, if known.
    bond_lengths: Tensor | None = None

    # ---------------------------------------------------------------- shapes --
    @property
    def batch_size(self) -> int:
        return int(self.ref_pos.shape[0])

    @property
    def num_atoms(self) -> int:
        return int(self.ref_pos.shape[1])

    @property
    def num_tokens(self) -> int:
        """Token count, from whichever token-level field is present."""
        if self.s_inputs is not None:
            return int(self.s_inputs.shape[1])
        if self.restype is not None:
            return int(self.restype.shape[1])
        return int(self.tok_idx.max().item()) + 1

    @property
    def device(self) -> torch.device:
        return self.ref_pos.device

    # ------------------------------------------------------------- transforms --
    def _map(self, fn) -> "SystemConditioning":
        kw = {}
        for f in fields(self):
            v = getattr(self, f.name)
            kw[f.name] = fn(v) if isinstance(v, Tensor) else v
        return SystemConditioning(**kw)

    def to(self, device=None, dtype=None) -> "SystemConditioning":
        """Move to a device; ``dtype`` retypes floating-point fields only."""

        def _move(t: Tensor) -> Tensor:
            t = t.to(device) if device is not None else t
            if dtype is not None and t.is_floating_point():
                t = t.to(dtype)
            return t

        return self._map(_move)

    def copy(self) -> "SystemConditioning":
        """A new container over the same tensors -- fields can be reassigned freely."""
        return self._map(lambda t: t)

    def expand(self, n: int) -> "SystemConditioning":
        """Repeat a batch-1 system ``n`` times, for drawing ``n`` samples at once."""
        if self.batch_size != 1:
            raise ValueError(f"expand() needs a batch-1 system, got batch {self.batch_size}")
        return self._map(lambda t: t.expand(n, *t.shape[1:]) if t.shape[0] == 1 else t)

    def atom_mask_float(self) -> Tensor:
        return self.ref_mask.to(torch.float32)

    # ------------------------------------------------------------------ io ----
    @classmethod
    def from_tensors(cls, d: dict) -> "SystemConditioning":
        """Build from a dict, ignoring keys this container does not model."""
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in known and v is not None})

    @classmethod
    def from_esmfold2_cache(
        cls,
        cache_dir: str | Path,
        domain: str,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> "SystemConditioning":
        """Load ``<cache_dir>/<domain>/conditioning.pt`` written by mol_ensemble_gen.

        That cache stores the exact kwargs ESMFold2 hands its diffusion module,
        captured from one real trunk forward, with the float tensors downcast to
        fp16 on disk -- hence the retype on the way in.
        """
        path = Path(cache_dir) / domain / "conditioning.pt"
        if not path.exists():
            raise FileNotFoundError(f"no ESMFold2 conditioning cache at {path}")
        # weights_only=True refuses to unpickle arbitrary objects: a checkpoint is
        # a file from elsewhere, and the cache holds nothing but tensors anyway.
        raw = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(raw, dict):
            raise TypeError(f"{path} does not hold a tensor dict (got {type(raw).__name__})")
        sysc = cls.from_tensors(raw)
        return sysc.to(device=device, dtype=dtype)

    def save(self, path: str | Path) -> None:
        payload = {f.name: getattr(self, f.name) for f in fields(self) if getattr(self, f.name) is not None}
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, path)

    @classmethod
    def load(cls, path: str | Path, device: str | torch.device = "cpu") -> "SystemConditioning":
        raw = torch.load(path, map_location=device, weights_only=True)
        return cls.from_tensors(raw)

    # -------------------------------------------------------------- checking --
    def validate(self, c_s_inputs: int | None = None, c_z: int | None = None) -> None:
        """Raise if shapes are inconsistent. Cheap, and worth calling once."""
        b, a = self.ref_pos.shape[0], self.ref_pos.shape[1]
        expect = {
            "ref_pos": (b, a, 3),
            "ref_charge": (b, a),
            "ref_mask": (b, a),
            "ref_element": (b, a, 128),
            "ref_atom_name_chars": (b, a, 4, 64),
            "ref_space_uid": (b, a),
            "tok_idx": (b, a),
        }
        for name, shape in expect.items():
            got = tuple(getattr(self, name).shape)
            if got != shape:
                raise ValueError(f"{name}: expected shape {shape}, got {got}")
        n_tok = self.num_tokens
        if self.s_inputs is not None:
            if self.s_inputs.shape[:2] != (b, n_tok):
                raise ValueError(f"s_inputs: expected leading shape {(b, n_tok)}, got {tuple(self.s_inputs.shape)}")
            if c_s_inputs is not None and self.s_inputs.shape[-1] != c_s_inputs:
                raise ValueError(f"s_inputs width {self.s_inputs.shape[-1]} != model c_s_inputs {c_s_inputs}")
        for name in ("z_trunk", "relative_position_encoding"):
            z = getattr(self, name)
            if z is None:
                continue
            if z.shape[:3] != (b, n_tok, n_tok):
                raise ValueError(f"{name}: expected leading shape {(b, n_tok, n_tok)}, got {tuple(z.shape)}")
            if c_z is not None and z.shape[-1] != c_z:
                raise ValueError(f"{name} width {z.shape[-1]} != model c_z {c_z}")
        if int(self.tok_idx.max().item()) >= n_tok:
            raise ValueError(f"tok_idx reaches token {int(self.tok_idx.max().item())} but only {n_tok} tokens exist")
