"""Rigid-body bookkeeping: the part that makes the operator SE(3)-equivariant.

The backbone is a coordinate transformer, not an equivariant network -- it reads
raw ``xyz`` and writes raw ``xyz``. Handing it a molecular-dynamics frame in lab
coordinates would therefore make the prediction depend on where the box happened
to be and how the integrator had rotated the solute, which is physically absurd:
the transition density of MD is invariant under a global rotation/translation of
the whole system.

Rather than rebuild the network as an equivariant one, the propagator sandwiches
it between an exact *canonicalization* and its inverse:

1. :func:`kabsch` finds the rigid motion ``T`` taking the most recent frame onto
   the reference conformer's frame.
2. Every input (history frames, the target) is mapped through ``T``; the network
   runs entirely in that canonical frame.
3. The sampled output is mapped back through ``T⁻¹``.

Because ``T`` is itself equivariant (rotating the input rotates ``T`` the same
way) the composite map is *exactly* SE(3)-equivariant no matter what the network
in the middle does -- see ``tests/test_equivariance.py``. Random-rotation
augmentation, which is what AF3-style all-atom diffusion models normally rely on,
only makes the network approximately equivariant and costs training signal; it is
still available via :func:`random_augment` for ablations.

The one caveat worth stating: Kabsch alignment is discontinuous for structures
whose inertia is degenerate under the reference (a perfectly symmetric molecule),
and the optimal rotation can flip. For proteins -- the target of this package --
that is not a practical concern.
"""

from __future__ import annotations

import torch
from torch import Tensor

__all__ = [
    "Rigid",
    "apply_rigid",
    "invert_rigid",
    "kabsch",
    "masked_centroid",
    "random_augment",
    "random_rotations",
    "rigid_align",
    "rmsd",
]


class Rigid(tuple):
    """A batched rigid motion ``x -> x @ R.transpose(-1, -2) + t``.

    A tuple subclass rather than a dataclass so it unpacks as ``R, t`` and moves
    through ``torch`` collation without a custom handler.
    """

    __slots__ = ()

    def __new__(cls, rot: Tensor, trans: Tensor) -> "Rigid":
        return super().__new__(cls, (rot, trans))

    @property
    def rot(self) -> Tensor:
        return self[0]

    @property
    def trans(self) -> Tensor:
        return self[1]


def masked_centroid(x: Tensor, mask: Tensor) -> Tensor:
    """``[B, A, 3]`` -> ``[B, 1, 3]`` centroid over unmasked atoms only."""
    w = mask.unsqueeze(-1).to(x.dtype)
    return (x * w).sum(dim=-2, keepdim=True) / w.sum(dim=-2, keepdim=True).clamp(min=1e-8)


def kabsch(mobile: Tensor, target: Tensor, weights: Tensor) -> Rigid:
    """Weighted Kabsch: the rigid motion that best maps ``mobile`` onto ``target``.

    ``weights`` is ``[B, A]`` and doubles as the mask (weight 0 == excluded).

    The whole body runs with autocast **off**. Casting the inputs to fp32 is not
    enough on its own: ``einsum`` is autocast-eligible, so under a bf16 region it
    would quietly demote the covariance back to bf16 and hand ``linalg.svd`` a
    dtype it has no CUDA kernel for. Even where a kernel exists, a low-precision
    SVD is a slow-burning source of pose noise.
    """
    with torch.autocast(device_type=mobile.device.type, enabled=False):
        w = weights.unsqueeze(-1).to(torch.float32)
        mobile32, target32 = mobile.float(), target.float()
        denom = w.sum(dim=-2, keepdim=True).clamp(min=1e-8)
        mu = (mobile32 * w).sum(dim=-2, keepdim=True) / denom
        mu_t = (target32 * w).sum(dim=-2, keepdim=True) / denom

        h = torch.einsum("bni,bnj->bij", w * (target32 - mu_t), mobile32 - mu)
        u, _, vh = torch.linalg.svd(h, driver="gesvd" if h.is_cuda else None)
        det = torch.linalg.det(u @ vh)
        ones = torch.ones_like(det)
        rot = u @ torch.diag_embed(torch.stack([ones, ones, det], dim=-1)) @ vh

        trans = mu_t.squeeze(-2) - torch.einsum("bij,bj->bi", rot, mu.squeeze(-2))
    return Rigid(rot.to(mobile.dtype), trans.to(mobile.dtype))


def apply_rigid(rigid: Rigid, x: Tensor) -> Tensor:
    """Apply ``[B]``-batched ``rigid`` to ``[B, ..., 3]`` coordinates."""
    rot, trans = rigid
    lead = x.shape[:-1]
    flat = x.reshape(x.shape[0], -1, 3)
    out = torch.einsum("bij,bnj->bni", rot.to(x.dtype), flat) + trans.to(x.dtype).unsqueeze(1)
    return out.reshape(*lead, 3)


def invert_rigid(rigid: Rigid) -> Rigid:
    rot, trans = rigid
    rot_inv = rot.transpose(-1, -2)
    return Rigid(rot_inv, -torch.einsum("bij,bj->bi", rot_inv, trans))


def rigid_align(mobile: Tensor, target: Tensor, weights: Tensor) -> Tensor:
    """``mobile`` rigidly moved onto ``target`` (the classic superposition)."""
    return apply_rigid(kabsch(mobile, target, weights), mobile)


def rmsd(a: Tensor, b: Tensor, mask: Tensor) -> Tensor:
    """Per-example RMSD over unmasked atoms, with no alignment of its own."""
    w = mask.to(a.dtype)
    sq = ((a - b) ** 2).sum(dim=-1)
    return torch.sqrt((sq * w).sum(dim=-1) / w.sum(dim=-1).clamp(min=1e-8))


def random_rotations(n: int, dtype: torch.dtype, device: torch.device, generator=None) -> Tensor:
    """``[n, 3, 3]`` uniform random rotations via sign-fixed unit quaternions."""
    q = torch.randn((n, 4), dtype=dtype, device=device, generator=generator)
    scale = torch.sqrt((q * q).sum(dim=1))
    signs = torch.where(q[:, 0] < 0, -scale, scale)
    q = q / signs[:, None]
    r, i, j, k = torch.unbind(q, dim=-1)
    two_s = 2.0 / (q * q).sum(dim=-1)
    return torch.stack(
        (
            1 - two_s * (j * j + k * k),
            two_s * (i * j - k * r),
            two_s * (i * k + j * r),
            two_s * (i * j + k * r),
            1 - two_s * (i * i + k * k),
            two_s * (j * k - i * r),
            two_s * (i * k - j * r),
            two_s * (j * k + i * r),
            1 - two_s * (i * i + j * j),
        ),
        dim=-1,
    ).reshape(n, 3, 3)


def random_augment(
    coords: list[Tensor],
    mask: Tensor,
    generator=None,
    translation_scale: float = 1.0,
) -> list[Tensor]:
    """Center on the *first* tensor's centroid, then apply one shared random pose.

    All tensors in ``coords`` receive the identical motion, which is the point:
    a history frame and its target must not be rotated independently or the
    displacement between them becomes meaningless.
    """
    ref = coords[0]
    mean = masked_centroid(ref, mask)
    rot = random_rotations(ref.shape[0], torch.float32, ref.device, generator=generator)
    trans = translation_scale * torch.randn(
        (ref.shape[0], 3), dtype=torch.float32, device=ref.device, generator=generator
    )
    rigid = Rigid(rot, trans)
    return [apply_rigid(rigid, c - mean) for c in coords]
