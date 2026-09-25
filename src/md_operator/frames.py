"""The I/O contract of the operator: lab coordinates in, lab coordinates out.

Between those two ends everything happens in a *canonical frame* attached to the
system, and in a target parameterization (displacement or absolute) chosen by the
config. Three functions cover the whole round trip:

* :func:`canonical_transform` -- the rigid motion into the canonical frame.
* :func:`encode_window` -- history + target -> ``(state, y)`` for training.
* :func:`decode_target` -- a sampled ``y`` -> the next structure.

``encode_window`` also superposes the window onto its conditioning frame, which
is what makes the operator model *conformational* dynamics rather than the
tumbling of the solute in its box (see ``MDOperatorConfig.superpose_window``).
A consequence worth stating plainly: the generated trajectory is expressed in the
frame of the structure it started from, with global rotation and translation
projected out. That is the standard convention for an MD emulator, and it means
:func:`decode_target` inverts :func:`encode_window` only up to a rigid motion.

Keeping them together (rather than inlining the arithmetic in the trainer and
again in the rollout) is what guarantees the two agree. A sign error here would
not crash anything; it would just quietly train an emulator that rolls out into
nonsense, which is the worst failure mode available.
"""

from __future__ import annotations

import torch
from torch import Tensor

from .config import MDOperatorConfig
from .model.geometry import Rigid, apply_rigid, invert_rigid, kabsch, masked_centroid

__all__ = [
    "build_state_features",
    "canonical_transform",
    "decode_target",
    "encode_window",
    "principal_axis_frame",
]


def principal_axis_frame(x: Tensor, mask: Tensor) -> Rigid:
    """A canonical frame from the inertia tensor, with signs fixed by third moments.

    Used when no reference structure is available. The eigenvectors of the
    (mass-less) inertia tensor rotate with the structure, so the frame is
    equivariant; their *signs* are not determined by the eigendecomposition, so
    each axis is flipped to make the third moment along it non-negative. That is
    a deterministic, equivariant tie-break everywhere except on the measure-zero
    set where a third moment is exactly zero or two eigenvalues coincide.
    """
    w = mask.unsqueeze(-1).to(torch.float32)
    mu = masked_centroid(x.float(), mask)
    xc = (x.float() - mu) * w
    # autocast off for the same reason as in kabsch: eigh has no bf16 kernel
    with torch.autocast(device_type=x.device.type, enabled=False):
        cov = torch.einsum("bni,bnj->bij", xc, xc) / w.sum(dim=-2, keepdim=True).clamp(min=1e-8)
        _, vecs = torch.linalg.eigh(cov)  # ascending eigenvalues
        vecs = vecs.flip(-1)  # major axis first
        proj = torch.einsum("bni,bij->bnj", xc, vecs)
        skew = (proj**3).sum(dim=1)
        signs = torch.where(skew < 0, -torch.ones_like(skew), torch.ones_like(skew))
        vecs = vecs * signs.unsqueeze(1)
        # keep it a proper rotation
        det = torch.linalg.det(vecs)
        vecs = torch.cat([vecs[..., :2], vecs[..., 2:] * det[:, None, None]], dim=-1)
    rot = vecs.transpose(-1, -2)  # rows are the canonical axes
    return Rigid(rot, -torch.einsum("bij,bj->bi", rot, mu.squeeze(-2)))


def canonical_transform(x_last: Tensor, reference_xyz: Tensor | None, mask: Tensor) -> Rigid:
    """The rigid motion taking the most recent frame into the canonical frame.

    With a reference structure this is plain Kabsch superposition onto it, which
    is stable and interpretable. Without one it falls back to principal axes.
    Either way the map is equivariant -- rotate the input and the transform
    absorbs the rotation -- which is what makes the whole propagator exactly
    SE(3)-equivariant regardless of the network in the middle.
    """
    if reference_xyz is None:
        return principal_axis_frame(x_last, mask)
    # Centre the reference so the canonical frame sits at the origin, matching
    # what the principal-axis fallback does. Trajectory coordinates carry the
    # simulation box's offset -- tens of Angstrom -- and feeding that to the
    # network as a position channel would swamp the structure it encodes.
    centred = reference_xyz - masked_centroid(reference_xyz, mask)
    return kabsch(x_last, centred, mask.to(x_last.dtype))


def build_state_features(history_canonical: Tensor, config: MDOperatorConfig) -> Tensor:
    """``[B, K, A, 3]`` canonical-frame history -> ``[B, A, 3K]`` network input.

    Channel 0 is the current position; the remaining channels are successive
    backward differences, i.e. a finite-difference velocity and, for longer
    histories, acceleration and beyond. Positions and differences are scaled
    separately because they differ by more than an order of magnitude.
    """
    k = history_canonical.shape[1]
    if k != config.history_len:
        raise ValueError(f"history has {k} frames, config.history_len is {config.history_len}")
    channels = [history_canonical[:, -1] / config.state_position_scale]
    for i in range(1, k):
        delta = history_canonical[:, -i] - history_canonical[:, -i - 1]
        channels.append(delta / config.state_velocity_scale)
    return torch.cat(channels, dim=-1)


def encode_window(
    history: Tensor,
    target: Tensor | None,
    mask: Tensor,
    config: MDOperatorConfig,
    reference_xyz: Tensor | None = None,
) -> tuple[Tensor, Tensor | None, Rigid]:
    """Lab-frame window -> ``(state, y, transform)``.

    ``history`` is ``[B, K, A, 3]`` ordered oldest-to-newest and ``target`` is
    ``[B, A, 3]`` (or ``None`` at sampling time, when there is nothing to encode).
    All coordinates are Angstrom.
    """
    last = history[:, -1]
    if config.superpose_window:
        # Project out global tumbling and diffusion by superposing every frame of
        # the window onto the conditioning frame. Without this the target is
        # dominated by rigid-body motion, which is isotropic and unpredictable,
        # and the conformational change -- the learnable part -- is a small
        # perturbation on top of it.
        weights = mask.to(history.dtype)
        aligned = [
            apply_rigid(kabsch(history[:, i], last, weights), history[:, i]) for i in range(history.shape[1] - 1)
        ]
        history = torch.stack([*aligned, last], dim=1)
        if target is not None:
            target = apply_rigid(kabsch(target, last, weights), target)

    transform = canonical_transform(last, reference_xyz, mask)
    b, k = history.shape[:2]
    hist_can = apply_rigid(transform, history.reshape(b, k * history.shape[2], 3)).reshape_as(history)
    state = build_state_features(hist_can, config)

    y = None
    if target is not None:
        tgt_can = apply_rigid(transform, target)
        y = tgt_can - hist_can[:, -1] if config.target == "displacement" else tgt_can
        y = y * mask.unsqueeze(-1).to(y.dtype)
    return state, y, transform


def decode_target(
    y: Tensor,
    history: Tensor,
    transform: Rigid,
    mask: Tensor,
    config: MDOperatorConfig,
) -> Tensor:
    """A sampled target ``y`` -> the next structure, back in lab coordinates."""
    if config.target == "displacement":
        last_can = apply_rigid(transform, history[:, -1])
        next_can = last_can + y
    else:
        next_can = y
    out = apply_rigid(invert_rigid(transform), next_can)
    keep = mask.unsqueeze(-1).to(out.dtype)
    # padded atoms keep their previous coordinates rather than collapsing to zero
    return out * keep + history[:, -1] * (1.0 - keep)
