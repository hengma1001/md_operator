"""Running the operator forward: one step, and many steps autoregressively.

A rollout is just ``G_tau`` applied repeatedly, with the generated frame pushed
onto the history buffer. Two things make it behave:

* The history buffer is spaced by ``tau``, matching how the model was trained
  (see :class:`~md_operator.data.trajectory.WindowDataset`), so the velocity
  channel means the same thing on step 1000 as it did in training.
* Every step re-derives the canonical frame from the reference structure, so
  global pose cannot drift: an accumulating rotation is impossible by
  construction rather than merely unlikely.

What a rollout cannot promise is long-time accuracy. Autoregressive emulators
compound their own error, and a learned propagator has no energy function
pulling it back onto the physical manifold. :func:`rollout` therefore reports
diagnostics -- bond-length drift, displacement per step -- next to the frames, so
divergence is visible rather than inferred from a picture afterwards.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import Tensor

from .config import MDOperatorConfig
from .frames import decode_target, encode_window
from .model.flow import FlowOperator
from .system import SystemConditioning

__all__ = ["RolloutResult", "propagate", "rollout", "seed_history"]


def seed_history(frame: Tensor, history_len: int) -> Tensor:
    """``[B, A, 3]`` -> ``[B, K, A, 3]`` by repetition -- a zero-velocity cold start.

    Repeating the frame tells the model the system is momentarily at rest, which
    is wrong but unbiased: it does not invent a direction of motion. If a real
    short history exists, pass it instead -- the first few steps are noticeably
    better when the velocity channel is real.
    """
    return frame.unsqueeze(1).expand(frame.shape[0], history_len, *frame.shape[1:]).contiguous()


@dataclass
class RolloutResult:
    """Generated frames plus the diagnostics worth looking at before believing them."""

    frames: Tensor  # [B, n_steps, A, 3] in Angstrom, lab frame
    lag_ps: float
    #: RMS deviation of bonded distances from their reference values, per step.
    bond_drift: Tensor | None = None
    #: RMS per-atom displacement between consecutive generated frames.
    step_displacement: Tensor | None = None
    meta: dict = field(default_factory=dict)

    @property
    def times_ps(self) -> Tensor:
        return torch.arange(1, self.frames.shape[1] + 1, dtype=torch.float32) * self.lag_ps


@torch.no_grad()
def propagate(
    flow: FlowOperator,
    system: SystemConditioning,
    history: Tensor,
    *,
    lag_ps: float | Tensor,
    temperature_k: float | Tensor | None = None,
    config: MDOperatorConfig | None = None,
    guidance_spec: dict | None = None,
    **sample_kwargs,
) -> Tensor:
    """One step of the operator: ``[B, K, A, 3]`` history -> ``[B, A, 3]`` next frame.

    ``guidance_spec`` turns on sampling-time energy guidance; its keys are the
    fields of :class:`~md_operator.guidance.StericGuidance` other than the ones
    derived here from the window.
    """
    cfg = config or flow.module.config
    mask = system.ref_mask.bool()
    state, _, transform = encode_window(history, None, mask, cfg, system.reference_xyz)
    if guidance_spec is not None:
        from .guidance import StericGuidance
        from .model.geometry import apply_rigid
        from .training.loss import _clash_exclusion

        spec = dict(guidance_spec)
        excluded = spec.pop("excluded", None)
        if excluded is None:
            excluded = _clash_exclusion(system, spec.pop("exclusion_bonds", 2))
        sample_kwargs["guidance"] = StericGuidance(
            system=system,
            origin=apply_rigid(transform, history[:, -1]),
            excluded=excluded,
            sigma_data=cfg.sigma_data,
            **spec,
        )
    y = flow.sample(
        system,
        state,
        lag_ps=torch.as_tensor(lag_ps, dtype=torch.float32, device=history.device).reshape(-1),
        temperature_k=(
            None
            if temperature_k is None
            else torch.as_tensor(temperature_k, dtype=torch.float32, device=history.device).reshape(-1)
        ),
        **sample_kwargs,
    )
    return decode_target(y, history, transform, mask, cfg)


def _bond_rms(system: SystemConditioning, frame: Tensor) -> Tensor | None:
    if system.bonds is None or system.bond_lengths is None:
        return None
    i, j = system.bonds[..., 0], system.bonds[..., 1]
    left = torch.gather(frame, 1, i.unsqueeze(-1).expand(-1, -1, 3))
    right = torch.gather(frame, 1, j.unsqueeze(-1).expand(-1, -1, 3))
    dist = torch.linalg.norm(left - right, dim=-1)
    w = (system.bond_mask if system.bond_mask is not None else torch.ones_like(dist)).to(dist.dtype)
    err = (dist - system.bond_lengths) ** 2
    return torch.sqrt((err * w).sum(dim=-1) / w.sum(dim=-1).clamp(min=1e-8))


@torch.no_grad()
def rollout(
    flow: FlowOperator,
    system: SystemConditioning,
    initial_history: Tensor,
    *,
    n_steps: int,
    lag_ps: float,
    temperature_k: float | None = None,
    config: MDOperatorConfig | None = None,
    generator: torch.Generator | None = None,
    callback=None,
    **sample_kwargs,
) -> RolloutResult:
    """Generate ``n_steps`` frames autoregressively at a fixed lag.

    ``initial_history`` is ``[B, K, A, 3]`` ordered oldest-to-newest; use
    :func:`seed_history` if only one frame is available. ``callback(i, frame)``
    runs after each step, which is the hook for streaming frames to disk instead
    of holding a long trajectory in memory.
    """
    cfg = config or flow.module.config
    if initial_history.shape[1] != cfg.history_len:
        raise ValueError(f"initial_history has {initial_history.shape[1]} frames, need {cfg.history_len}")

    history = initial_history.clone()
    frames, bond_drift, step_disp = [], [], []
    mask = system.ref_mask.to(torch.float32)

    for i in range(n_steps):
        nxt = propagate(
            flow,
            system,
            history,
            lag_ps=lag_ps,
            temperature_k=temperature_k,
            config=cfg,
            generator=generator,
            **sample_kwargs,
        )
        d = nxt - history[:, -1]
        step_disp.append(torch.sqrt(((d**2).sum(-1) * mask).sum(-1) / mask.sum(-1).clamp(min=1e-8)))
        bd = _bond_rms(system, nxt)
        if bd is not None:
            bond_drift.append(bd)
        frames.append(nxt)
        history = torch.cat([history[:, 1:], nxt.unsqueeze(1)], dim=1)
        if callback is not None:
            callback(i, nxt)

    return RolloutResult(
        frames=torch.stack(frames, dim=1),
        lag_ps=float(lag_ps),
        bond_drift=torch.stack(bond_drift, dim=1) if bond_drift else None,
        step_displacement=torch.stack(step_disp, dim=1),
        meta={"n_steps": n_steps, "temperature_k": temperature_k, **sample_kwargs},
    )
