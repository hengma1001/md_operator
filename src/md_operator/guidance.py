"""Energy guidance at sampling time.

Auxiliary geometry terms in the training loss act on the model's ``x0``
prediction, which is a posterior *mean* -- smooth by construction, with atomic
detail averaged out. The defects that matter live in the *sample*, which is a
draw. Measured on a trained BBA model, the steric penalty reads 0.0096 on the
``x0`` prediction at the training median noise level and 0.0332 on the ODE
sample; training against the former drove it down 11x and changed the latter not
at all (see ``docs/training_scheme.md`` section 8).

So the correction has to be applied where the defect is. That is what this
module does: during the ODE, after each denoising step, the ``x0`` estimate is
pushed a short way down the gradient of an energy, so the trajectory is steered
toward structures that satisfy it. Nothing is retrained.

This is guidance, not a Metropolis correction: it biases sampling toward low
energy without any claim to target the Boltzmann distribution exactly. It is the
tractable half of what :mod:`md_operator.evaluation` shows is needed -- an exact
correction would additionally require a proposal density that a flow-matching
model does not have.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from .system import SystemConditioning

__all__ = ["StericGuidance", "steric_energy"]


def steric_energy(structure: Tensor, excluded: Tensor, mask: Tensor, min_dist: float) -> Tensor:
    """One-sided harmonic on non-bonded pairs closer than ``min_dist``.

    Identical in form to the training-time penalty, so a like-for-like
    comparison of "same term in the loss" against "same term as guidance" is
    exactly that.
    """
    d = torch.cdist(structure, structure)
    viol = (min_dist - d).clamp(min=0.0)
    keep = mask.bool()
    if excluded.dim() == 2:
        excluded = excluded.unsqueeze(0)
    pair_ok = keep.unsqueeze(-1) & keep.unsqueeze(-2) & ~excluded
    viol = viol * pair_ok.to(viol.dtype)
    return (viol**2).sum(dim=(-1, -2)) / 2.0


@dataclass
class StericGuidance:
    """Steer an ODE step away from atomic overlap.

    Call it with ``(y0, sigma)`` and it returns a corrected ``y0``. ``origin``
    is the conditioning frame in the same canonical coordinates the sampler
    works in, so ``origin + y0`` is the structure whose geometry is judged.

    ``strength`` is in Angstrom per unit of the energy gradient; the correction
    is additionally capped at ``max_shift`` Angstrom per step so guidance can
    nudge the trajectory but never seize it. ``taper`` restricts guidance to
    ``sigma <= taper * sigma_data``: at high noise the ``x0`` estimate is a broad
    average whose geometry means little, and pushing on it wastes the budget.
    """

    system: SystemConditioning
    origin: Tensor
    excluded: Tensor
    min_dist: float = 2.3
    strength: float = 0.05
    steps: int = 2
    max_shift: float = 0.25
    taper: float = 2.0
    sigma_data: float = 6.0

    def __call__(self, y0: Tensor, sigma: float) -> Tensor:
        if sigma > self.taper * self.sigma_data:
            return y0
        mask = self.system.ref_mask
        out = y0
        for _ in range(self.steps):
            with torch.enable_grad():
                cur = out.detach().requires_grad_(True)
                energy = steric_energy(self.origin + cur, self.excluded, mask, self.min_dist)
                (grad,) = torch.autograd.grad(energy.sum(), cur)
            shift = -self.strength * grad
            norm = shift.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            shift = shift * (norm.clamp(max=self.max_shift) / norm)
            out = (out + shift).detach()
        return out * mask.unsqueeze(-1).to(out.dtype)
