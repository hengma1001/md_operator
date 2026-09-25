"""Sampling-time energy guidance.

The reason this exists rather than a training-loss term: the same steric penalty
in the loss drove its own value down 11x and changed sampled structures not at
all, because it acts on the ``x0`` prediction (a posterior mean, smooth) while
the clashes live in the sample (a draw). These tests pin the properties that
make the guidance version safe to leave on.
"""

from __future__ import annotations

import pytest
import torch

from md_operator.data.features import synthetic_system
from md_operator.evaluation import infer_bonds
from md_operator.guidance import StericGuidance, steric_energy
from md_operator.training.loss import _clash_exclusion


@pytest.fixture
def setup(system):
    sysc = infer_bonds(system, max_dist=3.0, in_place=False)
    return sysc, _clash_exclusion(sysc, 2)


@pytest.mark.unit
def test_energy_is_zero_without_overlap_and_grows_as_atoms_approach(setup):
    sysc, ex = setup
    ref = sysc.reference_xyz
    d = torch.cdist(ref, ref).masked_fill(ex.unsqueeze(0), float("inf"))
    floor = float(d.min())
    assert float(steric_energy(ref, ex, sysc.ref_mask, floor - 0.05)) == pytest.approx(0.0, abs=1e-9)
    near = float(steric_energy(ref, ex, sysc.ref_mask, floor + 0.3))
    far = float(steric_energy(ref, ex, sysc.ref_mask, floor + 0.8))
    assert 0.0 < near < far


@pytest.mark.unit
def test_guidance_separates_overlapping_atoms(setup):
    sysc, ex = setup
    origin = sysc.reference_xyz
    y0 = torch.zeros_like(origin)
    # drag one atom onto a distant, non-bonded partner
    far = int(torch.cdist(origin, origin).masked_fill(ex.unsqueeze(0), -1.0).argmax()) % sysc.num_atoms
    y0[0, far] = origin[0, 0] - origin[0, far]

    g = StericGuidance(system=sysc, origin=origin, excluded=ex, min_dist=3.0, strength=0.1, steps=8, sigma_data=1.0)
    before = float(steric_energy(origin + y0, ex, sysc.ref_mask, 3.0))
    after = float(steric_energy(origin + g(y0, sigma=0.5), ex, sysc.ref_mask, 3.0))
    assert after < before


@pytest.mark.unit
def test_guidance_leaves_clash_free_structures_alone(setup):
    """It must be inert on good geometry, or it would distort the dynamics."""
    sysc, ex = setup
    origin = sysc.reference_xyz
    d = torch.cdist(origin, origin).masked_fill(ex.unsqueeze(0), float("inf"))
    g = StericGuidance(
        system=sysc, origin=origin, excluded=ex, min_dist=float(d.min()) - 0.1, strength=0.1, steps=4, sigma_data=1.0
    )
    y0 = torch.zeros_like(origin)
    assert torch.allclose(g(y0, sigma=0.5), y0, atol=1e-7)


@pytest.mark.unit
def test_guidance_is_capped_per_step(setup):
    """A cap is what keeps guidance a nudge rather than a takeover."""
    sysc, ex = setup
    origin = sysc.reference_xyz
    y0 = torch.zeros_like(origin)
    y0[0, 5] = origin[0, 0] - origin[0, 5]  # a severe overlap
    g = StericGuidance(
        system=sysc, origin=origin, excluded=ex, min_dist=6.0, strength=1e6, steps=1, max_shift=0.25, sigma_data=1.0
    )
    shift = (g(y0, sigma=0.5) - y0).norm(dim=-1).max()
    assert float(shift) <= 0.25 + 1e-5


@pytest.mark.unit
def test_guidance_is_skipped_at_high_noise(setup):
    """The x0 estimate is a broad average up there; its geometry means little."""
    sysc, ex = setup
    origin = sysc.reference_xyz
    y0 = torch.zeros_like(origin)
    y0[0, 5] = origin[0, 0] - origin[0, 5]
    g = StericGuidance(
        system=sysc, origin=origin, excluded=ex, min_dist=6.0, strength=0.1, steps=2, taper=2.0, sigma_data=1.0
    )
    assert torch.equal(g(y0, sigma=100.0), y0)
    assert not torch.equal(g(y0, sigma=0.5), y0)


@pytest.mark.unit
def test_guidance_respects_the_atom_mask():
    sysc = infer_bonds(synthetic_system(6, 4, seed=3), max_dist=3.0, in_place=False)
    sysc.ref_mask = sysc.ref_mask.clone()
    sysc.ref_mask[:, -4:] = False
    ex = _clash_exclusion(sysc, 2)
    origin = sysc.reference_xyz
    y0 = torch.randn_like(origin) * 0.1
    out = StericGuidance(system=sysc, origin=origin, excluded=ex, min_dist=4.0, strength=0.1, steps=2, sigma_data=1.0)(
        y0, sigma=0.5
    )
    assert torch.count_nonzero(out[:, -4:]) == 0
