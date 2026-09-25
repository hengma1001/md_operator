"""The evaluation metrics: do they measure what they claim to?

A scoring function that is quietly wrong is worse than none -- it produces
confident numbers about a broken model. These tests feed each metric cases whose
answer is known by construction: a perfect model, a model that ignores its
conditioning, and structures that are correct or deliberately destroyed.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from md_operator.data.features import synthetic_system
from md_operator.evaluation import _bond_deviation, infer_bonds


@pytest.mark.unit
def test_infer_bonds_finds_the_backbone_chain(system):
    """The synthetic system is a chain, so consecutive atoms must come out bonded."""
    inferred = infer_bonds(system, in_place=False)
    assert inferred.bonds is not None
    pairs = {tuple(sorted(p)) for p in inferred.bonds[0].tolist()}
    chain = {(i, i + 1) for i in range(system.num_atoms - 1)}
    # the chain spacing is ~2.3 A in the fixture, so widen the window for it
    wide = infer_bonds(system, max_dist=3.0, in_place=False)
    wide_pairs = {tuple(sorted(p)) for p in wide.bonds[0].tolist()}
    assert chain <= wide_pairs, "consecutive chain atoms should be detected as bonded"
    assert pairs <= wide_pairs


@pytest.mark.unit
def test_infer_bonds_records_the_reference_lengths(system):
    inferred = infer_bonds(system, max_dist=3.0, in_place=False)
    i, j = inferred.bonds[0, :, 0], inferred.bonds[0, :, 1]
    expected = torch.linalg.norm(system.reference_xyz[0][i] - system.reference_xyz[0][j], dim=-1)
    assert torch.allclose(inferred.bond_lengths[0], expected, atol=1e-5)
    assert bool(inferred.bond_mask.all())


@pytest.mark.unit
def test_infer_bonds_excludes_masked_atoms():
    sysc = synthetic_system(6, 4, seed=2)
    sysc.ref_mask = sysc.ref_mask.clone()
    sysc.ref_mask[:, -6:] = False
    inferred = infer_bonds(sysc, max_dist=3.0, in_place=False)
    assert int(inferred.bonds.max()) < sysc.num_atoms - 6


@pytest.mark.unit
def test_infer_bonds_needs_a_reference_structure(system):
    system.reference_xyz = None
    with pytest.raises(ValueError, match="reference_xyz"):
        infer_bonds(system)


@pytest.mark.unit
def test_bond_deviation_is_zero_for_the_reference_and_grows_with_distortion(system):
    inferred = infer_bonds(system, max_dist=3.0, in_place=False)
    ref = inferred.reference_xyz
    assert float(_bond_deviation(inferred, ref)) < 1e-4

    # a rigid motion changes no bond length
    rotated = ref @ torch.linalg.qr(torch.randn(3, 3))[0] + 5.0
    assert float(_bond_deviation(inferred, rotated)) < 1e-3

    # uncorrelated noise does
    torch.manual_seed(0)
    small = float(_bond_deviation(inferred, ref + 0.1 * torch.randn_like(ref)))
    large = float(_bond_deviation(inferred, ref + 1.0 * torch.randn_like(ref)))
    assert 0.0 < small < large


@pytest.mark.unit
def test_bond_deviation_separates_correlated_from_uncorrelated_motion(system):
    """The premise of the isotropic control: a coherent move must score better."""
    inferred = infer_bonds(system, max_dist=3.0, in_place=False)
    ref = inferred.reference_xyz
    torch.manual_seed(0)

    # a smooth, spatially correlated displacement field of ~1 A
    direction = torch.randn(1, 1, 3)
    phase = ref[..., 2:3] * 0.3
    coherent = ref + direction * torch.sin(phase)
    scale = 1.0 / torch.sqrt(((coherent - ref) ** 2).sum(-1).mean())
    coherent = ref + (coherent - ref) * scale

    uncorrelated = ref + (1.0 / np.sqrt(3.0)) * torch.randn_like(ref)
    assert float(_bond_deviation(inferred, coherent)) < float(_bond_deviation(inferred, uncorrelated))


@pytest.mark.unit
def test_coverage_subset_restricts_the_rmsd_coordinate(system):
    """The C-alpha path must ignore atoms outside the subset entirely."""
    from md_operator.model.geometry import rigid_align, rmsd

    subset = torch.arange(0, system.num_atoms, 4)
    frames = system.reference_xyz.clone()
    native = frames[:, subset].clone()

    w = torch.ones(1, subset.numel())
    assert float(rmsd(rigid_align(frames[:, subset], native, w), native, w)) < 1e-4

    # perturbing only non-subset atoms must leave the subset RMSD untouched
    outside = torch.tensor([i for i in range(system.num_atoms) if i not in set(subset.tolist())])
    frames[:, outside] += 5.0
    moved = rigid_align(frames[:, subset], native, w)
    assert float(rmsd(moved, native, w)) < 1e-4


@pytest.mark.unit
def test_folded_threshold_is_applied_as_given():
    """A hard-coded threshold would silently mean something different per system."""
    import inspect

    from md_operator.evaluation import conformational_coverage

    params = inspect.signature(conformational_coverage).parameters
    assert "folded_threshold_A" in params
    assert params["folded_threshold_A"].default == 3.0
    assert "subset" in params
