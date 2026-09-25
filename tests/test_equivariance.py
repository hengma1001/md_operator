"""SE(3) equivariance of the whole propagator, end to end.

This is the property the canonicalization in :mod:`md_operator.frames` exists to
provide, and it holds *exactly* -- to float32 precision -- even though the
network in the middle is an ordinary coordinate transformer with no equivariant
structure of its own.
"""

from __future__ import annotations

import pytest
import torch

from md_operator.model import FlowOperator
from md_operator.model.geometry import kabsch, random_rotations, rigid_align, rmsd
from md_operator.rollout import propagate, rollout


def _pose(batch: int = 1):
    rot = random_rotations(batch, torch.float32, torch.device("cpu"))
    trans = torch.tensor([[-4.0, 9.0, 2.5]]).expand(batch, 3)
    return rot, trans


def _move(x: torch.Tensor, rot: torch.Tensor, trans: torch.Tensor) -> torch.Tensor:
    shape = x.shape
    flat = x.reshape(shape[0], -1, 3)
    return (torch.einsum("bij,bnj->bni", rot, flat) + trans[:, None, :]).reshape(shape)


@pytest.mark.unit
def test_one_step_is_equivariant(model, system):
    flow = FlowOperator(model)
    hist = torch.randn(1, 2, system.num_atoms, 3) * 2.0
    rot, trans = _pose()
    kw = dict(lag_ps=25.0, steps=4, sampler="heun")

    a = propagate(flow, system, hist, generator=torch.Generator().manual_seed(1), **kw)
    b = propagate(flow, system, _move(hist, rot, trans), generator=torch.Generator().manual_seed(1), **kw)
    assert torch.allclose(_move(a, rot, trans), b, atol=1e-3)


@pytest.mark.unit
def test_rollout_is_equivariant(model, system):
    flow = FlowOperator(model)
    hist = torch.randn(1, 2, system.num_atoms, 3) * 2.0
    rot, trans = _pose()
    kw = dict(n_steps=3, lag_ps=25.0, steps=3)

    a = rollout(flow, system, hist, generator=torch.Generator().manual_seed(2), **kw)
    b = rollout(flow, system, _move(hist, rot, trans), generator=torch.Generator().manual_seed(2), **kw)
    moved = _move(a.frames.reshape(1, -1, 3), rot, trans).reshape_as(a.frames)
    assert torch.allclose(moved, b.frames, atol=2e-3)


@pytest.mark.unit
def test_translation_alone_leaves_the_prediction_unchanged_up_to_that_translation(model, system):
    flow = FlowOperator(model)
    hist = torch.randn(1, 2, system.num_atoms, 3) * 2.0
    shift = torch.tensor([[100.0, -50.0, 25.0]])
    kw = dict(lag_ps=10.0, steps=3)
    a = propagate(flow, system, hist, generator=torch.Generator().manual_seed(5), **kw)
    b = propagate(flow, system, hist + shift[:, None, :], generator=torch.Generator().manual_seed(5), **kw)
    assert torch.allclose(a + shift[:, None, :], b, atol=1e-3)


@pytest.mark.unit
def test_kabsch_recovers_a_known_rigid_motion(system):
    x = system.reference_xyz
    rot, trans = _pose()
    y = _move(x, rot, trans)
    found = kabsch(x, y, system.ref_mask.float())
    assert torch.allclose(found.rot, rot, atol=1e-4)
    assert torch.allclose(found.trans, trans, atol=1e-3)


@pytest.mark.unit
def test_rigid_align_removes_pose_but_not_conformation(system):
    x = system.reference_xyz
    rot, trans = _pose()
    noisy = _move(x, rot, trans) + 0.05 * torch.randn_like(x)
    aligned = rigid_align(noisy, x, system.ref_mask.float())
    assert float(rmsd(aligned, x, system.ref_mask.float())) < 0.15


@pytest.mark.unit
def test_random_augment_moves_every_tensor_identically(system):
    """The ablation path: history and target must share one random pose."""
    from md_operator.model.geometry import random_augment

    hist = torch.randn(2, 2, system.num_atoms, 3)
    target = hist[:, -1] + 0.3 * torch.randn(2, system.num_atoms, 3)
    mask = system.ref_mask.expand(2, -1)

    moved_hist, moved_target = random_augment([hist[:, -1], target], mask, torch.Generator().manual_seed(0))
    # the relative geometry survives, so internal distances are unchanged ...
    before = torch.linalg.norm(target - hist[:, -1], dim=-1)
    after = torch.linalg.norm(moved_target - moved_hist, dim=-1)
    assert torch.allclose(before, after, atol=1e-4)
    # ... while the absolute pose does not
    assert not torch.allclose(moved_hist, hist[:, -1], atol=1e-2)
