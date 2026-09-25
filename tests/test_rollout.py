"""Autoregressive rollout: shapes, diagnostics, and the buffer bookkeeping."""

from __future__ import annotations

import pytest
import torch

from md_operator.model import FlowOperator
from md_operator.rollout import propagate, rollout, seed_history


@pytest.mark.unit
def test_seed_history_is_a_zero_velocity_start(system):
    frame = torch.randn(2, system.num_atoms, 3)
    hist = seed_history(frame, 3)
    assert hist.shape == (2, 3, system.num_atoms, 3)
    assert torch.equal(hist[:, 0], hist[:, -1])


@pytest.mark.unit
def test_rollout_shape_and_diagnostics(model, system):
    flow = FlowOperator(model)
    hist = seed_history(system.reference_xyz, model.config.history_len)
    result = rollout(flow, system, hist, n_steps=4, lag_ps=20.0, steps=3)

    assert result.frames.shape == (1, 4, system.num_atoms, 3)
    assert torch.isfinite(result.frames).all()
    assert result.step_displacement.shape == (1, 4)
    assert result.bond_drift is not None and result.bond_drift.shape == (1, 4)
    assert torch.allclose(result.times_ps, torch.tensor([20.0, 40.0, 60.0, 80.0]))


@pytest.mark.unit
def test_rollout_calls_back_once_per_step(model, system):
    flow = FlowOperator(model)
    seen = []
    rollout(
        flow,
        system,
        seed_history(system.reference_xyz, 2),
        n_steps=3,
        lag_ps=10.0,
        steps=2,
        callback=lambda i, f: seen.append((i, f.shape)),
    )
    assert [i for i, _ in seen] == [0, 1, 2]


@pytest.mark.unit
def test_rollout_rejects_a_history_of_the_wrong_depth(model, system):
    flow = FlowOperator(model)
    with pytest.raises(ValueError, match="initial_history"):
        rollout(flow, system, seed_history(system.reference_xyz, 3), n_steps=1, lag_ps=10.0)


@pytest.mark.unit
def test_rollout_is_reproducible_from_its_seed(model, system):
    flow = FlowOperator(model)
    hist = seed_history(system.reference_xyz, 2)
    kw = dict(n_steps=3, lag_ps=15.0, steps=3)
    a = rollout(flow, system, hist, generator=torch.Generator().manual_seed(9), **kw)
    b = rollout(flow, system, hist, generator=torch.Generator().manual_seed(9), **kw)
    assert torch.allclose(a.frames, b.frames, atol=1e-6)


@pytest.mark.unit
def test_rollout_advances_the_history_buffer(model, system):
    """Step ``i+1`` must condition on the frame produced at step ``i``."""
    flow = FlowOperator(model)
    hist = seed_history(system.reference_xyz, 2)
    result = rollout(flow, system, hist, n_steps=2, lag_ps=15.0, steps=3, generator=torch.Generator().manual_seed(4))

    # replay the second step by hand from the first generated frame
    replay_hist = torch.cat([hist[:, 1:], result.frames[:, 0:1]], dim=1)
    gen = torch.Generator().manual_seed(4)
    propagate(flow, system, hist, lag_ps=15.0, steps=3, generator=gen)  # advance the RNG exactly as rollout did
    second = propagate(flow, system, replay_hist, lag_ps=15.0, steps=3, generator=gen)
    assert torch.allclose(second, result.frames[:, 1], atol=1e-5)


@pytest.mark.unit
def test_multiple_replicas_roll_out_independently(model, system):
    flow = FlowOperator(model)
    many = system.expand(4)
    hist = seed_history(many.reference_xyz, 2)
    result = rollout(flow, many, hist, n_steps=2, lag_ps=15.0, steps=3)
    assert result.frames.shape[0] == 4
    assert float(result.frames[:, -1].std(dim=0).mean()) > 1e-3
