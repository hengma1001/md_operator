"""The lab-frame round trip and the canonicalization that makes it equivariant."""

from __future__ import annotations

import pytest
import torch

from md_operator.config import MDOperatorConfig
from md_operator.frames import build_state_features, canonical_transform, decode_target, encode_window
from md_operator.model.geometry import apply_rigid, masked_centroid, random_rotations, rigid_align


def _random_pose(batch: int = 1):
    rot = random_rotations(batch, torch.float32, torch.device("cpu"))
    trans = torch.tensor([[7.0, -3.0, 11.0]]).expand(batch, 3)
    return rot, trans


def _move(x: torch.Tensor, rot: torch.Tensor, trans: torch.Tensor) -> torch.Tensor:
    shape = x.shape
    flat = x.reshape(shape[0], -1, 3)
    out = torch.einsum("bij,bnj->bni", rot, flat) + trans[:, None, :]
    return out.reshape(shape)


@pytest.mark.unit
@pytest.mark.parametrize("target", ["displacement", "absolute"])
def test_encode_decode_round_trip(system, target):
    """With superposition off, decode is an exact inverse of encode."""
    cfg = MDOperatorConfig.small(target=target, learned_topology_conditioning=True, superpose_window=False)
    hist = torch.randn(1, cfg.history_len, system.num_atoms, 3) * 2.0
    tgt = hist[:, -1] + 0.3 * torch.randn(1, system.num_atoms, 3)
    mask = system.ref_mask.bool()

    _, y, transform = encode_window(hist, tgt, mask, cfg, system.reference_xyz)
    recovered = decode_target(y, hist, transform, mask, cfg)
    assert torch.allclose(recovered, tgt, atol=1e-4)


@pytest.mark.unit
@pytest.mark.parametrize("target", ["displacement", "absolute"])
def test_encode_decode_round_trip_recovers_the_superposed_target(system, target):
    """With superposition on, decode inverts encode up to the rigid motion removed."""
    cfg = MDOperatorConfig.small(target=target, learned_topology_conditioning=True)
    hist = torch.randn(1, cfg.history_len, system.num_atoms, 3) * 2.0
    tgt = hist[:, -1] + 0.3 * torch.randn(1, system.num_atoms, 3)
    mask = system.ref_mask.bool()

    _, y, transform = encode_window(hist, tgt, mask, cfg, system.reference_xyz)
    recovered = decode_target(y, hist, transform, mask, cfg)
    expected = rigid_align(tgt, hist[:, -1], system.ref_mask.float())
    assert torch.allclose(recovered, expected, atol=1e-4)


@pytest.mark.unit
def test_superposition_removes_global_tumbling(system):
    """A target that is a pure rigid motion of the conditioning frame has no target."""
    cfg = MDOperatorConfig.small(learned_topology_conditioning=True)
    hist = torch.randn(1, cfg.history_len, system.num_atoms, 3) * 2.0
    mask = system.ref_mask.bool()
    rot, trans = _random_pose()
    tumbled = _move(hist[:, -1], rot, trans)  # same conformation, different pose

    _, y, _ = encode_window(hist, tumbled, mask, cfg, system.reference_xyz)
    assert float(y.abs().max()) < 1e-3

    # ... and with superposition off, the same input produces a huge target
    naive = MDOperatorConfig.small(learned_topology_conditioning=True, superpose_window=False)
    _, y_naive, _ = encode_window(hist, tumbled, mask, naive, system.reference_xyz)
    assert float(y_naive.abs().max()) > 1.0


@pytest.mark.unit
def test_canonical_frame_absorbs_a_rigid_motion(system):
    """Rotating the input must leave the canonical-frame coordinates unchanged."""
    cfg = MDOperatorConfig.small(learned_topology_conditioning=True)
    hist = torch.randn(1, 2, system.num_atoms, 3) * 2.0
    tgt = hist[:, -1] + 0.2 * torch.randn(1, system.num_atoms, 3)
    mask = system.ref_mask.bool()
    rot, trans = _random_pose()

    state_a, y_a, _ = encode_window(hist, tgt, mask, cfg, system.reference_xyz)
    state_b, y_b, _ = encode_window(_move(hist, rot, trans), _move(tgt, rot, trans), mask, cfg, system.reference_xyz)
    assert torch.allclose(state_a, state_b, atol=1e-4)
    assert torch.allclose(y_a, y_b, atol=1e-4)


@pytest.mark.unit
def test_principal_axis_fallback_is_also_equivariant(system):
    """With no reference structure the frame comes from principal axes; still equivariant."""
    cfg = MDOperatorConfig.small(learned_topology_conditioning=True)
    hist = torch.randn(1, 2, system.num_atoms, 3) * 2.0
    mask = system.ref_mask.bool()
    rot, trans = _random_pose()

    state_a, _, _ = encode_window(hist, None, mask, cfg, reference_xyz=None)
    state_b, _, _ = encode_window(_move(hist, rot, trans), None, mask, cfg, reference_xyz=None)
    assert torch.allclose(state_a, state_b, atol=1e-3)


@pytest.mark.unit
def test_state_features_are_position_then_differences(system):
    cfg = MDOperatorConfig.small(history_len=3, learned_topology_conditioning=True)
    hist = torch.randn(1, 3, system.num_atoms, 3)
    state = build_state_features(hist, cfg)
    assert state.shape[-1] == 9
    assert torch.allclose(state[..., 0:3], hist[:, -1] / cfg.state_position_scale, atol=1e-6)
    assert torch.allclose(state[..., 3:6], (hist[:, -1] - hist[:, -2]) / cfg.state_velocity_scale, atol=1e-6)


@pytest.mark.unit
def test_state_features_reject_a_history_of_the_wrong_length(system):
    cfg = MDOperatorConfig.small(history_len=2, learned_topology_conditioning=True)
    with pytest.raises(ValueError, match="history_len"):
        build_state_features(torch.randn(1, 3, system.num_atoms, 3), cfg)


@pytest.mark.unit
def test_canonical_transform_maps_onto_the_centred_reference(system):
    """Feeding the reference back in gives the reference, centred at the origin."""
    ref = system.reference_xyz
    mask = system.ref_mask.bool()
    transform = canonical_transform(ref, ref, mask)
    centred = ref - masked_centroid(ref, mask)
    assert torch.allclose(apply_rigid(transform, ref), centred, atol=1e-4)


@pytest.mark.unit
def test_canonical_frame_removes_the_simulation_box_offset(system):
    """Lab coordinates carry a box offset; the network must never see it."""
    cfg = MDOperatorConfig.small(learned_topology_conditioning=True)
    mask = system.ref_mask.bool()
    offset = torch.tensor([[62.0, 36.0, 44.0]])
    hist = (system.reference_xyz + 0.2 * torch.randn(1, system.num_atoms, 3)).unsqueeze(1)
    hist = hist.expand(1, cfg.history_len, system.num_atoms, 3).contiguous() + offset[:, None, :]

    state, _, _ = encode_window(hist, None, mask, cfg, system.reference_xyz + offset)
    positions = state[..., 0:3] * cfg.state_position_scale
    assert float(positions.mean(dim=1).abs().max()) < 0.5
