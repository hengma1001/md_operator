"""Shape, masking and caching contracts of the propagator."""

from __future__ import annotations

import pytest
import torch

from md_operator.config import MDOperatorConfig
from md_operator.data.features import synthetic_system
from md_operator.frames import encode_window
from md_operator.model import MDPropagator


def _inputs(model, system, batch: int = 1):
    cfg = model.config
    a = system.num_atoms
    hist = torch.randn(batch, cfg.history_len, a, 3) * 2.0
    tgt = hist[:, -1] + 0.2 * torch.randn(batch, a, 3)
    state, y, _ = encode_window(hist, tgt, system.ref_mask.bool(), cfg, system.reference_xyz)
    return state, y


@pytest.mark.unit
def test_forward_shape_and_finiteness(model, system):
    state, y = _inputs(model, system)
    out = model(y, torch.tensor([0.7]), system, state, lag_ps=torch.tensor([20.0]))
    assert out.shape == y.shape
    assert torch.isfinite(out).all()


@pytest.mark.unit
def test_output_is_zero_on_masked_atoms(config, system):
    system.ref_mask = system.ref_mask.clone()
    system.ref_mask[:, -5:] = False
    model = MDPropagator(config).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.05 * torch.randn_like(p))
    state, y = _inputs(model, system)
    out = model(y, torch.tensor([0.7]), system, state, lag_ps=torch.tensor([20.0]))
    assert torch.count_nonzero(out[:, -5:]) == 0


@pytest.mark.unit
def test_padding_atoms_does_not_change_the_real_atoms(config):
    """Discretization invariance in practice: padding is inert."""
    small = synthetic_system(5, 4, seed=3)
    model = MDPropagator(config).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.05 * torch.randn_like(p))

    state, y = _inputs(model, small)
    with torch.no_grad():
        out = model(y, torch.tensor([0.9]), small, state, lag_ps=torch.tensor([20.0]))

    pad = 7
    from md_operator.data.trajectory import _pad_axis

    padded = small.to()
    padded.ref_pos = _pad_axis(small.ref_pos, 1, small.num_atoms + pad)
    padded.ref_charge = _pad_axis(small.ref_charge, 1, small.num_atoms + pad)
    padded.ref_mask = _pad_axis(small.ref_mask, 1, small.num_atoms + pad)
    padded.ref_element = _pad_axis(small.ref_element, 1, small.num_atoms + pad)
    padded.ref_atom_name_chars = _pad_axis(small.ref_atom_name_chars, 1, small.num_atoms + pad)
    padded.ref_space_uid = _pad_axis(small.ref_space_uid, 1, small.num_atoms + pad)
    padded.tok_idx = _pad_axis(small.tok_idx, 1, small.num_atoms + pad)
    padded.bonds = padded.bond_mask = padded.bond_lengths = None

    with torch.no_grad():
        out_pad = model(
            _pad_axis(y, 1, small.num_atoms + pad),
            torch.tensor([0.9]),
            padded,
            _pad_axis(state, 1, small.num_atoms + pad),
            lag_ps=torch.tensor([20.0]),
        )
    assert torch.allclose(out, out_pad[:, : small.num_atoms], atol=2e-4)


@pytest.mark.unit
def test_cached_and_uncached_forwards_agree(model, system):
    """The ODE reuses a cache across steps; it must not change the answer."""
    state, y = _inputs(model, system)
    sigma, lag = torch.tensor([0.4]), torch.tensor([50.0])
    with torch.no_grad():
        plain = model(y, sigma, system, state, lag_ps=lag)
        cache: dict = {}
        first = model(y, sigma, system, state, lag_ps=lag, cache=cache)
        second = model(y, sigma * 2, system, state, lag_ps=lag, cache=cache)
        fresh = model(y, sigma * 2, system, state, lag_ps=lag)
    assert torch.allclose(plain, first, atol=1e-6)
    assert torch.allclose(second, fresh, atol=1e-6)


@pytest.mark.unit
def test_lag_actually_changes_the_prediction(model, system):
    state, y = _inputs(model, system)
    with torch.no_grad():
        short = model(y, torch.tensor([0.5]), system, state, lag_ps=torch.tensor([1.0]))
        long = model(y, torch.tensor([0.5]), system, state, lag_ps=torch.tensor([1000.0]))
    assert (short - long).abs().max() > 1e-4


@pytest.mark.unit
def test_missing_lag_is_an_error_not_a_silent_zero(model, system):
    state, y = _inputs(model, system)
    with pytest.raises(ValueError, match="lag_conditioning"):
        model(y, torch.tensor([0.5]), system, state)


@pytest.mark.unit
def test_state_channel_mismatch_is_reported(model, system):
    _, y = _inputs(model, system)
    bad = torch.zeros(1, system.num_atoms, 3)
    with pytest.raises(ValueError, match="state has 3 channels"):
        model(y, torch.tensor([0.5]), system, bad, lag_ps=torch.tensor([10.0]))


@pytest.mark.unit
def test_zero_initialized_heads_start_as_the_pretrained_function(config, system):
    """A fresh model ignores the history until the new heads learn -- by design."""
    model = MDPropagator(config).eval()
    state, y = _inputs(model, system)
    with torch.no_grad():
        a = model(y, torch.tensor([0.6]), system, state, lag_ps=torch.tensor([10.0]))
        b = model(y, torch.tensor([0.6]), system, torch.randn_like(state), lag_ps=torch.tensor([10.0]))
    assert torch.allclose(a, b, atol=1e-6)


@pytest.mark.unit
def test_without_topology_conditioning_a_bare_system_is_rejected():
    model = MDPropagator(MDOperatorConfig.small(learned_topology_conditioning=False))
    system = synthetic_system(4, 4)
    state = torch.zeros(1, system.num_atoms, 6)
    with pytest.raises(ValueError, match="s_inputs is None"):
        model(torch.zeros(1, system.num_atoms, 3), torch.tensor([1.0]), system, state, lag_ps=torch.tensor([1.0]))


@pytest.mark.unit
def test_temperature_conditioning_changes_the_prediction(system):
    cfg = MDOperatorConfig.small(learned_topology_conditioning=True, temperature_conditioning=True)
    model = MDPropagator(cfg).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.05 * torch.randn_like(p))
    state, y = _inputs(model, system)
    kw = dict(system=system, state=state, lag_ps=torch.tensor([50.0]))
    with torch.no_grad():
        cold = model(y, torch.tensor([0.5]), temperature_k=torch.tensor([300.0]), **kw)
        hot = model(y, torch.tensor([0.5]), temperature_k=torch.tensor([450.0]), **kw)
    assert (cold - hot).abs().max() > 1e-4


@pytest.mark.unit
def test_temperature_conditioning_requires_a_temperature(system):
    cfg = MDOperatorConfig.small(learned_topology_conditioning=True, temperature_conditioning=True)
    model = MDPropagator(cfg).eval()
    state, y = _inputs(model, system)
    with pytest.raises(ValueError, match="temperature_conditioning"):
        model(y, torch.tensor([0.5]), system, state, lag_ps=torch.tensor([50.0]))


@pytest.mark.unit
def test_conditioning_rejects_a_scalar_of_the_wrong_batch(model, system):
    state, y = _inputs(model, system, batch=2)
    with pytest.raises(ValueError, match="expected 2 values"):
        model(y, torch.tensor([0.5, 0.6]), system.expand(2), state, lag_ps=torch.tensor([1.0, 2.0, 3.0]))
