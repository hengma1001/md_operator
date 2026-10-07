"""The Fourier neural operator layer between the token transformer and the decoder.

The layer is the one place in the model where resolution independence is
explicit rather than incidental, so most of these check that property and the
invariants it must not break: the warm start, the padding mask, and exact
equivariance.
"""

from __future__ import annotations

import pytest
import torch

from md_operator.config import MDOperatorConfig
from md_operator.data.features import synthetic_system
from md_operator.model import MDPropagator
from md_operator.model.blocks import SpectralMixing


def _cfg(**kw):
    return MDOperatorConfig.small(learned_topology_conditioning=True, fno_layer=True, **kw)


def _inputs(system, cfg, batch=1):
    a = system.num_atoms
    y = torch.randn(batch, a, 3)
    state = torch.randn(batch, a, 3 * cfg.history_len)
    return y, torch.full((batch,), 1.0), state


@pytest.mark.unit
def test_zero_init_makes_the_layer_a_no_op_so_the_warm_start_survives():
    """A warm-started model must start as the pretrained function, exactly."""
    system = synthetic_system(n_residues=6, atoms_per_residue=4, seed=1)
    cfg_off = MDOperatorConfig.small(learned_topology_conditioning=True)
    cfg_on = _cfg()

    torch.manual_seed(0)
    without = MDPropagator(cfg_off).eval()
    torch.manual_seed(0)
    with_fno = MDPropagator(cfg_on).eval()
    # copy the shared backbone so only the new layer differs
    with_fno.load_state_dict(without.state_dict(), strict=False)

    y, sigma, state = _inputs(system, cfg_on)
    with torch.no_grad():
        a = without(y, sigma, system=system, state=state, lag_ps=torch.full((1,), 1000.0))
        b = with_fno(y, sigma, system=system, state=state, lag_ps=torch.full((1,), 1000.0))
    torch.testing.assert_close(a, b, rtol=0, atol=0)


@pytest.mark.unit
def test_the_layer_does_something_once_its_projection_is_not_zero():
    """Guards against the no-op test above passing for the wrong reason."""
    system = synthetic_system(n_residues=6, atoms_per_residue=4, seed=1)
    cfg = _cfg()
    torch.manual_seed(0)
    model = MDPropagator(cfg).eval()
    y, sigma, state = _inputs(system, cfg)
    kw = dict(system=system, state=state, lag_ps=torch.full((1,), 1000.0))

    with torch.no_grad():
        before = model(y, sigma, **kw)
        for p in model.spectral.parameters():
            p.add_(0.05 * torch.randn_like(p))
        after = model(y, sigma, **kw)
    assert not torch.allclose(before, after, atol=1e-6), "perturbing the layer changed nothing"


@pytest.mark.unit
def test_padding_tokens_do_not_leak_into_real_ones():
    """An FFT over a padded tail would smear padding across every mode."""
    torch.manual_seed(0)
    layer = SpectralMixing(16, width=8, n_modes=4, zero_init=False).eval()
    x = torch.randn(1, 10, 16)
    mask = torch.ones(1, 10, dtype=torch.bool)
    mask[:, 7:] = False

    with torch.no_grad():
        clean = layer(x, mask)
        polluted = x.clone()
        polluted[:, 7:] = 50.0 * torch.randn_like(polluted[:, 7:])
        after = layer(polluted, mask)
    torch.testing.assert_close(clean[:, :7], after[:, :7], rtol=1e-5, atol=1e-6)


@pytest.mark.unit
def test_the_same_weights_act_on_any_sequence_length():
    """Mode truncation is the whole point: one kernel, any discretization."""
    torch.manual_seed(0)
    layer = SpectralMixing(16, width=8, n_modes=4, zero_init=False).eval()
    for length in (5, 12, 40, 97):
        out = layer(torch.randn(1, length, 16), torch.ones(1, length, dtype=torch.bool))
        assert out.shape == (1, length, 16)
        assert torch.isfinite(out).all(), f"length {length} produced non-finite output"


@pytest.mark.unit
def test_fewer_available_modes_than_requested_is_not_an_error():
    """A 3-residue chain has fewer modes than a 16-mode layer wants."""
    torch.manual_seed(0)
    layer = SpectralMixing(16, width=8, n_modes=16, zero_init=False).eval()
    out = layer(torch.randn(1, 3, 16), torch.ones(1, 3, dtype=torch.bool))
    assert out.shape == (1, 3, 16) and torch.isfinite(out).all()


@pytest.mark.unit
def test_zero_padding_keeps_the_termini_from_being_neighbours():
    """A chain is not periodic; the DFT assumes it is unless the domain is padded.

    Perturbing the C-terminal end must not move the N-terminal end more than it
    moves the middle, which is exactly what circular wraparound would do.
    """
    torch.manual_seed(0)
    layer = SpectralMixing(16, width=8, n_modes=4, zero_init=False).eval()
    n = 40
    x = torch.zeros(1, n, 16)
    mask = torch.ones(1, n, dtype=torch.bool)
    # the bump must vary across channels: a constant one is annihilated by the
    # LayerNorm, which makes the whole probe read zero and prove nothing
    bump = 10.0 * torch.randn(16, generator=torch.Generator().manual_seed(7))
    with torch.no_grad():
        base = layer(x, mask)
        bumped = x.clone()
        bumped[:, -1] = bump
        out = layer(bumped, mask)

    delta = (out - base).abs().mean(-1)[0]
    assert delta[-1] > delta[n // 2], "the perturbed site should respond most"
    assert delta[0] < delta[n // 2], "the N-terminus reacted more than the middle: wraparound"


@pytest.mark.unit
def test_the_layer_survives_autocast():
    """cuFFT under bf16 dispatches to experimental ComplexHalf, hence autocast off."""
    torch.manual_seed(0)
    layer = SpectralMixing(16, width=8, n_modes=4, zero_init=False)
    x = torch.randn(2, 12, 16)
    mask = torch.ones(2, 12, dtype=torch.bool)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = layer(x, mask)
    assert torch.isfinite(out).all()
    out.float().sum().backward()
    assert layer.spectral_weight.grad is not None and torch.isfinite(layer.spectral_weight.grad).all()


@pytest.mark.unit
def test_rejects_a_degenerate_configuration():
    with pytest.raises(ValueError, match="n_modes"):
        SpectralMixing(16, width=8, n_modes=0)
    with pytest.raises(ValueError, match="width"):
        SpectralMixing(16, width=0, n_modes=4)
    with pytest.raises(ValueError, match="fno_modes"):
        MDOperatorConfig.small(fno_layer=True, fno_modes=0)
    with pytest.raises(ValueError, match="fno_width"):
        MDOperatorConfig.small(fno_layer=True, fno_width=0)


@pytest.mark.unit
def test_equivariance_survives_the_fourier_layer():
    """The package's central guarantee, re-checked with the new layer on.

    The layer acts on token features, which are rotation-invariant scalars, so
    the canonicalization sandwich should still give exact equivariance. That is
    an argument, not evidence; this is the evidence. Checked at the
    ``propagate`` level, because that is where the sandwich lives.
    """
    from md_operator.model import FlowOperator
    from md_operator.model.geometry import random_rotations
    from md_operator.rollout import propagate

    system = synthetic_system(n_residues=6, atoms_per_residue=4, seed=1)
    torch.manual_seed(0)
    model = MDPropagator(_cfg()).eval()
    with torch.no_grad():  # a zero-init layer would make this pass trivially
        for p in model.spectral.parameters():
            p.add_(0.05 * torch.randn_like(p))

    def move(x, rot, trans):
        shape = x.shape
        flat = x.reshape(shape[0], -1, 3)
        return (torch.einsum("bij,bnj->bni", rot, flat) + trans[:, None, :]).reshape(shape)

    flow = FlowOperator(model)
    hist = torch.randn(1, 2, system.num_atoms, 3) * 2.0
    rot = random_rotations(1, torch.float32, torch.device("cpu"))
    trans = torch.tensor([[-4.0, 9.0, 2.5]])
    kw = dict(lag_ps=25.0, steps=4, sampler="heun")

    a = propagate(flow, system, hist, generator=torch.Generator().manual_seed(1), **kw)
    b = propagate(flow, system, move(hist, rot, trans), generator=torch.Generator().manual_seed(1), **kw)
    assert torch.allclose(move(a, rot, trans), b, atol=1e-3)


# ---------------------------------------------------------------------------
# the pre-transformer stack
# ---------------------------------------------------------------------------


def _precfg(n=2, **kw):
    return MDOperatorConfig.small(learned_topology_conditioning=True, fno_pre_layers=n, **kw)


@pytest.mark.unit
def test_pre_layers_are_a_stack_whose_size_follows_the_config():
    for n in (0, 1, 3):
        model = MDPropagator(_precfg(n))
        assert len(model.spectral_pre) == n
        assert all(isinstance(b, SpectralMixing) for b in model.spectral_pre)


@pytest.mark.unit
def test_pre_layers_cost_one_block_each():
    base = MDPropagator(MDOperatorConfig.small(learned_topology_conditioning=True)).num_parameters()
    one = MDPropagator(_precfg(1)).num_parameters()
    three = MDPropagator(_precfg(3)).num_parameters()
    assert three - base == 3 * (one - base), "stack cost should be linear in depth"


@pytest.mark.unit
def test_zero_init_keeps_the_pre_stack_a_no_op():
    """Same warm-start guarantee as the post-transformer layer."""
    system = synthetic_system(n_residues=6, atoms_per_residue=4, seed=1)
    off = MDOperatorConfig.small(learned_topology_conditioning=True)
    torch.manual_seed(0)
    without = MDPropagator(off).eval()
    torch.manual_seed(0)
    with_pre = MDPropagator(_precfg(2)).eval()
    with_pre.load_state_dict(without.state_dict(), strict=False)

    y, sigma, state = _inputs(system, off)
    kw = dict(system=system, state=state, lag_ps=torch.full((1,), 1000.0))
    with torch.no_grad():
        torch.testing.assert_close(without(y, sigma, **kw), with_pre(y, sigma, **kw), rtol=0, atol=0)


@pytest.mark.unit
def test_each_pre_block_contributes_separately():
    """Two blocks must not collapse to one; perturbing either has to be visible."""
    system = synthetic_system(n_residues=6, atoms_per_residue=4, seed=1)
    cfg = _precfg(2)
    torch.manual_seed(0)
    model = MDPropagator(cfg).eval()
    y, sigma, state = _inputs(system, cfg)
    kw = dict(system=system, state=state, lag_ps=torch.full((1,), 1000.0))

    with torch.no_grad():
        base = model(y, sigma, **kw)
        for p in model.spectral_pre[0].parameters():
            p.add_(0.05 * torch.randn_like(p))
        first = model(y, sigma, **kw)
        for p in model.spectral_pre[1].parameters():
            p.add_(0.05 * torch.randn_like(p))
        both = model(y, sigma, **kw)

    assert not torch.allclose(base, first, atol=1e-6), "the first block did nothing"
    assert not torch.allclose(first, both, atol=1e-6), "the second block did nothing"


@pytest.mark.unit
def test_pre_and_post_layers_are_separate_parameters():
    model = MDPropagator(_precfg(2, fno_layer=True))
    names = set(model.new_head_parameter_names())
    assert any(n.startswith("spectral_pre.0.") for n in names)
    assert any(n.startswith("spectral_pre.1.") for n in names)
    assert any(n.startswith("spectral.") and not n.startswith("spectral_pre") for n in names)


@pytest.mark.unit
def test_equivariance_survives_the_pre_stack():
    from md_operator.model import FlowOperator
    from md_operator.model.geometry import random_rotations
    from md_operator.rollout import propagate

    system = synthetic_system(n_residues=6, atoms_per_residue=4, seed=1)
    torch.manual_seed(0)
    model = MDPropagator(_precfg(2, fno_layer=True)).eval()
    with torch.no_grad():
        for block in list(model.spectral_pre) + [model.spectral]:
            for p in block.parameters():
                p.add_(0.05 * torch.randn_like(p))

    def move(x, rot, trans):
        shape = x.shape
        flat = x.reshape(shape[0], -1, 3)
        return (torch.einsum("bij,bnj->bni", rot, flat) + trans[:, None, :]).reshape(shape)

    flow = FlowOperator(model)
    hist = torch.randn(1, 2, system.num_atoms, 3) * 2.0
    rot = random_rotations(1, torch.float32, torch.device("cpu"))
    trans = torch.tensor([[-4.0, 9.0, 2.5]])
    kw = dict(lag_ps=25.0, steps=4, sampler="heun")

    a = propagate(flow, system, hist, generator=torch.Generator().manual_seed(1), **kw)
    b = propagate(flow, system, move(hist, rot, trans), generator=torch.Generator().manual_seed(1), **kw)
    assert torch.allclose(move(a, rot, trans), b, atol=1e-3)


@pytest.mark.unit
def test_rejects_a_negative_stack_depth():
    with pytest.raises(ValueError, match="fno_pre_layers"):
        MDOperatorConfig.small(fno_pre_layers=-1)


# ---------------------------------------------------------------------------
# the post slot as a count, and the compatibility that required
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_post_layers_are_a_stack_whose_size_follows_the_config():
    for n in (0, 1, 3):
        model = MDPropagator(MDOperatorConfig.small(learned_topology_conditioning=True, fno_post_layers=n))
        assert len(model.spectral) == n


@pytest.mark.unit
def test_post_layers_cost_one_block_each():
    small = dict(learned_topology_conditioning=True)
    base = MDPropagator(MDOperatorConfig.small(**small)).num_parameters()
    one = MDPropagator(MDOperatorConfig.small(fno_post_layers=1, **small)).num_parameters()
    three = MDPropagator(MDOperatorConfig.small(fno_post_layers=3, **small)).num_parameters()
    assert three - base == 3 * (one - base)


@pytest.mark.unit
def test_each_post_block_contributes_separately():
    system = synthetic_system(n_residues=6, atoms_per_residue=4, seed=1)
    cfg = MDOperatorConfig.small(learned_topology_conditioning=True, fno_post_layers=2)
    torch.manual_seed(0)
    model = MDPropagator(cfg).eval()
    y, sigma, state = _inputs(system, cfg)
    kw = dict(system=system, state=state, lag_ps=torch.full((1,), 1000.0))

    with torch.no_grad():
        base = model(y, sigma, **kw)
        for p in model.spectral[0].parameters():
            p.add_(0.05 * torch.randn_like(p))
        first = model(y, sigma, **kw)
        for p in model.spectral[1].parameters():
            p.add_(0.05 * torch.randn_like(p))
        both = model(y, sigma, **kw)

    assert not torch.allclose(base, first, atol=1e-6), "the first block did nothing"
    assert not torch.allclose(first, both, atol=1e-6), "the second block did nothing"


@pytest.mark.unit
def test_the_old_fno_layer_flag_still_means_one_post_layer():
    cfg = MDOperatorConfig.small(learned_topology_conditioning=True, fno_layer=True)
    assert cfg.fno_post_layers == 1
    assert cfg.fno_layer is False, "the legacy flag should be normalized away"
    assert len(MDPropagator(cfg).spectral) == 1


@pytest.mark.unit
def test_setting_both_spellings_inconsistently_is_an_error():
    with pytest.raises(ValueError, match="old spelling"):
        MDOperatorConfig.small(fno_layer=True, fno_post_layers=2)
    # the consistent pair is accepted
    assert MDOperatorConfig.small(fno_layer=True, fno_post_layers=1).fno_post_layers == 1


@pytest.mark.unit
def test_rejects_a_negative_post_depth():
    with pytest.raises(ValueError, match="fno_post_layers"):
        MDOperatorConfig.small(fno_post_layers=-1)


@pytest.mark.unit
def test_a_checkpoint_from_before_the_stack_still_loads():
    """`spectral.*` became `spectral.0.*`; checkpoints must survive the rename."""
    from md_operator.model.propagator import rekey_legacy_spectral

    cfg = MDOperatorConfig.small(learned_topology_conditioning=True, fno_post_layers=1)
    model = MDPropagator(cfg)
    flat = {
        ("spectral." + k[len("spectral.0.") :] if k.startswith("spectral.0.") else k): v
        for k, v in model.state_dict().items()
    }
    assert any(k.startswith("spectral.") and not k.split(".")[1].isdigit() for k in flat)

    fresh = MDPropagator(cfg)
    fresh.load_state_dict(rekey_legacy_spectral(flat))  # strict: must match exactly

    # already-indexed and pre-stack names are left alone
    untouched = {"spectral.0.norm.weight": 1, "spectral_pre.0.norm.weight": 2, "token_norm.weight": 3}
    assert rekey_legacy_spectral(untouched) == untouched


# ---------------------------------------------------------------------------
# the capacity-matched control
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_the_control_block_matches_the_spectral_one_to_the_parameter():
    """The control answers nothing unless the budgets are identical."""
    from md_operator.model.blocks import PointwiseMixing

    for width, modes in ((128, 16), (64, 8), (96, 12)):
        spec = SpectralMixing(768, width=width, n_modes=modes)
        ctrl = PointwiseMixing(768, width=width, n_modes=modes)
        a = sum(p.numel() for p in spec.parameters())
        b = sum(p.numel() for p in ctrl.parameters())
        assert a == b, f"width {width}, modes {modes}: {a} vs {b}"


@pytest.mark.unit
def test_whole_models_match_across_block_types():
    kw = dict(learned_topology_conditioning=True, fno_pre_layers=2, fno_post_layers=2)
    spec = MDPropagator(MDOperatorConfig.small(fno_block="spectral", **kw)).num_parameters()
    ctrl = MDPropagator(MDOperatorConfig.small(fno_block="pointwise", **kw)).num_parameters()
    assert spec == ctrl


@pytest.mark.unit
def test_the_control_does_not_mix_tokens():
    """That is the whole point of it: same budget, no communication along the chain."""
    from md_operator.model.blocks import PointwiseMixing

    torch.manual_seed(0)
    block = PointwiseMixing(16, width=8, n_modes=4, zero_init=False).eval()
    x = torch.randn(1, 12, 16)
    mask = torch.ones(1, 12, dtype=torch.bool)
    with torch.no_grad():
        base = block(x, mask)
        bumped = x.clone()
        bumped[:, 5] = 10.0 * torch.randn(16, generator=torch.Generator().manual_seed(3))
        after = block(bumped, mask)
    moved = (after - base).abs().mean(-1)[0]
    assert moved[5] > 0, "the perturbed token should respond"
    assert torch.allclose(moved[torch.arange(12) != 5], torch.zeros(11), atol=1e-6), (
        "a pointwise block must leave every other token untouched"
    )

    # the spectral block, by contrast, spreads it
    torch.manual_seed(0)
    spec = SpectralMixing(16, width=8, n_modes=4, zero_init=False).eval()
    with torch.no_grad():
        spread = (spec(bumped, mask) - spec(x, mask)).abs().mean(-1)[0]
    assert spread[torch.arange(12) != 5].max() > 1e-6, "the spectral block should mix"


@pytest.mark.unit
def test_the_control_keeps_the_zero_init_warm_start():
    system = synthetic_system(n_residues=6, atoms_per_residue=4, seed=1)
    off = MDOperatorConfig.small(learned_topology_conditioning=True)
    cfg = MDOperatorConfig.small(learned_topology_conditioning=True, fno_pre_layers=2,
                                 fno_post_layers=2, fno_block="pointwise")
    torch.manual_seed(0)
    without = MDPropagator(off).eval()
    torch.manual_seed(0)
    with_ctrl = MDPropagator(cfg).eval()
    with_ctrl.load_state_dict(without.state_dict(), strict=False)
    y, sigma, state = _inputs(system, off)
    kw = dict(system=system, state=state, lag_ps=torch.full((1,), 1000.0))
    with torch.no_grad():
        torch.testing.assert_close(without(y, sigma, **kw), with_ctrl(y, sigma, **kw), rtol=0, atol=0)


@pytest.mark.unit
def test_rejects_an_unknown_block_type():
    with pytest.raises(ValueError, match="fno_block"):
        MDOperatorConfig.small(fno_block="wavelet")
