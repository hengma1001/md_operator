"""The warm-start contract: a pretrained ESMFold2 denoiser must load unchanged.

This is the single most valuable test in the suite. The reason to build on that
architecture at all is to inherit its all-atom stereochemistry; if a rename or a
dimension drift quietly breaks the load, the package still trains -- just from
scratch, badly, and without saying so.
"""

from __future__ import annotations

import pytest
import torch
from conftest import reference_denoiser_module

from md_operator.config import MDOperatorConfig
from md_operator.model import MDPropagator, load_pretrained_denoiser

reference = reference_denoiser_module()
needs_reference = pytest.mark.skipif(reference is None, reason="mol_ensemble_gen checkout not available")

#: Shared dimensions small enough to build twice in a test, large enough to keep
#: the 3D-RoPE budget satisfied.
_DIMS = dict(c_atom=128, c_token=128, c_z=32, fourier_dim=32, atom_num_blocks=1, token_num_blocks=1, token_num_heads=4)


@needs_reference
@pytest.mark.unit
def test_backbone_parameter_names_match_the_reference_denoiser():
    ref = reference.DiffusionModule(reference.DenoiserConfig(**_DIMS))
    ours = MDPropagator(MDOperatorConfig(**_DIMS))
    ref_keys, our_keys = set(ref.state_dict()), set(ours.state_dict())
    new = set(ours.new_head_parameter_names()) | {
        n for n, _ in ours.named_buffers() if n.startswith(ours.NEW_HEAD_PREFIXES)
    }
    assert ref_keys - our_keys == set(), "pretrained tensors this propagator cannot accept"
    assert (our_keys - ref_keys) - new == set(), "undeclared extra tensors"


@needs_reference
@pytest.mark.unit
def test_backbone_parameter_shapes_match_the_reference_denoiser():
    ref = reference.DiffusionModule(reference.DenoiserConfig(**_DIMS)).state_dict()
    ours = MDPropagator(MDOperatorConfig(**_DIMS)).state_dict()
    mismatched = {k: (tuple(ref[k].shape), tuple(ours[k].shape)) for k in ref if ref[k].shape != ours[k].shape}
    assert mismatched == {}


@needs_reference
@pytest.mark.unit
def test_warm_start_loads_every_pretrained_tensor_and_only_new_heads_stay_fresh():
    ref = reference.DiffusionModule(reference.DenoiserConfig(**_DIMS))
    ours = MDPropagator(MDOperatorConfig(**_DIMS))
    report = load_pretrained_denoiser(ours, ref.state_dict(), verbose=False)

    assert report["unexpected"] == [] and report["mismatched"] == []
    assert len(report["loaded"]) == len(ref.state_dict())
    assert all(k.startswith(MDPropagator.NEW_HEAD_PREFIXES) for k in report["missing"])
    # and the loaded weights are really there
    assert torch.equal(ours.token_norm.weight, ref.token_norm.weight)


@needs_reference
@pytest.mark.unit
def test_warm_start_refuses_a_mismatched_architecture():
    ref = reference.DiffusionModule(reference.DenoiserConfig(**_DIMS))
    ours = MDPropagator(MDOperatorConfig(**{**_DIMS, "c_z": 64}))
    with pytest.raises(RuntimeError, match="does not match"):
        load_pretrained_denoiser(ours, ref.state_dict(), verbose=False)


@needs_reference
@pytest.mark.slow
def test_full_size_pretrained_signature():
    """The released denoiser is 345 tensors / 131,501,446 parameters."""
    ref_state = reference.DiffusionModule().state_dict()
    assert reference.state_dict_signature(ref_state) == (
        reference.PRETRAINED_NUM_TENSORS,
        reference.PRETRAINED_NUM_PARAMS,
    )
    ours = MDPropagator(MDOperatorConfig())
    report = load_pretrained_denoiser(ours, ref_state, verbose=False)
    assert len(report["loaded"]) == reference.PRETRAINED_NUM_TENSORS
    assert report["unexpected"] == [] and report["mismatched"] == []


@pytest.mark.unit
def test_new_head_names_are_exactly_the_dynamics_heads():
    ours = MDPropagator(MDOperatorConfig.small(learned_topology_conditioning=True, temperature_conditioning=True))
    names = set(ours.new_head_parameter_names())
    assert "atom_encoder.state_linear.weight" in names
    assert any(n.startswith("conditioning.scalars.lag.") for n in names)
    assert any(n.startswith("conditioning.scalars.temperature.") for n in names)
    assert not any(n.startswith("token_transformer.") for n in names)
