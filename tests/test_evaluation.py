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
from md_operator.evaluation import _bond_deviation, infer_bonds, lag_response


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


def test_lag_response_reports_interval_covering_the_point_estimate():
    """The response ratio needs an error bar; check it is one, and is honest."""
    rng = np.random.default_rng(0)
    steps = [
        {"lag_ns": 1, "md_step_A": 1.0, "model_step_A": 1.0,
         "md_steps_A": rng.normal(1.0, 0.1, 64), "model_steps_A": rng.normal(1.0, 0.1, 64)},
        {"lag_ns": 100, "md_step_A": 3.0, "model_step_A": 2.0,
         "md_steps_A": rng.normal(3.0, 0.3, 64), "model_steps_A": rng.normal(2.0, 0.2, 64)},
    ]
    for row in steps:
        row["md_step_A"] = float(row["md_steps_A"].mean())
        row["model_step_A"] = float(row["model_steps_A"].mean())

    out = lag_response(steps, n_boot=2000)

    assert out["n_starts"] == 64
    for key in ("model", "md", "fraction"):
        lo, hi = out[f"{key}_ci"]
        assert lo < hi, f"{key} interval is degenerate"
        assert lo <= out[key] <= hi, f"{key} point estimate outside its own interval"


def _synthetic_steps(md_long, model_long, seed=0, n=64):
    rng = np.random.default_rng(seed)
    steps = [
        {"lag_ns": 1, "md_steps_A": rng.normal(1.0, 0.1, n), "model_steps_A": rng.normal(1.0, 0.1, n)},
        {
            "lag_ns": 100,
            "md_steps_A": rng.normal(md_long, 0.1 * md_long, n),
            "model_steps_A": rng.normal(model_long, 0.1 * model_long, n),
        },
    ]
    for row in steps:
        row["md_step_A"] = float(row["md_steps_A"].mean())
        row["model_step_A"] = float(row["model_steps_A"].mean())
    return steps


def test_fraction_interval_blows_up_when_md_barely_responds():
    """``(model - 1) / (md - 1)`` is unmeasurable when MD's own response is weak.

    This is what made an 8-start Chignolin measurement read 8% and a 96-start
    one 65%: the denominator is small and noisy, so the quotient is not
    resolved however confident the point estimate looks.
    """
    width = lambda o: o["fraction_ci"][1] - o["fraction_ci"][0]
    strong = lag_response(_synthetic_steps(3.0, 2.0), n_boot=4000)
    weak = lag_response(_synthetic_steps(1.2, 1.15), n_boot=4000)
    assert width(weak) > 5 * width(strong)


def test_lag_response_needs_two_lags():
    with pytest.raises(ValueError, match="two lags"):
        lag_response([{"lag_ns": 1, "md_steps_A": np.ones(4), "model_steps_A": np.ones(4)}])
