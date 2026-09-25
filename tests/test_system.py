"""The conditioning container: shapes, movement, batching and persistence."""

from __future__ import annotations

import pytest
import torch

from md_operator.data.features import synthetic_system
from md_operator.system import SystemConditioning


@pytest.mark.unit
def test_shapes_and_counts(system):
    assert system.batch_size == 1
    assert system.num_atoms == 24
    assert system.num_tokens == 6
    system.validate()


@pytest.mark.unit
def test_validate_catches_a_token_index_out_of_range(system):
    system.tok_idx = system.tok_idx.clone()
    system.tok_idx[0, 0] = 99
    with pytest.raises(ValueError, match="tok_idx reaches token"):
        system.validate()


@pytest.mark.unit
def test_validate_catches_a_conditioning_width_mismatch(system):
    system.s_inputs = torch.zeros(1, system.num_tokens, 128)
    with pytest.raises(ValueError, match="c_s_inputs"):
        system.validate(c_s_inputs=451)


@pytest.mark.unit
def test_expand_replicates_a_batch_one_system(system):
    many = system.expand(5)
    assert many.batch_size == 5
    assert torch.equal(many.ref_pos[0], many.ref_pos[4])


@pytest.mark.unit
def test_expand_refuses_an_already_batched_system(system):
    with pytest.raises(ValueError, match="batch-1"):
        system.expand(3).expand(2)


@pytest.mark.unit
def test_to_retypes_only_floating_point_fields(system):
    moved = system.to(dtype=torch.float64)
    assert moved.ref_pos.dtype == torch.float64
    assert moved.tok_idx.dtype == torch.int64  # indices must stay integral
    assert moved.ref_mask.dtype == torch.bool


@pytest.mark.unit
def test_save_and_load_round_trip(system, tmp_path):
    path = tmp_path / "system.pt"
    system.save(path)
    restored = SystemConditioning.load(path)
    assert torch.equal(restored.ref_pos, system.ref_pos)
    assert torch.equal(restored.tok_idx, system.tok_idx)
    assert torch.equal(restored.reference_xyz, system.reference_xyz)


@pytest.mark.unit
def test_from_tensors_ignores_fields_this_container_does_not_model(system):
    raw = {
        "ref_pos": system.ref_pos,
        "ref_charge": system.ref_charge,
        "ref_mask": system.ref_mask,
        "ref_element": system.ref_element,
        "ref_atom_name_chars": system.ref_atom_name_chars,
        "ref_space_uid": system.ref_space_uid,
        "tok_idx": system.tok_idx,
        "something_esmfold2_also_caches": torch.zeros(3),
    }
    rebuilt = SystemConditioning.from_tensors(raw)
    assert rebuilt.num_atoms == system.num_atoms


@pytest.mark.unit
def test_esmfold2_cache_loader_reads_the_published_layout(tmp_path):
    """The loader must read what ``mol-ensemble-gen featurize-cache`` writes."""
    src = synthetic_system(4, 4)
    src.s_inputs = torch.zeros(1, 4, 451)
    payload = {
        "ref_pos": src.ref_pos.half(),
        "ref_charge": src.ref_charge,
        "ref_mask": src.ref_mask,
        "ref_element": src.ref_element,
        "ref_atom_name_chars": src.ref_atom_name_chars,
        "ref_space_uid": src.ref_space_uid,
        "tok_idx": src.tok_idx,
        "s_inputs": src.s_inputs.half(),
        "s_trunk": None,
        "z_trunk": torch.zeros(1, 4, 4, 256).half(),
        "relative_position_encoding": torch.zeros(1, 4, 4, 256).half(),
        "token_attention_mask": torch.ones(1, 4, dtype=torch.bool),
    }
    cache = tmp_path / "1abcA00"
    cache.mkdir()
    torch.save(payload, cache / "conditioning.pt")

    loaded = SystemConditioning.from_esmfold2_cache(tmp_path, "1abcA00")
    assert loaded.ref_pos.dtype == torch.float32  # fp16 on disk, fp32 in memory
    assert loaded.s_inputs.shape == (1, 4, 451)
    loaded.validate(c_s_inputs=451, c_z=256)


@pytest.mark.unit
def test_esmfold2_cache_loader_reports_a_missing_domain(tmp_path):
    with pytest.raises(FileNotFoundError, match="conditioning cache"):
        SystemConditioning.from_esmfold2_cache(tmp_path, "nope")


@pytest.mark.unit
def test_copy_shares_tensors_but_allows_reassignment(system):
    """`copy` exists so a metric can attach bonds without mutating the caller's system."""
    clone = system.copy()
    assert clone is not system
    assert clone.ref_pos is system.ref_pos  # tensors are shared, not duplicated
    clone.bonds = torch.zeros(1, 2, 2, dtype=torch.long)
    assert system.bonds is None or system.bonds.shape != clone.bonds.shape
