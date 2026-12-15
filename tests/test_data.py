"""Window geometry, padding, and the unit conventions that are easy to get wrong."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from conftest import brownian_trajectory

from md_operator.data.features import (
    atom_name_char_features,
    element_one_hot,
    from_pdb,
    local_reference_conformer,
    synthetic_system,
)
from md_operator.data.trajectory import TrajectorySource, WindowDataset, collate_windows, stack_systems


@pytest.mark.unit
def test_history_is_spaced_by_the_lag(source):
    """The property that makes rollout consistent with training."""
    ds = WindowDataset([source], history_len=3, lag_frames_min=2, lag_frames_max=30, seed=5)
    coords = source.coords
    for i in range(40):
        item = ds[i]
        lag_frames = int(round(float(item["lag_ps"]) / source.frame_interval_ps))
        hist = item["history"].numpy()
        # locate the window by matching the newest history frame back into the trajectory
        matches = np.where((np.abs(coords - hist[-1]).max(axis=(1, 2)) < 1e-6))[0]
        assert len(matches) >= 1
        end = int(matches[0])
        assert np.allclose(coords[end - lag_frames], hist[-2], atol=1e-6)
        assert np.allclose(coords[end + lag_frames], item["target"].numpy(), atol=1e-6)


@pytest.mark.unit
def test_fixed_spacing_mode_uses_the_stride(source):
    ds = WindowDataset(
        [source], history_len=2, history_spacing="fixed", history_stride=4, lag_frames_min=5, lag_frames_max=5
    )
    coords = source.coords
    item = ds[0]
    matches = np.where((np.abs(coords - item["history"][-1].numpy()).max(axis=(1, 2)) < 1e-6))[0]
    end = int(matches[0])
    assert np.allclose(coords[end - 4], item["history"][0].numpy(), atol=1e-6)


@pytest.mark.unit
def test_lags_span_decades_under_log_uniform_sampling(source):
    ds = WindowDataset([source], lag_frames_min=1, lag_frames_max=100, lag_sampling="loguniform", seed=11)
    lags = np.array([float(ds[i]["lag_ps"]) for i in range(400)]) / source.frame_interval_ps
    # a log-uniform draw puts roughly half its mass below the geometric mean (10)
    assert 0.3 < float((lags <= 10).mean()) < 0.7
    assert lags.min() <= 2 and lags.max() >= 60


@pytest.mark.unit
def test_dataset_refuses_a_trajectory_that_is_too_short(system):
    short = TrajectorySource(brownian_trajectory(20, system), system, frame_interval_ps=1.0)
    with pytest.raises(ValueError, match="too few"):
        WindowDataset([short], history_len=2, lag_frames_max=50)


@pytest.mark.unit
def test_items_are_reproducible_regardless_of_access_order(source):
    ds = WindowDataset([source], seed=7, lag_frames_max=20)
    a = ds[17]
    b = ds[17]
    assert torch.equal(a["history"], b["history"]) and torch.equal(a["target"], b["target"])


@pytest.mark.unit
def test_collate_pads_systems_of_different_sizes(system):
    big = synthetic_system(9, 4, seed=2)
    small = synthetic_system(5, 4, seed=3)
    sources = [
        TrajectorySource(brownian_trajectory(200, big, seed=1), big, frame_interval_ps=1.0),
        TrajectorySource(brownian_trajectory(200, small, seed=2), small, frame_interval_ps=1.0),
    ]
    ds = WindowDataset(sources, lag_frames_max=20, seed=0)
    # deliberately mix the two systems in one batch -- that is what padding is for
    items = []
    for wanted in (0, 1, 0, 1):
        items.append(next(ds[i] for i in range(200) if ds[i]["source_index"] == wanted))
    batch = collate_windows(items, sources)

    n_atoms = batch["system"].num_atoms
    assert n_atoms == big.num_atoms
    assert batch["history"].shape == (4, 2, n_atoms, 3)
    assert batch["system"].ref_mask.shape == (4, n_atoms)
    # padded rows must be masked out, never silently treated as real atoms
    for i, item in enumerate(items):
        real = sources[item["source_index"]].system.num_atoms
        assert bool(batch["system"].ref_mask[i, :real].all())
        assert not bool(batch["system"].ref_mask[i, real:].any())


@pytest.mark.unit
def test_stack_systems_keeps_a_single_system_untouched(system):
    assert stack_systems([system]) is system


@pytest.mark.unit
def test_element_one_hot_layout():
    oh = element_one_hot(np.array([6, 7, 8, 200]))
    assert oh.shape == (4, 128)
    assert int(oh[0].argmax()) == 6
    assert int(oh[3].argmax()) == 127  # clipped, not wrapped


@pytest.mark.unit
def test_atom_name_chars_pad_with_spaces():
    feats = atom_name_char_features(["CA", "HD21"])
    assert feats.shape == (2, 4, 64)
    assert int(feats[0, 0].argmax()) == ord("C") - 32
    assert int(feats[0, 2].argmax()) == 0  # ' '
    assert int(feats[1, 3].argmax()) == ord("1") - 32


@pytest.mark.unit
def test_reference_conformer_is_per_residue_local():
    xyz = np.array([[0.0, 0, 0], [2.0, 0, 0], [10.0, 0, 0], [12.0, 0, 0]], dtype=np.float32)
    res = np.array([0, 0, 1, 1])
    local = local_reference_conformer(xyz, res).numpy()
    assert np.allclose(local, [[-1, 0, 0], [1, 0, 0], [-1, 0, 0], [1, 0, 0]], atol=1e-6)


@pytest.mark.unit
def test_source_adopts_its_first_frame_as_the_canonical_reference(system):
    coords = brownian_trajectory(50, system)
    system.reference_xyz = None
    src = TrajectorySource(coords, system, frame_interval_ps=1.0)
    assert torch.allclose(src.system.reference_xyz[0], torch.from_numpy(coords[0]))


@pytest.mark.unit
def test_source_rejects_an_atom_count_mismatch(system):
    coords = brownian_trajectory(50, system)[:, :-1]
    with pytest.raises(ValueError, match="atoms"):
        TrajectorySource(coords, system, frame_interval_ps=1.0)


# ---------------------------------------------------------------------------
# mdtraj-backed paths -- optional dependency, so they skip cleanly
# ---------------------------------------------------------------------------

mdtraj = pytest.importorskip("mdtraj", reason="mdtraj is an optional dependency")

_PDB = """\
ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00  0.00           N
ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00  0.00           C
ATOM      3  C   ALA A   1       2.009   1.420   0.000  1.00  0.00           C
ATOM      4  O   ALA A   1       1.251   2.390   0.000  1.00  0.00           O
ATOM      5  CB  ALA A   1       1.988  -0.773  -1.199  1.00  0.00           C
ATOM      6  N   GLY A   2       3.332   1.540   0.000  1.00  0.00           N
ATOM      7  CA  GLY A   2       3.988   2.841   0.000  1.00  0.00           C
ATOM      8  C   GLY A   2       5.500   2.700   0.000  1.00  0.00           C
ATOM      9  O   GLY A   2       6.036   1.593   0.000  1.00  0.00           O
TER
END
"""


@pytest.fixture
def pdb_path(tmp_path):
    path = tmp_path / "dipeptide.pdb"
    path.write_text(_PDB)
    return path


@pytest.mark.unit
def test_from_pdb_builds_a_usable_system(pdb_path):
    system, xyz = from_pdb(pdb_path)
    assert system.num_atoms == 9 and system.num_tokens == 2
    system.validate()
    # mdtraj stores nanometres; the package works in Angstrom throughout
    assert xyz.shape == (9, 3)
    assert 1.0 < float(np.linalg.norm(xyz[1] - xyz[0])) < 2.0
    # residue types resolved, not dumped into UNK
    assert system.restype.tolist() == [[0, 5]]  # ALA, GLY
    assert system.bonds is not None and system.bonds.shape[1] > 0


@pytest.mark.unit
def test_from_pdb_heavy_only_drops_hydrogens(tmp_path):
    with_h = _PDB.replace("TER", "ATOM     10  HA  GLY A   2       3.700   3.400   0.900  1.00  0.00           H\nTER")
    path = tmp_path / "with_h.pdb"
    path.write_text(with_h)
    heavy, _ = from_pdb(path, heavy_only=True)
    allatom, _ = from_pdb(path, heavy_only=False)
    assert heavy.num_atoms == 9
    assert allatom.num_atoms == 10


@pytest.mark.unit
def test_reference_conformer_from_a_pdb_is_residue_centred(pdb_path):
    system, _ = from_pdb(pdb_path)
    for token in (0, 1):
        atoms = system.tok_idx[0] == token
        assert torch.allclose(system.ref_pos[0][atoms].mean(dim=0), torch.zeros(3), atol=1e-4)


@pytest.mark.unit
def test_load_coordinates_reads_npy_and_npz(tmp_path, system):
    arr = brownian_trajectory(30, system)
    np.save(tmp_path / "t.npy", arr)
    np.savez(tmp_path / "t.npz", coords=arr)
    from md_operator.data.trajectory import load_coordinates

    assert load_coordinates(tmp_path / "t.npy").shape == arr.shape
    assert load_coordinates(tmp_path / "t.npz").shape == arr.shape
    assert load_coordinates(tmp_path / "t.npy", stride=3).shape[0] == 10


@pytest.mark.unit
def test_load_coordinates_rejects_a_non_trajectory_array(tmp_path):
    from md_operator.data.trajectory import load_coordinates

    np.save(tmp_path / "flat.npy", np.zeros((10, 4)))
    with pytest.raises(ValueError, match=r"\[T, A, 3\]"):
        load_coordinates(tmp_path / "flat.npy")


@pytest.mark.unit
def test_group_size_keeps_consecutive_indices_on_one_source(system):
    """What makes the lazily built system cache worth having."""
    srcs = [
        TrajectorySource(coords=brownian_trajectory(60, system), system=system, frame_interval_ps=2.0,
                         temperature_k=300.0, name=f"s{i}")
        for i in range(8)
    ]
    ds = WindowDataset(srcs, history_len=2, lag_frames_min=1, lag_frames_max=10, seed=0, group_size=4)
    picked = [ds[i]["source_index"] for i in range(40)]
    for g in range(10):
        assert len(set(picked[4 * g: 4 * g + 4])) == 1, "a group straddles sources"
    assert len(set(picked)) > 1, "every group drew the same source"


@pytest.mark.unit
def test_grouped_batch_sampler_batches_whole_groups_without_overlap():
    from md_operator.data.trajectory import GroupedBatchSampler

    s = GroupedBatchSampler(1000, 8, 64, seed=3)
    batches = list(s)
    assert len(batches) == len(s) == 1000 // 8 * 8 // 64
    assert all(len(b) == 64 for b in batches)
    flat = [i for b in batches for i in b]
    assert len(set(flat)) == len(flat)
    # 64 items from groups of 8 touch 8 systems, not 64
    assert max(len({i // 8 for i in b}) for b in batches) == 8


@pytest.mark.unit
def test_grouped_batch_sampler_handles_a_batch_smaller_than_a_group():
    from md_operator.data.trajectory import GroupedBatchSampler

    batches = list(GroupedBatchSampler(1000, 8, 4, seed=3))
    assert all(len(b) == 4 for b in batches)
    assert max(len({i // 8 for i in b}) for b in batches) == 1


@pytest.mark.unit
def test_grouped_batch_sampler_shards_by_group_and_reshuffles_per_epoch():
    from md_operator.data.trajectory import GroupedBatchSampler

    seen = []
    for rank in range(4):
        s = GroupedBatchSampler(10_000, 8, 16, rank=rank, world_size=4, seed=1)
        seen.append({i for b in s for i in b})
        assert len(s) == 10_000 // 8 // 4 * 8 // 16
    for a in range(4):
        for b in range(a + 1, 4):
            assert not seen[a] & seen[b], "ranks share windows"

    s = GroupedBatchSampler(1000, 8, 64, seed=1)
    first = list(s)
    s.set_epoch(1)
    assert list(s) != first


@pytest.mark.unit
def test_loguniform_lag_never_leaves_the_band(system):
    """`hi + 0.999` rounds up to `hi + 1`, which has no legal start on a
    trajectory of exactly span(hi) + 1 frames -- the mixture has thousands."""
    src = TrajectorySource(coords=brownian_trajectory(400, system), system=system,
                           frame_interval_ps=2.0, temperature_k=300.0, name="toy")
    ds = WindowDataset([src], history_len=2, lag_frames_min=1, lag_frames_max=25, seed=0)
    rng = np.random.default_rng(0)
    draws = [ds._draw_lag(rng, (1, 25)) for _ in range(20_000)]
    assert min(draws) == 1 and max(draws) == 25


@pytest.mark.unit
def test_a_trajectory_exactly_one_frame_longer_than_its_window_is_usable(system):
    """The boundary case the clamp exists for: 51 frames, band [1, 25], 2-frame
    history -- span(25) = 50, so start must be 0 and lag must not exceed 25."""
    src = TrajectorySource(coords=brownian_trajectory(51, system), system=system,
                           frame_interval_ps=2.0, temperature_k=300.0, name="edge")
    ds = WindowDataset([src], history_len=2, lag_frames_min=1, lag_frames_max=25, seed=0)
    for i in range(2000):
        item = ds[i]
        assert item["history"].shape[0] == 2
