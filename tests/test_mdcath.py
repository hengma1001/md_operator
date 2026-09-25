"""The mdCATH reader: atom remapping, laziness, and the filters that pick domains.

Everything runs against a synthetic HDF5 built in a tmpdir with the same layout
as a real ``mdcath_dataset_<domain>.h5``, so the suite stays offline and fast
while still exercising the indexing that a silent error would corrupt.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

h5py = pytest.importorskip("h5py", reason="mdCATH is stored as HDF5")

from md_operator.data.mdcath import (  # noqa: E402
    MDCATH_FRAME_INTERVAL_PS,
    MDCathTrajectory,
    list_cached_domains,
    load_domain,
    load_domains,
    select_domains,
)

DOMAIN = "9xyzA00"
N_MD_ATOMS = 40  # including hydrogens
N_HEAVY = 20
N_SLOTS = 24  # model slots; 4 never receive an MD coordinate
N_TOKENS = 6
N_FRAMES = 50


@pytest.fixture
def fake_mdcath(tmp_path):
    """A miniature mdCATH file plus the featurization cache that pairs with it."""
    rng = np.random.default_rng(0)
    mdcath_dir = tmp_path / "mdcath"
    mdcath_dir.mkdir()
    coords = {}
    with h5py.File(mdcath_dir / f"mdcath_dataset_{DOMAIN}.h5", "w") as fh:
        group = fh.create_group(DOMAIN)
        for temperature in (320, 450):
            for replica in (0, 1):
                arr = rng.standard_normal((N_FRAMES, N_MD_ATOMS, 3)).astype(np.float32) * 5.0
                group.create_dataset(f"{temperature}/{replica}/coords", data=arr)
                coords[(temperature, replica)] = arr

    cache_dir = tmp_path / "cache"
    domain_dir = cache_dir / DOMAIN
    domain_dir.mkdir(parents=True)

    # heavy atoms are the even indices; every heavy atom but the last four maps
    # to a slot, so present_mask has real False entries to test masking
    heavy_indices = np.arange(0, N_MD_ATOMS, 2, dtype=np.int64)
    gather_md_row = np.arange(N_HEAVY, dtype=np.int64)
    slot_index = np.arange(N_HEAVY, dtype=np.int64)
    present_mask = np.zeros(N_SLOTS, dtype=bool)
    present_mask[slot_index] = True
    np.savez(
        domain_dir / "atom_map.npz",
        num_slots=np.int64(N_SLOTS),
        gather_md_row=gather_md_row,
        slot_index=slot_index,
        present_mask=present_mask,
        n_md_heavy=np.int64(N_HEAVY),
        heavy_indices=heavy_indices,
    )

    tok_idx = torch.arange(N_TOKENS).repeat_interleave(N_SLOTS // N_TOKENS)
    torch.save(
        {
            "ref_pos": torch.randn(1, N_SLOTS, 3).half(),
            "ref_charge": torch.zeros(1, N_SLOTS),
            "ref_mask": torch.ones(1, N_SLOTS, dtype=torch.bool),
            "ref_element": torch.zeros(1, N_SLOTS, 128),
            "ref_atom_name_chars": torch.zeros(1, N_SLOTS, 4, 64),
            "ref_space_uid": tok_idx.unsqueeze(0),
            "tok_idx": tok_idx.unsqueeze(0),
            "s_inputs": torch.randn(1, N_TOKENS, 451).half(),
            "z_trunk": torch.zeros(1, N_TOKENS, N_TOKENS, 256).half(),
            "relative_position_encoding": torch.zeros(1, N_TOKENS, N_TOKENS, 256).half(),
            "token_attention_mask": torch.ones(1, N_TOKENS, dtype=torch.bool),
        },
        domain_dir / "conditioning.pt",
    )
    (domain_dir / "meta.json").write_text(
        json.dumps({"domain": DOMAIN, "length": N_TOKENS, "n_atoms": N_SLOTS, "matched_fraction": 0.99})
    )
    return {"cache_dir": cache_dir, "mdcath_dir": mdcath_dir, "coords": coords, "heavy": heavy_indices}


@pytest.mark.unit
def test_trajectory_remaps_md_atoms_onto_model_slots(fake_mdcath):
    system, sources = load_domain(
        DOMAIN,
        cache_dir=fake_mdcath["cache_dir"],
        mdcath_dir=fake_mdcath["mdcath_dir"],
        temperatures=(320,),
        replicas=(0,),
    )
    traj = sources[0].coords
    assert traj.shape == (N_FRAMES, N_SLOTS, 3)

    raw = fake_mdcath["coords"][(320, 0)]
    frame = traj[7]
    # the mapped slots carry exactly the heavy atoms of that MD frame ...
    assert np.allclose(frame[:N_HEAVY], raw[7][fake_mdcath["heavy"]], atol=1e-6)
    # ... and the unmapped slots stay at zero and are masked out
    assert np.count_nonzero(frame[N_HEAVY:]) == 0
    assert not bool(system.ref_mask[0, N_HEAVY:].any())
    assert bool(system.ref_mask[0, :N_HEAVY].all())


@pytest.mark.unit
def test_hydrogens_are_excluded(fake_mdcath):
    _, sources = load_domain(
        DOMAIN,
        cache_dir=fake_mdcath["cache_dir"],
        mdcath_dir=fake_mdcath["mdcath_dir"],
        temperatures=(320,),
        replicas=(0,),
    )
    raw = fake_mdcath["coords"][(320, 0)][3]
    frame = sources[0].coords[3]
    odd = raw[1::2]  # the hydrogens
    for row in frame[:N_HEAVY]:
        assert not np.any(np.all(np.isclose(odd, row, atol=1e-6), axis=-1))


@pytest.mark.unit
@pytest.mark.parametrize("index", [0, 13, N_FRAMES - 1])
def test_scalar_and_array_indexing_agree(fake_mdcath, index):
    _, sources = load_domain(
        DOMAIN,
        cache_dir=fake_mdcath["cache_dir"],
        mdcath_dir=fake_mdcath["mdcath_dir"],
        temperatures=(320,),
        replicas=(0,),
    )
    traj = sources[0].coords
    assert traj[index].shape == (N_SLOTS, 3)
    assert np.allclose(traj[np.array([index])][0], traj[index])


@pytest.mark.unit
def test_unsorted_indices_come_back_in_the_order_asked(fake_mdcath):
    """h5py needs increasing indices; the wrapper must not leak that constraint."""
    _, sources = load_domain(
        DOMAIN,
        cache_dir=fake_mdcath["cache_dir"],
        mdcath_dir=fake_mdcath["mdcath_dir"],
        temperatures=(320,),
        replicas=(0,),
    )
    traj = sources[0].coords
    order = np.array([9, 2, 30, 2])
    got = traj[order]
    assert got.shape == (4, N_SLOTS, 3)
    for i, frame in enumerate(order):
        assert np.allclose(got[i], traj[int(frame)])


@pytest.mark.unit
def test_trajectory_survives_pickling_into_a_worker(fake_mdcath):
    """DataLoader workers pickle the dataset; a live h5py handle would break that."""
    import pickle

    _, sources = load_domain(
        DOMAIN,
        cache_dir=fake_mdcath["cache_dir"],
        mdcath_dir=fake_mdcath["mdcath_dir"],
        temperatures=(320,),
        replicas=(0,),
    )
    traj = sources[0].coords
    before = traj[5]  # force the handle open
    revived: MDCathTrajectory = pickle.loads(pickle.dumps(traj))
    assert np.allclose(revived[5], before)


@pytest.mark.unit
def test_every_temperature_and_replica_becomes_a_source(fake_mdcath):
    system, sources = load_domain(
        DOMAIN,
        cache_dir=fake_mdcath["cache_dir"],
        mdcath_dir=fake_mdcath["mdcath_dir"],
        temperatures=(320, 450),
        replicas=(0, 1),
    )
    assert len(sources) == 4
    assert sorted({s.temperature_k for s in sources}) == [320.0, 450.0]
    assert all(s.frame_interval_ps == MDCATH_FRAME_INTERVAL_PS for s in sources)
    # one conditioning object shared by all of them, so a batch can expand it
    assert all(s.system is system for s in sources)


@pytest.mark.unit
def test_reference_frame_is_the_first_frame_in_model_slots(fake_mdcath):
    system, sources = load_domain(
        DOMAIN,
        cache_dir=fake_mdcath["cache_dir"],
        mdcath_dir=fake_mdcath["mdcath_dir"],
        temperatures=(320,),
        replicas=(0,),
    )
    assert torch.allclose(system.reference_xyz[0], torch.from_numpy(sources[0].coords[0]))


@pytest.mark.unit
def test_missing_temperatures_are_skipped_not_invented(fake_mdcath):
    _, sources = load_domain(
        DOMAIN,
        cache_dir=fake_mdcath["cache_dir"],
        mdcath_dir=fake_mdcath["mdcath_dir"],
        temperatures=(320, 999),
        replicas=(0,),
    )
    assert len(sources) == 1


@pytest.mark.unit
def test_load_domains_skips_a_broken_domain_and_says_so(fake_mdcath, capsys):
    sources = load_domains(
        [DOMAIN, "notadomain"],
        cache_dir=fake_mdcath["cache_dir"],
        mdcath_dir=fake_mdcath["mdcath_dir"],
        temperatures=(320,),
        replicas=(0,),
    )
    assert len(sources) == 1
    out = capsys.readouterr().out
    assert "skipped 1" in out and "notadomain" in out


@pytest.mark.unit
def test_load_domains_can_be_made_strict(fake_mdcath):
    with pytest.raises(FileNotFoundError):
        load_domains(
            ["notadomain"],
            cache_dir=fake_mdcath["cache_dir"],
            mdcath_dir=fake_mdcath["mdcath_dir"],
            on_error="raise",
            verbose=False,
        )


@pytest.mark.unit
def test_list_cached_domains_reads_only_metadata(fake_mdcath):
    infos = list_cached_domains(fake_mdcath["cache_dir"])
    assert [i.domain for i in infos] == [DOMAIN]
    assert infos[0].length == N_TOKENS and infos[0].n_atoms == N_SLOTS


@pytest.mark.unit
def test_select_domains_is_deterministic_and_respects_its_filters(fake_mdcath):
    kwargs = dict(n=1, min_residues=1, max_residues=100, min_matched=0.9)
    assert select_domains(fake_mdcath["cache_dir"], **kwargs) == [DOMAIN]
    assert select_domains(fake_mdcath["cache_dir"], seed=7, **kwargs) == [DOMAIN]
    with pytest.raises(ValueError, match="only 0 domains"):
        select_domains(fake_mdcath["cache_dir"], n=1, min_residues=1, max_residues=2)
    with pytest.raises(ValueError, match="only 0 domains"):
        select_domains(fake_mdcath["cache_dir"], n=1, min_residues=1, max_residues=100, min_matched=0.999)


@pytest.mark.unit
def test_select_domains_requires_the_trajectory_to_exist(fake_mdcath, tmp_path):
    """The featurization cache is shared with datasets that have no mdCATH file."""
    empty = tmp_path / "nothing_here"
    empty.mkdir()
    with pytest.raises(ValueError, match="only 0 domains"):
        select_domains(fake_mdcath["cache_dir"], mdcath_dir=empty, n=1, min_residues=1, max_residues=100)
    assert select_domains(
        fake_mdcath["cache_dir"], mdcath_dir=fake_mdcath["mdcath_dir"], n=1, min_residues=1, max_residues=100
    ) == [DOMAIN]


@pytest.mark.unit
def test_with_bonds_supplies_connectivity_the_cache_lacks(fake_mdcath):
    """The bonded-geometry loss and the chemistry metric both need this."""
    plain, _ = load_domain(
        DOMAIN,
        cache_dir=fake_mdcath["cache_dir"],
        mdcath_dir=fake_mdcath["mdcath_dir"],
        temperatures=(320,),
        replicas=(0,),
    )
    assert plain.bonds is None

    bonded, _ = load_domain(
        DOMAIN,
        cache_dir=fake_mdcath["cache_dir"],
        mdcath_dir=fake_mdcath["mdcath_dir"],
        temperatures=(320,),
        replicas=(0,),
        with_bonds=True,
    )
    assert bonded.bond_lengths is not None
    if bonded.bonds is not None and bonded.bonds.shape[1]:
        # only unmasked atoms may appear, and never an atom bonded to itself
        assert int(bonded.bonds.max()) < int(bonded.ref_mask[0].sum())
        assert bool((bonded.bonds[0, :, 0] != bonded.bonds[0, :, 1]).all())
