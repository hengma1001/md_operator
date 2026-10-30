"""The CLI is a thin shell over the API, so the tests check the wiring, not logic."""

from __future__ import annotations

import numpy as np
import pytest

from md_operator.cli import main

pytest.importorskip("yaml", reason="the CLI needs pyyaml")
pytest.importorskip("mdtraj", reason="the CLI reads topologies with mdtraj")

_PDB = """\
ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00  0.00           N
ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00  0.00           C
ATOM      3  C   ALA A   1       2.009   1.420   0.000  1.00  0.00           C
ATOM      4  O   ALA A   1       1.251   2.390   0.000  1.00  0.00           O
ATOM      5  N   GLY A   2       3.332   1.540   0.000  1.00  0.00           N
ATOM      6  CA  GLY A   2       3.988   2.841   0.000  1.00  0.00           C
ATOM      7  C   GLY A   2       5.500   2.700   0.000  1.00  0.00           C
ATOM      8  O   GLY A   2       6.036   1.593   0.000  1.00  0.00           O
TER
END
"""


@pytest.fixture
def workspace(tmp_path):
    import yaml

    from md_operator.data.features import from_pdb

    pdb = tmp_path / "pep.pdb"
    pdb.write_text(_PDB)
    system, xyz = from_pdb(pdb)

    rng = np.random.default_rng(0)
    frames = np.stack([xyz + 0.2 * rng.standard_normal(xyz.shape) for _ in range(120)]).astype(np.float32)
    traj = tmp_path / "traj.npy"
    np.save(traj, frames)

    spec = {
        "data": [
            {
                "name": "pep",
                "topology": str(pdb),
                "trajectory": str(traj),
                "frame_interval_ps": 1.0,
                "temperature_k": 300.0,
            }
        ],
        "model": {
            **{k: v for k, v in _small().items()},
        },
        "window": {"lag_frames_min": 1, "lag_frames_max": 10},
        "train": {
            "steps": 2,
            "batch_size": 2,
            "warmup_steps": 1,
            "log_every": 1,
            "val_every": 1000,
            "ckpt_every": 1000,
            "device": "cpu",
            "amp_dtype": "none",
            "out_dir": str(tmp_path / "run"),
        },
    }
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(spec))
    return {"config": config, "pdb": pdb, "out": tmp_path / "run"}


def _small() -> dict:
    from md_operator.config import MDOperatorConfig

    return MDOperatorConfig.small(learned_topology_conditioning=True).to_dict()


@pytest.mark.unit
def test_train_then_info_then_rollout(workspace, tmp_path, capsys):
    assert main(["train", str(workspace["config"])]) == 0
    ckpt = workspace["out"] / "final.pt"
    assert ckpt.exists()

    assert main(["info", str(ckpt)]) == 0
    assert "model_config" in capsys.readouterr().out

    out = tmp_path / "rollout.npy"
    assert (
        main(
            [
                "rollout",
                str(ckpt),
                "--topology",
                str(workspace["pdb"]),
                "--out",
                str(out),
                "--steps",
                "2",
                "--lag-ps",
                "5",
                "--ode-steps",
                "3",
                "--replicas",
                "2",
                "--device",
                "cpu",
            ]
        )
        == 0
    )
    frames = np.load(out)
    assert frames.shape[:2] == (2, 2)
    assert np.isfinite(frames).all()


@pytest.mark.unit
def test_out_dir_flag_overrides_the_config(workspace, tmp_path):
    override = tmp_path / "elsewhere"
    assert main(["train", str(workspace["config"]), "--out-dir", str(override)]) == 0
    assert (override / "final.pt").exists()


@pytest.mark.unit
def test_train_reports_an_atom_count_mismatch(workspace, tmp_path):
    import yaml

    spec = yaml.safe_load(workspace["config"].read_text())
    bad = tmp_path / "bad.npy"
    np.save(bad, np.zeros((50, 3, 3), dtype=np.float32))
    spec["data"][0]["trajectory"] = str(bad)
    config = tmp_path / "bad.yaml"
    config.write_text(yaml.safe_dump(spec))
    with pytest.raises(ValueError, match="heavy-atom selection"):
        main(["train", str(config)])


@pytest.mark.unit
def test_unknown_command_exits_nonzero():
    with pytest.raises(SystemExit):
        main(["simulate"])


@pytest.mark.unit
def test_from_scratch_and_seed_flags_are_recorded_in_the_checkpoint(workspace, tmp_path):
    """A checkpoint must say how it was initialized; the warm-started runs did not."""
    import torch
    import yaml

    spec = yaml.safe_load(workspace["config"].read_text())
    spec["pretrained"] = str(tmp_path / "does_not_exist.pt")  # would fail if it were loaded
    config = tmp_path / "warm.yaml"
    config.write_text(yaml.safe_dump(spec))

    out = tmp_path / "scratch"
    assert main(["train", str(config), "--from-scratch", "--seed", "3", "--steps", "1", "--out-dir", str(out)]) == 0
    train_config = torch.load(out / "final.pt", map_location="cpu", weights_only=False)["train_config"]
    assert train_config["init_from"] is None
    assert train_config["seed"] == 3
    assert train_config["steps"] == 1


@pytest.mark.unit
def test_the_seed_fixes_the_initial_weights(workspace, tmp_path):
    """Same seed, same start: that is what pairs two arms of an A/B.

    Without seeding before construction the weights came off an unseeded
    generator and differed on every launch.
    """
    import torch
    import yaml

    spec = yaml.safe_load(workspace["config"].read_text())
    spec["train"]["steps"] = 0
    config = tmp_path / "zero.yaml"
    config.write_text(yaml.safe_dump(spec))

    def weights(seed, name):
        out = tmp_path / name
        assert main(["train", str(config), "--seed", str(seed), "--out-dir", str(out)]) == 0
        return torch.load(out / "final.pt", map_location="cpu", weights_only=False)["model"]

    a, b, c = weights(1, "a"), weights(1, "b"), weights(2, "c")
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert not all(torch.equal(a[k], c[k]) for k in a)
