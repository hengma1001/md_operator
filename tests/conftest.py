#   ---------------------------------------------------------------------------------
#   Copyright (c) 2026 Heng Ma. All rights reserved.
#   Licensed under the MIT License. See LICENSE in project root for information.
#   ---------------------------------------------------------------------------------
"""Shared fixtures. Everything here is CPU-only, offline and small by design.

The point of the suite is the *contracts* -- equivariance, weight compatibility,
window geometry, the encode/decode round trip -- not model quality, so the model
under test is a few-hundred-thousand-parameter version of the real one.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from md_operator.config import MDOperatorConfig
from md_operator.data.features import synthetic_system
from md_operator.data.trajectory import TrajectorySource


@pytest.fixture(autouse=True)
def _deterministic():
    torch.manual_seed(20260918)
    np.random.seed(20260918)


@pytest.fixture
def config() -> MDOperatorConfig:
    return MDOperatorConfig.small(learned_topology_conditioning=True, history_len=2)


@pytest.fixture
def system():
    return synthetic_system(n_residues=6, atoms_per_residue=4, seed=1)


@pytest.fixture
def model(config):
    from md_operator.model import MDPropagator

    net = MDPropagator(config).eval()
    # The dynamics heads are zero-initialized on purpose; a test that ran against
    # zeros would pass for the wrong reason, so perturb everything first.
    with torch.no_grad():
        for p in net.parameters():
            p.add_(0.02 * torch.randn_like(p))
    return net


def brownian_trajectory(n_frames: int, system, *, scale: float = 0.15, seed: int = 0) -> np.ndarray:
    """A toy trajectory: the reference structure under a mean-reverting random walk.

    Ornstein-Uhlenbeck rather than free diffusion so the ensemble is stationary,
    which is what a real equilibrium MD trajectory is and what the lag-dependent
    displacement statistics of the operator are supposed to reproduce.
    """
    rng = np.random.default_rng(seed)
    x0 = system.reference_xyz[0].numpy() if system.reference_xyz is not None else np.zeros((system.num_atoms, 3))
    frames = np.empty((n_frames, *x0.shape), dtype=np.float32)
    x = x0.copy()
    for i in range(n_frames):
        x = x + 0.08 * (x0 - x) + scale * rng.standard_normal(x0.shape)
        frames[i] = x
    return frames


@pytest.fixture
def source(system):
    coords = brownian_trajectory(400, system)
    return TrajectorySource(coords=coords, system=system, frame_interval_ps=2.0, temperature_k=300.0, name="toy")


def reference_denoiser_module():
    """Import ``mol_ensemble_gen.model.denoiser``, or return ``None``.

    The weight-compatibility tests compare against that package's
    reimplementation of the ESMFold2 denoiser, which is the thing a pretrained
    checkpoint is shaped like. It is a sibling checkout rather than a dependency,
    so the tests skip cleanly when it is not present.
    """
    import importlib
    import sys
    from pathlib import Path

    sibling = Path(__file__).resolve().parents[2] / "mol_ensemble_gen" / "src"
    if sibling.is_dir() and str(sibling) not in sys.path:
        sys.path.insert(0, str(sibling))
    try:
        return importlib.import_module("mol_ensemble_gen.model.denoiser")
    except Exception:  # pragma: no cover - depends on the developer's checkout
        return None
