"""Does the thing actually learn dynamics? A small end-to-end behavioural test.

Every other test checks a contract. This one checks the claim: that training on
lag-labelled windows produces an operator whose *sampled* steps carry the right
lag dependence. The reference process is an Ornstein-Uhlenbeck walk, chosen
because its transition density is known in closed form:

    ``MSD(n) = 2 * d * sigma_eq^2 * (1 - (1-k)^n)``

so the displacement grows with lag and saturates at twice the stationary
variance -- exactly the qualitative signature a real MD propagator has to
reproduce, and one that a model ignoring its lag input cannot fake.

It trains a few-hundred-thousand-parameter model for a thousand CPU steps (about
a minute), so it is marked ``slow`` rather than ``unit``. At that budget the
model still underestimates how much the step grows with lag -- it reaches ~1.9x
against a true 3.5x -- which is why the bounds below are wide. They are set to
catch a model that ignores its lag input, not to certify accuracy.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from md_operator.config import MDOperatorConfig
from md_operator.data.features import synthetic_system
from md_operator.data.trajectory import TrajectorySource, WindowDataset, collate_windows
from md_operator.model import FlowOperator, MDPropagator
from md_operator.rollout import propagate
from md_operator.training import LossConfig, OperatorFlowLoss

K_RELAX = 0.08
NOISE = 0.15
FRAME_PS = 1.0


def _ou_trajectory(n_frames: int, x0: np.ndarray, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    frames = np.empty((n_frames, *x0.shape), dtype=np.float32)
    x = x0.copy()
    for i in range(n_frames):
        x = x + K_RELAX * (x0 - x) + NOISE * rng.standard_normal(x0.shape)
        frames[i] = x
    return frames


def _true_rms_displacement(lag_frames: int) -> float:
    var_eq = NOISE**2 / (1.0 - (1.0 - K_RELAX) ** 2)
    return float(np.sqrt(2.0 * 3.0 * var_eq * (1.0 - (1.0 - K_RELAX) ** lag_frames)))


@pytest.mark.slow
def test_operator_learns_lag_dependent_displacement():
    torch.manual_seed(0)
    system = synthetic_system(n_residues=4, atoms_per_residue=4, seed=0)
    coords = _ou_trajectory(3000, system.reference_xyz[0].numpy(), seed=1)
    source = TrajectorySource(coords, system, frame_interval_ps=FRAME_PS, name="ou")

    cfg = MDOperatorConfig.small(
        learned_topology_conditioning=True,
        history_len=2,
        sigma_data=0.6,
        lag_ref_ps=10.0,
    )
    model = MDPropagator(cfg)
    loss_fn = OperatorFlowLoss(cfg, LossConfig(weighting="edm", self_cond_prob=0.0))
    dataset = WindowDataset([source], history_len=2, lag_frames_min=1, lag_frames_max=40, seed=0)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)

    for step in range(1000):
        batch = collate_windows([dataset[(step * 8 + j) % len(dataset)] for j in range(8)], [source])
        loss, _ = loss_fn(model, batch)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    model.eval()
    flow = FlowOperator(model)
    n_replicas = 24
    many = system.expand(n_replicas)
    start = torch.from_numpy(coords[1000]).float().unsqueeze(0).expand(n_replicas, -1, -1)
    prev = torch.from_numpy(coords[999]).float().unsqueeze(0).expand(n_replicas, -1, -1)
    history = torch.stack([prev, start], dim=1)

    measured = {}
    for lag in (1, 40):
        nxt = propagate(
            flow,
            many,
            history,
            lag_ps=float(lag) * FRAME_PS,
            steps=24,
            sampler="heun",
            generator=torch.Generator().manual_seed(lag),
        )
        disp = torch.linalg.norm(nxt - start, dim=-1)
        measured[lag] = float(torch.sqrt((disp**2).mean()))

    truth_ratio = _true_rms_displacement(40) / _true_rms_displacement(1)
    model_ratio = measured[40] / measured[1]

    # the operator must know that a longer lag means a larger step ...
    assert model_ratio > 1.5, f"no lag dependence learned: {measured}"
    # ... and be in the right ballpark rather than merely monotone
    assert (
        0.4 * truth_ratio < model_ratio < 2.5 * truth_ratio
    ), f"lag scaling off: model {model_ratio:.2f} vs truth {truth_ratio:.2f} ({measured})"
    # absolute scale, generously bounded -- this is 1000 steps of training
    for lag in (1, 40):
        truth = _true_rms_displacement(lag)
        assert 0.3 * truth < measured[lag] < 3.0 * truth, f"lag {lag}: {measured[lag]:.3f} vs {truth:.3f}"
