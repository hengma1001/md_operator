"""End-to-end in one file: build a system, train briefly, roll out.

Runs on CPU in a couple of minutes on a toy Ornstein-Uhlenbeck "trajectory".
Its purpose is to show the shape of the API, not to produce a useful model.

    python examples/quickstart.py
"""

from __future__ import annotations

import numpy as np
import torch

from md_operator import MDOperatorConfig, MDPropagator
from md_operator.data import TrajectorySource, WindowDataset, collate_windows, synthetic_system
from md_operator.model import FlowOperator
from md_operator.rollout import rollout, seed_history
from md_operator.training import LossConfig, OperatorFlowLoss


def toy_trajectory(n_frames: int, x0: np.ndarray, k: float = 0.05, noise: float = 0.2) -> np.ndarray:
    """A stationary random walk around ``x0`` -- a stand-in for equilibrium MD."""
    rng = np.random.default_rng(0)
    frames = np.empty((n_frames, *x0.shape), dtype=np.float32)
    x = x0.copy()
    for i in range(n_frames):
        x = x + k * (x0 - x) + noise * rng.standard_normal(x0.shape)
        frames[i] = x
    return frames


def main() -> None:
    torch.manual_seed(0)

    # 1. A system. In real use this is `from_pdb("protein.pdb")`, or
    #    `SystemConditioning.from_esmfold2_cache(cache_dir, domain)` when the
    #    mol_ensemble_gen featurization cache already exists.
    system = synthetic_system(n_residues=8, atoms_per_residue=4)
    coords = toy_trajectory(2000, system.reference_xyz[0].numpy())
    source = TrajectorySource(coords, system, frame_interval_ps=5.0, name="toy")

    # 2. A model. Defaults match ESMFold2's denoiser so pretrained weights load;
    #    `.small()` is the version that trains on a laptop.
    config = MDOperatorConfig.small(learned_topology_conditioning=True, sigma_data=0.8, lag_ref_ps=50.0)
    model = MDPropagator(config)
    print(f"{model.num_parameters() / 1e6:.2f}M parameters")
    print("dynamics heads (fresh at warm start):", len(model.new_head_parameter_names()), "tensors")

    # 3. Windows at many lags -- this is what makes it an operator family.
    dataset = WindowDataset([source], history_len=config.history_len, lag_frames_min=1, lag_frames_max=50)
    loss_fn = OperatorFlowLoss(config, LossConfig(self_cond_prob=0.0))
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)

    for step in range(300):
        batch = collate_windows([dataset[(step * 8 + j) % len(dataset)] for j in range(8)], [source])
        loss, metrics = loss_fn(model, batch)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 50 == 0:
            print(f"step {step:4d}  loss {metrics['loss']:.4f}  target {metrics['target_scale_A']:.3f} A")

    # 4. Roll it out. One model, queried at two different lags.
    model.eval()
    flow = FlowOperator(model)
    replicas = system.expand(8)
    history = seed_history(replicas.reference_xyz, config.history_len)

    for lag_ps in (5.0, 100.0):
        result = rollout(
            flow, replicas, history, n_steps=5, lag_ps=lag_ps, steps=16, generator=torch.Generator().manual_seed(1)
        )
        print(
            f"lag {lag_ps:6.1f} ps | step displacement {float(result.step_displacement.mean()):.3f} A"
            f" | bond drift {float(result.bond_drift[:, -1].mean()):.3f} A"
        )


if __name__ == "__main__":
    main()
