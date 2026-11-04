"""Multi-process contracts, run as real process groups (gloo, CPU, two ranks).

The single-device path is the reference. These check that the parallel one
reproduces it where it promises to (sharded evaluation), and stays coherent
where it cannot (DDP training draws different noise per rank, so the contract
there is that every rank holds the same weights).
"""

from __future__ import annotations

import os
import socket

import numpy as np
import pytest
import torch
import torch.multiprocessing as mp

from md_operator import parallel

WORLD = 2


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _launch(fn, *args) -> list:
    """Run ``fn(*args)`` on ``WORLD`` gloo ranks; return each rank's result."""
    port = _free_port()
    ctx = mp.get_context("spawn")
    queue = ctx.SimpleQueue()
    procs = [ctx.Process(target=_rank_main, args=(r, port, queue, fn, args)) for r in range(WORLD)]
    for p in procs:
        p.start()
    results = dict(queue.get() for _ in range(WORLD))  # before join: a full pipe would deadlock it
    for p in procs:
        p.join(timeout=300)
    for r in range(WORLD):
        if isinstance(results[r], BaseException):
            raise results[r]
    return [results[r] for r in range(WORLD)]


def _rank_main(rank, port, queue, fn, args):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), WORLD_SIZE=str(WORLD),
                      RANK=str(rank), LOCAL_RANK=str(rank))
    try:
        parallel.init("cpu", quiet_workers=False)
        out = fn(*args)
    except BaseException as exc:  # pragma: no cover -- surfaced in the parent
        out = exc
    finally:
        parallel.finish()
    queue.put((rank, out))


def _toy():
    from conftest import brownian_trajectory
    from md_operator.config import MDOperatorConfig
    from md_operator.data.features import synthetic_system
    from md_operator.data.trajectory import TrajectorySource
    from md_operator.model import MDPropagator

    torch.manual_seed(0)
    system = synthetic_system(n_residues=6, atoms_per_residue=4, seed=1)
    source = TrajectorySource(coords=brownian_trajectory(400, system), system=system,
                              frame_interval_ps=2.0, temperature_k=300.0, name="toy")
    net = MDPropagator(MDOperatorConfig.small(learned_topology_conditioning=True, history_len=2)).eval()
    with torch.no_grad():
        for p in net.parameters():
            p.add_(0.02 * torch.randn_like(p))
    return net, system, source


# ---------------------------------------------------------------- workers --
def _square_in_order(items):
    return parallel.map_ordered(lambda x: (x * x, parallel.rank()), items)


def _sharded_endpoints():
    from md_operator.evaluation import Sampler, bonded_geometry, per_atom_mobility, step_size_response

    net, system, source = _toy()
    smp = Sampler(model=net, device="cpu", n_samples=2, ode_steps=2)
    steps = step_size_response(smp, system, source, lags=[2, 4], n_starts=5)
    mob = per_atom_mobility(smp, system, source, lag=2, n_starts=5)
    bond = bonded_geometry(smp, system, source, lag=2, n_starts=5)
    return {
        "model_steps": [s["model_steps_A"].tolist() for s in steps],
        "md_steps": [s["md_steps_A"].tolist() for s in steps],
        "mobility": mob["model_profile_A"],
        "bond": bond["model_bond_rms_per_start_A"].tolist(),
    }


def _ddp_train(out_dir):
    from md_operator.data.trajectory import WindowDataset
    from md_operator.training import TrainConfig, Trainer

    net, _, source = _toy()
    ds = WindowDataset([source], history_len=2, lag_frames_max=20, seed=0)
    cfg = TrainConfig(steps=3, batch_size=4, warmup_steps=1, log_every=1, val_every=10**6, ckpt_every=10**6,
                      out_dir=out_dir, device="cpu", amp_dtype="none", ema_decay=0.0)
    trainer = Trainer(net.train(), ds, cfg)
    summary = trainer.train()
    # numpy, not a tensor: torch ships tensors between processes by shared fd,
    # which is gone once this rank exits
    flat = torch.cat([p.detach().flatten() for p in trainer.model.parameters()]).numpy()
    return {"summary": summary, "weights": flat, "logged_loss": trainer.history[-1]["loss"]}


def _odd_batch(out_dir):
    from md_operator.data.trajectory import WindowDataset
    from md_operator.training import TrainConfig, Trainer

    net, _, source = _toy()
    ds = WindowDataset([source], history_len=2, lag_frames_max=20, seed=0)
    try:
        Trainer(net, ds, TrainConfig(batch_size=3, out_dir=out_dir, device="cpu"))
    except ValueError as exc:
        return str(exc)
    return "no error"


# ------------------------------------------------------------------ tests --
@pytest.mark.unit
def test_single_process_helpers_are_no_ops():
    assert parallel.world_size() == 1 and parallel.is_main()
    assert parallel.map_ordered(lambda x: x + 1, [1, 2, 3]) == [2, 3, 4]
    assert parallel.gather("x") == ["x"] and parallel.broadcast(5) == 5


@pytest.mark.unit
def test_map_ordered_deals_round_robin_and_returns_the_serial_order():
    results = _launch(_square_in_order, list(range(7)))
    assert results[0] == results[1], "every rank must get the full list"
    assert [v for v, _ in results[0]] == [x * x for x in range(7)]
    assert [r for _, r in results[0]] == [i % WORLD for i in range(7)], "items should alternate ranks"


@pytest.mark.unit
def test_sharded_evaluation_reproduces_the_serial_numbers():
    """Per-start seeding is what makes this exact, not approximately equal."""
    serial = _sharded_endpoints()
    sharded = _launch(_sharded_endpoints)
    for key in serial:
        assert sharded[0][key] == sharded[1][key], f"ranks disagree on {key}"
        np.testing.assert_allclose(sharded[0][key], serial[key], rtol=0, atol=1e-6, err_msg=key)


@pytest.mark.unit
def test_ddp_training_keeps_every_rank_on_the_same_weights(tmp_path):
    results = _launch(_ddp_train, str(tmp_path))
    np.testing.assert_array_equal(results[0]["weights"], results[1]["weights"])
    assert results[0]["logged_loss"] == results[1]["logged_loss"], "the log should average over ranks"
    assert results[0]["summary"]["world_size"] == WORLD
    assert (tmp_path / "final.pt").exists() and (tmp_path / "history.json").exists()


@pytest.mark.unit
def test_the_global_batch_must_divide_across_ranks(tmp_path):
    assert "must divide" in _launch(_odd_batch, str(tmp_path))[0]
