"""Multi-GPU plumbing: one process per device, launched by ``torchrun``.

    torchrun --nproc-per-node 4 .venv/bin/md-operator train cfg.yaml
    torchrun --nproc-per-node 4 examples/eval_bba.py ckpt.pt --out eval.json

Without ``torchrun`` (no ``WORLD_SIZE`` in the environment) every helper here
is a no-op and the code runs exactly as it does on one device. That is the
point of keeping it in one place: the single-GPU path is the reference, and the
parallel path has to reproduce it rather than replace it.

Two kinds of parallelism use it:

* **Training** is data parallel (:class:`~torch.nn.parallel.DistributedDataParallel`).
  ``batch_size`` stays the *global* batch, so a run means the same optimization
  problem at any world size: the same steps, epochs and learning rate. Only the
  wall clock changes.
* **Evaluation** shards start points. Every draw is seeded by its start, so
  :func:`map_ordered` returns the same values in the same order as a serial loop.
  Up to GPU float nondeterminism, the numbers do not depend on the world size.
"""

from __future__ import annotations

import os
import sys
from typing import Callable, Iterable, TypeVar

import torch
import torch.distributed as dist

__all__ = [
    "barrier",
    "broadcast",
    "device_for_rank",
    "finish",
    "gather",
    "init",
    "is_main",
    "map_ordered",
    "rank",
    "world_size",
]

T = TypeVar("T")
R = TypeVar("R")


def init(device: str | None = None, *, quiet_workers: bool = True) -> str:
    """Join the process group if launched by ``torchrun``; return this rank's device.

    Uses NCCL on CUDA and gloo otherwise. Ranks other than 0 have stdout sent to
    ``/dev/null`` unless ``quiet_workers`` is false, so a script prints once, not
    once per GPU. Stderr is left alone, so a crash on any rank is still visible.
    """
    if "WORLD_SIZE" not in os.environ or int(os.environ["WORLD_SIZE"]) <= 1:
        return device or ("cuda" if torch.cuda.is_available() else "cpu")
    if not dist.is_initialized():
        use_cuda = torch.cuda.is_available() and not (device or "").startswith("cpu")
        if use_cuda:
            torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
        dist.init_process_group("nccl" if use_cuda else "gloo")
    if quiet_workers and not is_main():
        sys.stdout = open(os.devnull, "w")  # noqa: SIM115 -- lives as long as the process
    return device_for_rank(device)


def device_for_rank(device: str | None = None) -> str:
    """``cuda:<local rank>`` under a CUDA process group, else ``device`` unchanged."""
    if dist.is_initialized() and dist.get_backend() == "nccl":
        return f"cuda:{int(os.environ.get('LOCAL_RANK', 0))}"
    return device or ("cuda" if torch.cuda.is_available() else "cpu")


def rank() -> int:
    return dist.get_rank() if dist.is_initialized() else 0


def world_size() -> int:
    return dist.get_world_size() if dist.is_initialized() else 1


def is_main() -> bool:
    return rank() == 0


def barrier() -> None:
    if dist.is_initialized():
        dist.barrier()


def broadcast(obj: T, src: int = 0) -> T:
    """``obj`` as rank ``src`` has it, on every rank."""
    if not dist.is_initialized():
        return obj
    box = [obj]
    dist.broadcast_object_list(box, src=src)
    return box[0]


def gather(obj: T) -> list[T]:
    """Every rank's ``obj``, in rank order, on every rank (``[obj]`` on one device)."""
    if not dist.is_initialized():
        return [obj]
    parts: list = [None] * world_size()
    dist.all_gather_object(parts, obj)
    return parts


def map_ordered(fn: Callable[[T], R], items: Iterable[T]) -> list[R]:
    """``[fn(x) for x in items]``, with the items split across ranks.

    Items are dealt round-robin, so neighbouring starts (which tend to cost the
    same) land on different ranks. Every rank gets the full list back, in the
    original order. Results travel by pickle, so ``fn`` should return CPU
    values, not CUDA tensors.
    """
    items = list(items)
    if world_size() == 1:
        return [fn(x) for x in items]
    me, n = rank(), world_size()
    mine = [(i, fn(x)) for i, x in enumerate(items) if i % n == me]
    out: list = [None] * len(items)
    for part in gather(mine):
        for i, r in part:
            out[i] = r
    return out


def finish() -> None:
    """Leave the process group, if one was joined."""
    if dist.is_initialized():
        dist.destroy_process_group()
