"""The trainer for the MD operator.

Deliberately small: an optimizer, a cosine schedule, an EMA, gradient clipping,
checkpoints and a validation pass. Under ``torchrun`` it is data parallel (see
:mod:`md_operator.parallel`). ``batch_size`` stays the global batch, so the run
is the same optimization problem at any world size, only faster.

Two details that are not boilerplate:

* **The dynamics heads get their own learning rate.** A warm-started backbone is
  already near a good solution while ``state_linear`` and the lag embedding start
  at exactly zero; training both at one rate either creeps on the new heads or
  wrecks the old ones. The default is a 10x multiplier on the new parameters.
* **Validation is seeded.** With the noise draw coming off the global RNG, two
  evaluations of the same weights differ by a few percent -- the same order as
  the improvements being measured between checkpoints.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler

from .. import parallel
from ..config import MDOperatorConfig
from ..data.trajectory import GroupedBatchSampler, WindowDataset, collate_windows
from ..model.propagator import MDPropagator, rekey_legacy_spectral
from .loss import LossConfig, OperatorFlowLoss

__all__ = ["EMA", "TrainConfig", "Trainer"]


@dataclass
class TrainConfig:
    """Optimization settings. The model's own shape lives in ``MDOperatorConfig``."""

    steps: int = 10_000
    batch_size: int = 8
    lr: float = 1e-4
    new_head_lr_multiplier: float = 10.0
    weight_decay: float = 0.01
    warmup_steps: int = 500
    grad_clip: float = 1.0
    ema_decay: float = 0.999
    amp_dtype: str = "bfloat16"  # "bfloat16", "float16" or "none"
    num_workers: int = 0
    log_every: int = 50
    val_every: int = 1000
    val_batches: int = 20
    ckpt_every: int = 1000
    out_dir: str = "runs/md_operator"
    seed: int = 0
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    loss: LossConfig = field(default_factory=LossConfig)
    #: Noise levels, as multiples of ``sigma_data``, at which validation also
    #: reports the unweighted ``y0`` error -- ``val_rmse_A@<k>sd`` in the
    #: history. ``e^-3 .. e^3`` spans +-2 standard deviations of the training
    #: band. Two reasons it exists: ``val_loss_flow`` is scaled by the run's own
    #: weighting and so cannot compare runs that differ in it, and a weighting
    #: change *moves* error between noise levels, which a single average hides.
    #: Empty disables it.
    val_sigma_grid: tuple[float, ...] = tuple(math.exp(k) for k in range(-3, 4))
    #: Seed of the fixed-grid validation noise. Deliberately not derived from
    #: ``seed``: runs that differ in training seed must still be scored on the
    #: same draws, or seed-to-seed spread picks up validation noise. (The
    #: band-sampled pass keeps ``seed + 1`` so earlier histories stay comparable.)
    val_seed: int = 1234
    #: Where the weights started -- a checkpoint path, or ``None`` for random
    #: initialization. Recorded so a checkpoint says how it was made; once the
    #: warm-start file was gone, nothing in the runs trained from it did.
    init_from: str | None = None

    # ------------------------------------------------------------- wandb ----
    #: Weights & Biases project. ``None`` disables it entirely -- nothing is
    #: imported and no network call is made, which is what the tests run under.
    #: Only rank 0 logs; the metrics it sends are already averaged over ranks.
    wandb_project: str | None = None
    wandb_entity: str | None = None
    wandb_run_name: str | None = None
    #: ``online``, ``offline``, ``disabled``, or ``None`` to let wandb read it
    #: from the environment (``WANDB_MODE``), which is the default -- setting it
    #: here would silently beat the env var, and `WANDB_MODE=offline` has to
    #: mean offline. A run that cannot reach the server falls back to
    #: ``offline`` with a warning rather than dying: a multi-day job must not be
    #: lost to a logging outage, and an offline run can be pushed later with
    #: ``wandb sync``.
    wandb_mode: str | None = None
    wandb_tags: tuple[str, ...] = ()
    #: Free text on the run page -- what this run is for, in one line.
    wandb_notes: str | None = None


class EMA:
    """Exponential moving average of the parameters, kept on the model's device."""

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.decay = decay
        self.shadow = {k: v.detach().clone().float() for k, v in model.state_dict().items() if v.is_floating_point()}

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.shadow[k].mul_(self.decay).add_(v.detach().float(), alpha=1.0 - self.decay)

    def state_dict(self) -> dict:
        return self.shadow

    @torch.no_grad()
    def copy_to(self, model: nn.Module) -> None:
        own = model.state_dict()
        for k, v in self.shadow.items():
            own[k].copy_(v.to(own[k].dtype))


def _mean_over_ranks(values: dict[str, float]) -> dict[str, float]:
    """Average logged metrics over ranks, so a log line describes the global batch."""
    if parallel.world_size() == 1:
        return values
    parts: list = [None] * parallel.world_size()
    torch.distributed.all_gather_object(parts, values)
    keys = set().union(*parts)
    return {k: sum(p[k] for p in parts if k in p) / sum(1 for p in parts if k in p) for k in keys}


def _cosine_lr(step: int, cfg: TrainConfig) -> float:
    if step < cfg.warmup_steps:
        return (step + 1) / max(1, cfg.warmup_steps)
    progress = (step - cfg.warmup_steps) / max(1, cfg.steps - cfg.warmup_steps)
    return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))


class Trainer:
    """Train an :class:`MDPropagator` on windowed trajectories."""

    def __init__(
        self,
        model: MDPropagator,
        train_dataset: WindowDataset,
        config: TrainConfig | None = None,
        val_dataset: WindowDataset | None = None,
        extra_val: dict[str, WindowDataset] | None = None,
        wandb_config: dict | None = None,
    ) -> None:
        self.cfg = config or TrainConfig()
        self.model = model.to(self.cfg.device)
        self.world = parallel.world_size()
        if self.cfg.batch_size % self.world:
            raise ValueError(f"batch_size {self.cfg.batch_size} is the global batch and must divide by "
                             f"the world size {self.world}")
        if self.world > 1 and self.cfg.loss.semigroup_weight > 0:
            # several differentiated forwards per backward, which DDP's reducer rejects
            raise NotImplementedError("the semigroup penalty is not supported under DDP; train it on one GPU")
        # The training forward goes through DDP so gradients are averaged across
        # ranks. Validation, the EMA and checkpoints use the bare module.
        self.net = self.model
        if self.world > 1:
            dev = torch.device(self.cfg.device)
            self.net = DistributedDataParallel(self.model, device_ids=[dev.index] if dev.type == "cuda" else None)
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        # Named validation sets scored alongside the main one and logged under
        # ``<label>/<metric>``. The production mixture uses one: the fast-folder
        # relatives that were pulled out of training. They sit *inside* the main
        # validation list too, where they are ~10% of the draws and are mutants
        # of two proteins, so the pooled number alone cannot be read -- this is
        # what says whether it is being dragged.
        self.extra_val = dict(extra_val or {})
        self.loss_fn = OperatorFlowLoss(model.config, self.cfg.loss)
        self.out_dir = Path(self.cfg.out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)

        new_names = set(model.new_head_parameter_names())
        new_params = [p for n, p in model.named_parameters() if n in new_names and p.requires_grad]
        base_params = [p for n, p in model.named_parameters() if n not in new_names and p.requires_grad]
        self.optimizer = torch.optim.AdamW(
            [
                {"params": base_params, "lr": self.cfg.lr},
                {"params": new_params, "lr": self.cfg.lr * self.cfg.new_head_lr_multiplier},
            ],
            weight_decay=self.cfg.weight_decay,
            betas=(0.9, 0.95),
        )
        self._base_lrs = [g["lr"] for g in self.optimizer.param_groups]
        self.ema = EMA(self.model, self.cfg.ema_decay) if self.cfg.ema_decay > 0 else None
        # fp16 autocast underflows small gradients without a scaler; bf16 has the
        # exponent range of fp32 and needs none.
        self._scaler = torch.amp.GradScaler("cuda", enabled=self._amp_dtype() is torch.float16)
        self.step = 0
        self.history: list[dict] = []
        self._wandb = self._init_wandb(model, wandb_config)

    # ---------------------------------------------------------------- wandb --
    def _init_wandb(self, model: MDPropagator, extra: dict | None):
        """Start the run on rank 0, or return ``None`` if wandb is not configured.

        Never fatal. A 200k-step job must not be lost because a logging server
        is unreachable or a key has expired, so a failed ``online`` init retries
        ``offline`` (the run is then on disk and ``wandb sync`` pushes it later)
        and a failure after that gives up logging and trains on.
        """
        if not self.cfg.wandb_project or not parallel.is_main():
            return None
        try:
            import wandb
        except ImportError as exc:  # asked for explicitly, so say so rather than skipping
            raise ImportError(
                "wandb_project is set but wandb is not installed -- `uv pip install wandb`, "
                "or clear wandb_project to train without it"
            ) from exc

        cfg = {"train": asdict(self.cfg), "model": asdict(model.config), "world_size": self.world,
               "parameters": model.num_parameters(), **(extra or {})}
        # `None` means "whatever WANDB_MODE says"; passing mode= would beat the
        # env var, so it is only passed when the config actually set one.
        modes = [self.cfg.wandb_mode] + (["offline"] if self.cfg.wandb_mode in (None, "online") else [])
        for mode in modes:
            try:
                run = wandb.init(
                    project=self.cfg.wandb_project, entity=self.cfg.wandb_entity,
                    name=self.cfg.wandb_run_name, notes=self.cfg.wandb_notes,
                    tags=list(self.cfg.wandb_tags) or None,
                    dir=str(self.out_dir), config=cfg,
                    **({} if mode is None else {"mode": mode}),
                )
                print(f"[wandb] {mode or 'from env'}: {getattr(run, 'url', None) or self.out_dir}", flush=True)
                return run
            except Exception as exc:  # noqa: BLE001 -- any failure here is non-fatal by design
                print(f"[wandb] {mode or 'from env'} init failed ({type(exc).__name__}: {exc})", flush=True)
        print("[wandb] logging disabled for this run; training continues", flush=True)
        return None

    def _wandb_log(self, row: dict, prefix: str) -> None:
        """Send one row under ``<prefix>/``, never raising into the training loop."""
        if self._wandb is None:
            return
        try:
            self._wandb.log({f"{prefix}/{k}": v for k, v in row.items() if k != "step"}, step=self.step)
        except Exception as exc:  # noqa: BLE001
            print(f"[wandb] log failed at step {self.step} ({type(exc).__name__}: {exc})", flush=True)

    # ------------------------------------------------------------- plumbing --
    def _loader(self, dataset: WindowDataset, shuffle: bool, distributed: bool = False) -> DataLoader:
        """``distributed`` gives each rank its own slice, at ``batch_size / world`` per rank.

        A mixture dataset sets ``group_size > 1`` so that neighbouring indices share
        a trajectory; that only pays off if the batching keeps neighbours together,
        so it gets :class:`GroupedBatchSampler` (which shards across ranks itself)
        in place of shuffling and :class:`DistributedSampler`.
        """
        sources = dataset.sources
        world = self.world if distributed and self.world > 1 else 1
        per_rank = self.cfg.batch_size // world
        if getattr(dataset, "group_size", 1) > 1:
            batcher = GroupedBatchSampler(
                len(dataset), dataset.group_size, per_rank,
                rank=parallel.rank() if world > 1 else 0, world_size=world,
                shuffle=shuffle, seed=self.cfg.seed,
            )
            return DataLoader(
                dataset,
                batch_sampler=batcher,
                num_workers=self.cfg.num_workers,
                collate_fn=lambda b: collate_windows(b, sources),
                persistent_workers=self.cfg.num_workers > 0,
            )
        sampler = None
        if world > 1:
            sampler = DistributedSampler(dataset, shuffle=shuffle, seed=self.cfg.seed, drop_last=True)
        return DataLoader(
            dataset,
            batch_size=per_rank,
            shuffle=shuffle and sampler is None,
            sampler=sampler,
            num_workers=self.cfg.num_workers,
            drop_last=True,
            collate_fn=lambda b: collate_windows(b, sources),
            persistent_workers=self.cfg.num_workers > 0,
        )

    def _to_device(self, batch: dict) -> dict:
        dev = self.cfg.device
        out = dict(batch)
        out["system"] = batch["system"].to(dev)
        for k in ("history", "target", "lag_ps", "temperature_k"):
            if k in out and out[k] is not None:
                out[k] = out[k].to(dev)
        return out

    def _amp_dtype(self):
        if self.cfg.amp_dtype == "none" or not self.cfg.device.startswith("cuda"):
            return None
        if self.cfg.amp_dtype not in ("bfloat16", "float16"):
            raise ValueError(f"amp_dtype must be 'bfloat16', 'float16' or 'none', got {self.cfg.amp_dtype!r}")
        return torch.bfloat16 if self.cfg.amp_dtype == "bfloat16" else torch.float16

    def _autocast(self):
        """Autocast for the training step, with the weight-cast cache **off**.

        This is not a performance knob, it is a correctness one. Autocast caches
        the low-precision copy it makes of each ``nn.Linear`` weight. The
        self-conditioning pass in :class:`~md_operator.training.loss.OperatorFlowLoss`
        runs under ``no_grad`` *inside* this region, so it fills that cache with
        copies that carry no autograd history; the real forward then reuses them
        and the fp32 parameters are never added to the graph. The symptom is
        silent and total -- ``p.grad is None`` for **100% of the weights**, with
        only LayerNorm and adaLN scales (which autocast keeps in fp32, and so
        never caches) still training. The loss still falls, because renormalizing
        a warm-started network goes a long way, so nothing looks wrong.

        It escapes notice even more easily because the self-conditioning pass is
        skipped when no sample is drawn for it, which happens with probability
        ``(1 - self_cond_prob) ** batch_size``. At batch 8 that is 1 step in 256
        and the heads creep along; at batch 32 it never happens and they stay at
        exactly their initialization. Four training runs were lost to this before
        the batch-size dependence gave it away.

        Disabling the cache costs one weight cast per layer per forward.
        """
        dtype = self._amp_dtype()
        if dtype is None:
            return torch.autocast(device_type="cpu", enabled=False)
        return torch.autocast(device_type="cuda", dtype=dtype, cache_enabled=False)

    # ---------------------------------------------------------------- train --
    def train(self) -> dict:
        """Run the training loop to ``cfg.steps``, checkpointing as it goes."""
        # Each rank draws its own noise; with one seed they would all noise their
        # different windows identically. Rank 0 keeps the single-GPU seed.
        torch.manual_seed(self.cfg.seed + parallel.rank())
        loader = self._loader(self.train_dataset, shuffle=True, distributed=True)
        self.model.train()
        started = time.time()
        running: dict[str, float] = {}
        epoch = 0

        while self.step < self.cfg.steps:
            for s_ in (loader.batch_sampler, loader.sampler):
                if hasattr(s_, "set_epoch"):
                    s_.set_epoch(epoch)
                    break
            epoch += 1
            for batch in loader:
                if self.step >= self.cfg.steps:
                    break
                batch = self._to_device(batch)

                scale = _cosine_lr(self.step, self.cfg)
                for group, base in zip(self.optimizer.param_groups, self._base_lrs):
                    group["lr"] = base * scale

                self.loss_fn.step = self.step
                with self._autocast():
                    loss, metrics = self.loss_fn(self.net, batch)
                self.optimizer.zero_grad(set_to_none=True)
                self._scaler.scale(loss).backward()
                self._scaler.unscale_(self.optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
                self._scaler.step(self.optimizer)
                self._scaler.update()
                if self.ema is not None:
                    self.ema.update(self.model)

                if self.step == 0:
                    self._assert_all_parameters_train()

                metrics["grad_norm"] = float(grad_norm)
                metrics["lr"] = self.optimizer.param_groups[0]["lr"]
                for k, v in metrics.items():
                    running[k] = running.get(k, 0.0) + v
                self.step += 1

                if self.step % self.cfg.log_every == 0:
                    running = _mean_over_ranks(running)
                    row = {k: v / self.cfg.log_every for k, v in running.items()}
                    row.update(step=self.step, elapsed_s=round(time.time() - started, 1))
                    self.history.append(row)
                    self._wandb_log(row, "train")
                    print(
                        f"[{self.step:>7}] loss {row['loss']:.4f}  "
                        f"rmse {row.get('target_rmse_A', float('nan')):.3f} A  "
                        f"lr {row['lr']:.2e}  |g| {row['grad_norm']:.2f}",
                        flush=True,
                    )
                    running = {}

                # Validation and checkpoints run on rank 0 alone, so they are the
                # single-GPU numbers exactly; the other ranks wait for it.
                if self.val_dataset is not None and self.step % self.cfg.val_every == 0:
                    if parallel.is_main():
                        val = self.validate()
                        print(f"[{self.step:>7}] val {val}", flush=True)
                        self.history.append({"step": self.step, **{f"val_{k}": v for k, v in val.items()}})
                        # `relatives/loss` keeps its slash, so it lands under
                        # val/relatives/ in wandb and plots next to val/loss.
                        self._wandb_log(val, "val")
                    parallel.barrier()

                if self.step % self.cfg.ckpt_every == 0 and parallel.is_main():
                    self.save(self.out_dir / f"step_{self.step:08d}.pt")

        if parallel.is_main():
            self.save(self.out_dir / "final.pt")
            (self.out_dir / "history.json").write_text(json.dumps(self.history, indent=2))
        parallel.barrier()
        summary = {"steps": self.step, "elapsed_s": time.time() - started, "world_size": self.world}
        if self._wandb is not None:
            try:
                self._wandb.summary.update(summary)
                self._wandb.finish()
            except Exception as exc:  # noqa: BLE001 -- the run is already saved on disk
                print(f"[wandb] finish failed ({type(exc).__name__}: {exc})", flush=True)
        return summary

    def _assert_all_parameters_train(self) -> None:
        """Fail loudly at step 0 if any parameter is not in the autograd graph.

        A trainable parameter with ``grad is None`` after a backward pass is
        always a bug, and it is one the loss curve cannot show you: a partly
        frozen network still optimizes whatever is left, so training looks
        healthy. An autocast caching interaction once froze 100% of the weights
        here and cost four runs before the exact zeros in a checkpoint gave it
        away. One pass over the parameters, once, is cheap insurance against the
        next variant of that.
        """
        dead = [n for n, p in self.model.named_parameters() if p.requires_grad and p.grad is None]
        if dead:
            raise RuntimeError(
                f"{len(dead)} of {sum(1 for _ in self.model.parameters())} parameters received no "
                f"gradient on the first step, so they will never train: {dead[:6]}"
                + (" ..." if len(dead) > 6 else "")
                + ". This is usually an autograd-graph break (a no_grad region, a detach, or an "
                "autocast weight-cast cache), not a learning-rate problem."
            )

    @torch.no_grad()
    def _val_pass(self, loader) -> dict:
        """Mean metrics over ``val_batches`` batches, on the same seed every time."""
        gen = torch.Generator(device=self.cfg.device).manual_seed(self.cfg.seed + 1)
        totals: dict[str, float] = {}
        n = 0
        for i, batch in enumerate(loader):
            if i >= self.cfg.val_batches:
                break
            batch = self._to_device(batch)
            with self._autocast():
                _, metrics = self.loss_fn(self.model, batch, generator=gen)
            for k, v in metrics.items():
                totals[k] = totals.get(k, 0.0) + v
            n += 1
        return {k: round(v / max(n, 1), 5) for k, v in totals.items()}

    @torch.no_grad()
    def validate(self) -> dict:
        """Seeded validation pass -- the seed is what makes runs comparable."""
        if self.val_dataset is None:
            return {}
        self.model.eval()
        loader = self._loader(self.val_dataset, shuffle=False)
        out = self._val_pass(loader)
        for label, ds in self.extra_val.items():
            for k, v in self._val_pass(self._loader(ds, shuffle=False)).items():
                out[f"{label}/{k}"] = v

        sd = self.model.config.sigma_data
        for ratio in self.cfg.val_sigma_grid:
            gen = torch.Generator(device=self.cfg.device).manual_seed(self.cfg.val_seed)
            sq, n = 0.0, 0
            for i, batch in enumerate(loader):
                if i >= self.cfg.val_batches:
                    break
                batch = self._to_device(batch)
                with self._autocast():
                    _, metrics = self.loss_fn(self.model, batch, generator=gen, sigma=ratio * sd)
                sq += metrics["target_rmse_A"] ** 2
                n += 1
            out[f"rmse_A@{ratio:.3g}sd"] = round(math.sqrt(sq / max(n, 1)), 5)
        self.model.train()
        return out

    # ---------------------------------------------------------- checkpoints --
    def save(self, path: str | Path) -> None:
        """Write model, EMA, both configs and the step count, atomically."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model": self.model.state_dict(),
            "model_config": self.model.config.to_dict(),
            "train_config": asdict(self.cfg),
            "step": self.step,
        }
        if self.ema is not None:
            payload["ema"] = self.ema.state_dict()
        tmp = path.with_suffix(path.suffix + ".tmp")
        torch.save(payload, tmp)
        tmp.replace(path)

    @staticmethod
    def load_model(path: str | Path, device: str = "cpu", use_ema: bool = True) -> MDPropagator:
        """Rebuild a propagator from a checkpoint, preferring the EMA weights."""
        blob = torch.load(path, map_location=device, weights_only=True)
        model = MDPropagator(MDOperatorConfig.from_dict(blob["model_config"]))
        state = blob["model"]
        if use_ema and "ema" in blob:
            state = {**state, **{k: v.to(state[k].dtype) for k, v in blob["ema"].items() if k in state}}
        model.load_state_dict(rekey_legacy_spectral(state))
        return model.to(device).eval()
