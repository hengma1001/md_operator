"""Command line: ``md-operator {train,rollout,info}``.

A thin shell over the Python API -- it parses a YAML file into the same
dataclasses the library already takes, and does nothing the API cannot. Anything
that needs real logic belongs in the library, where it can be tested.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

__all__ = ["main"]


def _load_yaml(path: str | Path) -> dict:
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError("the CLI needs pyyaml: pip install 'md-operator[cli]'") from exc
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def _build_sources(entries: list[dict]):
    """Turn a ``data:`` / ``val_data:`` block into :class:`TrajectorySource` objects.

    ``frame_start`` / ``frame_end`` slice the trajectory, which is how a single
    long simulation is split for validation: a contiguous block of *time* the
    model never trained on. Splitting one trajectory by random frames instead
    would leak, since a held-out frame sits a few picoseconds from a trained
    neighbour and is not an independent sample of anything.
    """
    import numpy as np

    from .data.features import from_pdb
    from .data.trajectory import TrajectorySource, load_coordinates

    sources = []
    for entry in entries:
        system, _ = from_pdb(entry["topology"], heavy_only=entry.get("heavy_only", True))
        coords = load_coordinates(
            entry["trajectory"],
            topology=entry.get("topology"),
            stride=int(entry.get("stride", 1)),
        )
        start, end = entry.get("frame_start"), entry.get("frame_end")
        if start is not None or end is not None:
            coords = coords[start:end]
        if entry.get("heavy_only", True) and coords.shape[1] != system.num_atoms:
            raise ValueError(
                f"{entry['trajectory']} has {coords.shape[1]} atoms but the heavy-atom selection of "
                f"{entry['topology']} has {system.num_atoms}; set heavy_only: false or pre-slice the trajectory"
            )
        sources.append(
            TrajectorySource(
                coords=np.asarray(coords, dtype=np.float32),
                system=system,
                frame_interval_ps=float(entry["frame_interval_ps"]) * int(entry.get("stride", 1)),
                temperature_k=float(entry.get("temperature_k", 300.0)),
                name=entry.get("name", Path(entry["trajectory"]).stem),
            )
        )
    return sources


def _build_mdcath_sources(spec: dict):
    """Turn an ``mdcath:`` block into ``(train_sources, val_sources)``.

    The split is by *domain*, not by frame: holding out frames of a domain the
    model has already seen measures interpolation within one free-energy
    landscape, which is not the question. Held-out domains measure whether the
    operator transfers to a fold it has never propagated.
    """
    from .data.mdcath import MDCATH_TEMPERATURES, load_domains, select_domains

    cache_dir = spec["cache_dir"]
    domains_file = spec.get("domains_file")
    if domains_file:
        domains = [d.strip() for d in Path(domains_file).read_text(encoding="utf-8").split() if d.strip()]
    else:
        domains = select_domains(
            cache_dir,
            mdcath_dir=spec["mdcath_dir"],
            n=int(spec.get("n_domains", 100)),
            min_residues=int(spec.get("min_residues", 40)),
            max_residues=int(spec.get("max_residues", 100)),
            min_matched=float(spec.get("min_matched", 0.98)),
            seed=int(spec.get("seed", 0)),
        )

    n_val = int(spec.get("val_domains", 0))
    val_domains, train_domains = domains[:n_val], domains[n_val:]
    common = dict(
        cache_dir=cache_dir,
        mdcath_dir=spec["mdcath_dir"],
        temperatures=tuple(spec.get("temperatures", MDCATH_TEMPERATURES)),
        replicas=tuple(spec.get("replicas", (0,))),
        with_bonds=bool(spec.get("with_bonds", False)),
    )
    train = load_domains(train_domains, **common)
    val = load_domains(val_domains, **common) if val_domains else []
    print(f"[md-operator] {len(train_domains)} train / {len(val_domains)} val domains")
    return train, val


def _build_atlas_sources(spec: dict):
    """Turn an ``atlas:`` block into ``(train_sources, val_sources)``.

    Reads the ``manifest.json`` written by ``examples/prepare_atlas.py``. Chains
    longer than ``max_residues`` are dropped (the pair tensor is the superlinear
    cost), then ``val_chains`` of the rest are held out *by chain*, all runs of a
    held-out chain together, chosen by a seeded permutation so the split is
    reproducible and recorded in ``<out_dir>/atlas_split.json`` by the caller.
    ``val_list`` (a file of names) replaces the permutation with a fixed list.
    Any directory written in this manifest format works (``prepare_msr_cath2.py``).
    """
    import numpy as np

    from .data.features import from_pdb
    from .data.trajectory import TrajectorySource

    manifest = json.loads((Path(spec["prepared_dir"]) / "manifest.json").read_text(encoding="utf-8"))
    chains = [c for c in manifest["chains"]
              if int(spec.get("min_residues", 0)) <= c["n_residues"] <= int(spec.get("max_residues", 10**9))]
    if spec.get("val_list"):
        # an explicit held-out list (first token per line, '#' comments), e.g. to
        # share a split with another package; every listed name must be present
        names = {ln.split()[0] for ln in Path(spec["val_list"]).read_text(encoding="utf-8").splitlines()
                 if ln.strip() and not ln.startswith("#")}
        missing = names - {c["name"] for c in chains}
        if missing:
            raise ValueError(f"val_list names not in the manifest (or outside the length bounds): {sorted(missing)}")
        val_chains = [c for c in chains if c["name"] in names]
        train_chains = [c for c in chains if c["name"] not in names]
    else:
        order = np.random.default_rng(int(spec.get("seed", 0))).permutation(len(chains))
        n_val = int(spec.get("val_chains", 0))
        val_chains = [chains[i] for i in order[:n_val]]
        train_chains = [chains[i] for i in order[n_val:]]

    def build(entries):
        sources = []
        for c in entries:
            system, _ = from_pdb(c["topology"])
            for k, run in enumerate(c["runs"], start=1):
                coords = np.load(run["path"], mmap_mode="r")
                if coords.shape[1] != system.num_atoms:
                    raise ValueError(f"{run['path']}: {coords.shape[1]} atoms, topology has {system.num_atoms}")
                sources.append(TrajectorySource(
                    coords=np.asarray(coords, dtype=np.float32), system=system,
                    frame_interval_ps=float(c["frame_interval_ps"]), temperature_k=float(c["temperature_k"]),
                    name=f"{c['name']}_r{k}",
                ))
        return sources

    split = {"train": sorted(c["name"] for c in train_chains), "val": sorted(c["name"] for c in val_chains)}
    print(f"[md-operator] ATLAS: {len(train_chains)} train / {len(val_chains)} val chains "
          f"({len(manifest['chains']) - len(chains)} outside the length bounds)")
    return build(train_chains), build(val_chains), split


def _read_names(path: str | Path) -> set[str]:
    """First whitespace token per non-comment line of a name list."""
    return {ln.split()[0] for ln in Path(path).read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.lstrip().startswith("#")}


def _chain_sources(chain: dict, dataset: str, lag_min, lag_max, heavy: dict | None):
    """Build one :class:`TrajectorySource` per run of a manifest entry.

    Two run shapes are understood. ``path`` is a ``.npy`` of ``[T, A, 3]``
    Angstrom, written by the ``prepare_*`` scripts. ``h5`` is a lazy mdCATH-style
    reference -- ``(file, domain, temperature_k, replica)`` -- which is read a
    window at a time instead of being converted, because converting mdCATH would
    cost roughly 900 GB. Both end up as the same array-like interface.
    """
    import numpy as np

    from .data.mdcath import MDCathTrajectory
    from .data.trajectory import TrajectorySource

    # The system is NOT built here: ~20,000 of them at ~4 MB and ~70 ms each
    # would cost ~49 GB and ~25 minutes per rank before the first step. The
    # topology path is carried instead and the system is built on first use,
    # cached by path (see TrajectorySource.get_system).
    n_atoms = int(chain["n_atoms"])
    out = []
    for k, run in enumerate(chain["runs"], start=1):
        if "h5" in run:
            if heavy is None:
                raise ValueError(f"{dataset}: h5-backed runs need heavy_indices.npz in the prepared dir")
            idx = np.asarray(heavy[chain["name"]], dtype=np.int64)
            n = len(idx)
            coords = MDCathTrajectory(
                run["h5"], run["domain"], int(run["temperature_k"]), int(run["replica"]),
                {"num_slots": n, "heavy_indices": idx, "gather_md_row": np.arange(n),
                 "slot_index": np.arange(n), "n_frames": int(run["n_frames"])},
            )
            name = f"{chain['name']}_T{int(run['temperature_k'])}_r{run['replica']}"
            temperature = float(run["temperature_k"])
        else:
            coords = np.load(run["path"], mmap_mode="r")
            name, temperature = f"{chain['name']}_r{k}", float(run.get("temperature_k", chain["temperature_k"]))
        if coords.shape[1] != n_atoms:
            raise ValueError(f"{name}: {coords.shape[1]} atoms, manifest says {n_atoms}")
        out.append(TrajectorySource(
            coords=coords, system=None, topology=chain["topology"],
            frame_interval_ps=float(chain["frame_interval_ps"]),
            temperature_k=temperature, name=name, dataset=dataset,
            lag_frames_min=lag_min, lag_frames_max=lag_max,
        ))
    return out


def _build_mixture_sources(spec: list[dict]):
    """Turn a ``datasets:`` list into ``(train, val, named_val, split)``.

    Each entry names a prepared directory (any ``manifest.json`` in the format
    the ``prepare_*`` scripts write) plus the lag band, in frames, that its
    frame interval supports, and a ``weight``: the share of training windows
    that corpus should supply. Weights matter because the corpora were chunked
    very differently -- 40,963 MSR_cath2 runs against 3,915 ATLAS ones -- so
    sampling runs uniformly would hand MSR_cath2 most of every batch for
    reasons that have nothing to do with how much it should contribute.

    The weight is spread evenly over that corpus's trajectories, so within a
    corpus every run is equally likely and across corpora the shares are the
    ones configured.

    Membership comes from explicit ``train_list`` / ``val_list`` files rather
    than a seeded permutation, because several of these corpora overlap
    (173 CATH domains are in both mdCATH and MSR_cath2) and the split has to be
    resolved once, globally, and be auditable. ``examples/build_prod_split.py``
    writes them.

    ``extra_val_lists`` on an entry maps a label to a file of names that are
    **already in** ``val_list``; each label becomes a second validation set,
    scored and logged on its own. The production mixture uses one, ``relatives``
    -- the fast-folder homologs moved out of training, which are ~10% of the
    pooled validation draws and are mutants of two proteins, so the pooled loss
    cannot be read without knowing what they are doing to it.
    """
    import numpy as np

    train, val, split = [], [], {}
    named_val: dict[str, list] = {}
    for entry in spec:
        name = entry["name"]
        prepared = Path(entry["prepared_dir"])
        manifest = json.loads((prepared / "manifest.json").read_text(encoding="utf-8"))
        heavy = None
        if (prepared / "heavy_indices.npz").exists():
            heavy = np.load(prepared / "heavy_indices.npz")
        lo, hi = entry.get("lag_frames_min"), entry.get("lag_frames_max")
        chains = [c for c in manifest["chains"]
                  if int(entry.get("min_residues", 0)) <= c["n_residues"] <= int(entry.get("max_residues", 10**9))]
        by_name = {c["name"]: c for c in chains}
        train_names = sorted(by_name.keys() & _read_names(entry["train_list"])) if entry.get("train_list") \
            else sorted(by_name.keys())
        val_names = sorted(by_name.keys() & _read_names(entry["val_list"])) if entry.get("val_list") else []
        train_names = [n for n in train_names if n not in set(val_names)]

        t_src, v_src = [], []
        for n in train_names:
            t_src += _chain_sources(by_name[n], name, lo, hi, heavy)
        for n in val_names:
            v_src += _chain_sources(by_name[n], name, lo, hi, heavy)
        w = float(entry.get("weight", 1.0))
        for src in t_src:
            src.weight = w / max(len(t_src), 1)
        for src in v_src:
            src.weight = w / max(len(v_src), 1)
        train += t_src
        val += v_src
        extra = {}
        for label, path in (entry.get("extra_val_lists") or {}).items():
            want = _read_names(path) & set(val_names)
            e_src = []
            for n in sorted(want):
                e_src += _chain_sources(by_name[n], name, lo, hi, heavy)
            for src in e_src:
                src.weight = w / max(len(e_src), 1)
            if e_src:
                named_val.setdefault(label, []).extend(e_src)
            extra[label] = len(want)
        split[name] = {"train": train_names, "val": val_names,
                       "n_train_runs": len(t_src), "n_val_runs": len(v_src),
                       "n_extra_val": extra,
                       "dropped_by_length": len(manifest["chains"]) - len(chains)}
        frames = sum(s.num_frames for s in t_src)
        print(f"[md-operator] {name}: {len(train_names)} train / {len(val_names)} val systems, "
              f"{len(t_src)} train runs, {frames / 1e6:.1f}M frames, weight {w}, lag frames [{lo}, {hi}]"
              + (f", of val: {extra}" if extra else ""))
    return train, val, named_val, split


def _report_mixture_shares(spec: list[dict], dataset) -> None:
    """Print the realized share of each corpus next to the configured one."""
    import numpy as np

    share: dict[str, float] = {}
    w = np.array([float(s.weight) for s in dataset.sources], dtype=np.float64)
    w /= w.sum()
    for src, p in zip(dataset.sources, w):
        share[src.dataset] = share.get(src.dataset, 0.0) + float(p)
    total = sum(float(e.get("weight", 1.0)) for e in spec) or 1.0
    for entry in spec:
        want = float(entry.get("weight", 1.0)) / total
        got = share.get(entry["name"], 0.0)
        flag = "  <-- drifted" if abs(got - want) > 0.01 else ""
        print(f"[md-operator] mixture {entry['name']:>16}: configured {want:.3f}  realized {got:.3f}{flag}")


def cmd_train(args: argparse.Namespace) -> int:
    """Build the dataset and model from a YAML spec and run the trainer."""
    import torch

    from . import parallel
    from .config import MDOperatorConfig
    from .data.trajectory import WindowDataset
    from .model import MDPropagator, load_pretrained_denoiser
    from .training import LossConfig, TrainConfig, Trainer

    spec = _load_yaml(args.config)
    model_cfg = MDOperatorConfig.from_dict(spec.get("model", {}))
    loss_cfg = LossConfig(**spec.get("loss", {}))
    # A top-level `wandb:` block is the readable spelling of the `wandb_*`
    # fields on TrainConfig; `project:` there is `wandb_project:` under train:.
    wandb_spec = {f"wandb_{k}": v for k, v in (spec.get("wandb") or {}).items()}
    train_cfg = TrainConfig(**{**spec.get("train", {}), **wandb_spec, "loss": loss_cfg})
    if args.wandb_project:
        train_cfg.wandb_project = args.wandb_project
    if args.wandb_name:
        train_cfg.wandb_run_name = args.wandb_name
    if args.no_wandb:
        train_cfg.wandb_project = None
    if args.out_dir:
        train_cfg.out_dir = args.out_dir
    if args.seed is not None:
        train_cfg.seed = args.seed
    if args.steps is not None:
        train_cfg.steps = args.steps
    # under torchrun: join the group, take this rank's GPU, silence other ranks' stdout
    train_cfg.device = parallel.init(train_cfg.device)

    window = spec.get("window", {})
    named_val_sources: dict[str, list] = {}
    if "datasets" in spec:
        sources, val_sources, named_val_sources, split = _build_mixture_sources(spec["datasets"])
        if parallel.is_main():
            Path(train_cfg.out_dir).mkdir(parents=True, exist_ok=True)
            (Path(train_cfg.out_dir) / "dataset_split.json").write_text(json.dumps(split, indent=1), encoding="utf-8")
    elif "mdcath" in spec:
        sources, val_sources = _build_mdcath_sources(spec["mdcath"])
    elif "atlas" in spec:
        sources, val_sources, split = _build_atlas_sources(spec["atlas"])
        if parallel.is_main():
            Path(train_cfg.out_dir).mkdir(parents=True, exist_ok=True)
            (Path(train_cfg.out_dir) / "atlas_split.json").write_text(json.dumps(split, indent=1), encoding="utf-8")
    else:
        sources = _build_sources(spec["data"])
        val_sources = _build_sources(spec["val_data"]) if spec.get("val_data") else []
    dataset = WindowDataset(sources, history_len=model_cfg.history_len, **window)
    val_dataset = (
        WindowDataset(val_sources, history_len=model_cfg.history_len, seed=1234, **window) if val_sources else None
    )
    extra_val = {
        label: WindowDataset(srcs, history_len=model_cfg.history_len, seed=1234, **window)
        for label, srcs in named_val_sources.items() if srcs
    }
    if "datasets" in spec and parallel.is_main():
        # Weights are assigned per corpus and then spread over its runs, but
        # WindowDataset drops runs too short for their lag band *after* that,
        # which quietly rescales the shares. Report what the mixture actually
        # is, so the configured number is never mistaken for the realized one.
        _report_mixture_shares(spec["datasets"], dataset)

    # Seed before building the model, not only in Trainer.train(): otherwise the
    # initial weights come off an unseeded generator and differ on every launch,
    # so a from-scratch run cannot be reproduced and two arms given the same
    # seed do not start from the same weights -- which is what pairs them.
    torch.manual_seed(train_cfg.seed)
    model = MDPropagator(model_cfg)
    pretrained = None if args.from_scratch else (args.pretrained or spec.get("pretrained"))
    if pretrained:
        load_pretrained_denoiser(model, pretrained)
    else:
        print("[md-operator] no warm start: training from random initialization")
    train_cfg.init_from = pretrained

    print(f"[md-operator] {model.num_parameters() / 1e6:.1f}M parameters, {len(dataset)} windows/epoch")
    if parallel.world_size() > 1:
        print(f"[md-operator] data parallel over {parallel.world_size()} ranks, "
              f"{train_cfg.batch_size // parallel.world_size()} windows per rank per step")
    # What the trainer cannot see from its own config: which corpora are in the
    # mixture, how big each split is, and what the realized shares came out at.
    # Without it a wandb run page cannot say what the model was trained on.
    wandb_config = {"config_file": str(args.config)}
    if "datasets" in spec:
        wandb_config["datasets"] = {
            e["name"]: {"weight": e.get("weight", 1.0),
                        "lag_frames": [e.get("lag_frames_min"), e.get("lag_frames_max")],
                        "n_train": len(split[e["name"]]["train"]), "n_val": len(split[e["name"]]["val"]),
                        "n_train_runs": split[e["name"]]["n_train_runs"]}
            for e in spec["datasets"] if e["name"] in split
        }
        wandb_config["n_windows_per_epoch"] = len(dataset)
    summary = Trainer(model, dataset, train_cfg, val_dataset=val_dataset, extra_val=extra_val,
                      wandb_config=wandb_config).train()
    print(json.dumps(summary, indent=2))
    parallel.finish()
    return 0


def cmd_rollout(args: argparse.Namespace) -> int:
    """Generate a trajectory from a checkpoint and write it as ``[B, T, A, 3]`` .npy."""
    import numpy as np
    import torch

    from . import parallel
    from .data.features import from_pdb
    from .model import FlowOperator
    from .rollout import rollout, seed_history
    from .training import Trainer

    # Under torchrun the replicas are dealt round-robin across ranks, and each
    # rank seeds its own generator with seed + rank. On one device that is the
    # single-generator run, unchanged. On several, each replica is an equally
    # valid but different draw from the one-device run.
    device = parallel.init(args.device)
    mine = list(range(parallel.rank(), args.replicas, parallel.world_size()))
    model = Trainer.load_model(args.checkpoint, device=device)
    system, _ = from_pdb(args.topology)
    system = system.to(device)
    if len(mine) > 1:
        system = system.expand(len(mine))

    from .model.flow import few_step_warning

    warning = few_step_warning(args.ode_steps, args.space)
    if warning:
        print(f"[md-operator] warning: {warning}", file=sys.stderr)
    shard = None
    if mine:
        history = seed_history(system.reference_xyz, model.config.history_len)
        result = rollout(
            FlowOperator(model),
            system,
            history,
            n_steps=args.steps,
            lag_ps=args.lag_ps,
            temperature_k=args.temperature_k,
            steps=args.ode_steps,
            sampler=args.sampler,
            space=args.space,
            generator=torch.Generator(device=device).manual_seed(args.seed + parallel.rank()),
        )
        shard = {
            "frames": result.frames.cpu().numpy(),
            "bond_drift": None if result.bond_drift is None else result.bond_drift.cpu().numpy(),
            "step_displacement": result.step_displacement.cpu().numpy(),
        }

    shards = parallel.gather(shard)
    if parallel.is_main():
        # back into replica order: replica i is row i // world of rank i % world's shard
        world = parallel.world_size()
        frames = np.stack([shards[i % world]["frames"][i // world] for i in range(args.replicas)])
        drift = (
            None
            if shards[0]["bond_drift"] is None
            else np.stack([shards[i % world]["bond_drift"][i // world] for i in range(args.replicas)])
        )
        step_disp = np.stack([shards[i % world]["step_displacement"][i // world] for i in range(args.replicas)])

        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.save(out, frames)
        print(f"[md-operator] wrote {tuple(frames.shape)} to {out}")
        if drift is not None:
            print(f"  bond drift  first {float(drift[:, 0].mean()):.3f} A, last {float(drift[:, -1].mean()):.3f} A")
        print(f"  step displacement  mean {float(step_disp.mean()):.3f} A")
    parallel.finish()
    return 0


def cmd_info(args: argparse.Namespace) -> int:
    """Print a checkpoint's training step and model config."""
    import torch

    blob = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    print(json.dumps({"step": blob.get("step"), "model_config": blob.get("model_config")}, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and dispatch to a subcommand. Returns a process exit code."""
    parser = argparse.ArgumentParser(prog="md-operator", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="train a propagator from a YAML config")
    p_train.add_argument("config")
    p_train.add_argument("--out-dir", default=None)
    p_train.add_argument("--pretrained", default=None, help="ESMFold2 denoiser checkpoint to warm start from")
    p_train.add_argument(
        "--from-scratch", action="store_true", help="ignore any pretrained checkpoint and start from random weights"
    )
    p_train.add_argument("--seed", type=int, default=None, help="overrides train.seed")
    p_train.add_argument(
        "--steps", type=int, default=None, help="overrides train.steps; the cosine schedule stretches with it"
    )
    p_train.add_argument("--wandb-project", default=None, help="overrides wandb.project; enables wandb if unset there")
    p_train.add_argument("--wandb-name", default=None, help="overrides wandb.run_name")
    p_train.add_argument("--no-wandb", action="store_true", help="train without wandb whatever the config says")
    p_train.set_defaults(func=cmd_train)

    p_roll = sub.add_parser("rollout", help="generate a trajectory from a checkpoint")
    p_roll.add_argument("checkpoint")
    p_roll.add_argument("--topology", required=True, help="PDB defining the system and the starting structure")
    p_roll.add_argument("--out", default="rollout.npy")
    p_roll.add_argument("--steps", type=int, default=100)
    p_roll.add_argument("--lag-ps", type=float, default=100.0)
    p_roll.add_argument("--temperature-k", type=float, default=None)
    p_roll.add_argument("--replicas", type=int, default=1)
    p_roll.add_argument("--ode-steps", type=int, default=32)
    p_roll.add_argument(
        "--space", default="auto", choices=("auto", "sigma", "t"), help="ODE variable; auto is t at <=8 steps"
    )
    p_roll.add_argument("--sampler", choices=["euler", "heun"], default="heun")
    p_roll.add_argument("--device", default="cuda")
    p_roll.add_argument("--seed", type=int, default=0)
    p_roll.set_defaults(func=cmd_rollout)

    p_info = sub.add_parser("info", help="print a checkpoint's config")
    p_info.add_argument("checkpoint")
    p_info.set_defaults(func=cmd_info)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
