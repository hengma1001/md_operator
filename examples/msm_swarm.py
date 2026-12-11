"""Stratified swarm: short model rollouts started evenly over the MD MSM's microstates.

    # roll out (shard i of n, one GPU each)
    PYTHONPATH=examples python examples/msm_swarm.py run --system cln025 --shard 0/2
    # estimate and compare, once every shard is done
    PYTHONPATH=examples python examples/msm_swarm.py analyze --system cln025
    # same starts at 1 ns steps, then paired 1 ns vs 5 ns
    PYTHONPATH=examples python examples/msm_swarm.py run --system cln025 --step-ns 1 --steps 500 \
        --starts runs/msm_swarm/cln025/starts.npy --out runs/msm_swarm_1ns --shard 0/2
    PYTHONPATH=examples python examples/msm_swarm.py compare --system cln025 --out runs/msm_swarm_1ns \
        --base runs/msm_swarm

Starts: ``--per-state`` MD frames drawn at random (seed 0) from each of the 200
microstates of ``runs/msm/<system>/`` (``build_msm.py``), among frames with a
full history (one step back) and ``--steps`` x step of MD after them. From each
start the model rolls out ``--steps`` steps of ``--step-ns`` (default
100 x 5 ns = 500 ns) from the real two-frame history, with the checkpoints of
``long_rollout.py``.

Control (**MD swarm**): the real MD after the same starts, over the same span
at the same spacing, estimated identically. If the MD swarm recovers the
full-trajectory MSM, the design measures kinetics; the model swarm is then
compared with both.

Estimation (analyze): sliding counts at ``--lags``, reversible MLE on the
largest connected set, two-state reading on the MD's folded PCCA+ set
(``build_msm.msm_kinetics``). 95% intervals bootstrap over start states (all
rollouts from one microstate travel together). Also per microstate: the
probability of being in the other PCCA+ set one lag later, model vs MD swarm,
to locate where the model's excess crossings come from.

Compare (``compare``): two swarms from the same starts (``--starts`` reuses a
saved start set), e.g. 1 ns vs 5 ns steps. One bootstrap resample of start
states is applied to both; times are compared as the ratio out/base,
populations as the difference, for the model swarms and (as a control for
the frame spacing alone) for the MD swarms.

Writes ``<out>/<system>/{starts.npy, shard<i>of<n>.npz, summary.json, compare.json}``.
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np

import build_msm
import long_rollout
import msm_model

warnings.filterwarnings("ignore", category=UserWarning)
CHECKPOINTS = {"bba": "runs/flowab_40000/flow_full_s0/final.pt",
               "cln025": "runs/cln025_flowfull_long/final.pt",
               "nug2": "runs/nug2_long/final.pt"}
KEYS = ("pcca_folded_population", "t2_us", "tau_fold_us", "tau_unfold_us", "folded_fraction")


def select_starts(system: str, per_state: int, span_frames: int, back_frames: int, seed: int = 0) -> np.ndarray:
    """[n, 2] array of (MD frame, microstate), per_state per microstate where possible."""
    d = Path("runs/msm") / system
    dtraj = np.load(d / "dtraj.npy")
    stride = round(json.loads((d / "summary.json").read_text())["dt_ns"] / 0.2)
    _, _, _, traj_path, _ = long_rollout.SYSTEMS[system]
    n_frames = np.load(traj_path, mmap_mode="r").shape[0]
    frames = np.arange(len(dtraj)) * stride
    ok = (frames >= back_frames) & (frames + span_frames < n_frames)
    rng = np.random.default_rng(seed)
    out = []
    for k in range(int(dtraj.max()) + 1):
        cand = frames[ok & (dtraj == k)]
        if len(cand):
            for f in rng.choice(cand, min(per_state, len(cand)), replace=False):
                out.append((int(f), k))
    return np.array(out)


def run(args) -> None:
    import torch

    from md_operator.data.features import from_pdb
    from md_operator.model import FlowOperator
    from md_operator.rollout import rollout
    from md_operator.training import Trainer

    out = Path(args.out) / args.system
    out.mkdir(parents=True, exist_ok=True)
    lag = round(args.step_ns / 0.2)
    if args.starts:
        starts = np.load(args.starts)
        n_md = np.load(long_rollout.SYSTEMS[args.system][3], mmap_mode="r").shape[0]
        if (starts[:, 0] < lag).any() or (starts[:, 0] + lag * args.steps >= n_md).any():
            raise SystemExit(f"{args.starts}: some starts lack history or MD span at this step")
    else:
        starts = select_starts(args.system, args.per_state, lag * args.steps, lag)
    np.save(out / "starts.npy", starts)
    i, n = (int(x) for x in args.shard.split("/"))
    mine = np.arange(len(starts))[i::n]
    _, pdb, _, traj_path, _ = long_rollout.SYSTEMS[args.system]
    traj = np.load(traj_path, mmap_mode="r")
    ca, native = build_msm.ca_indices(args.system)
    feat = build_msm.load(Path("runs/msm") / args.system / "featurizer.pkl")
    system, _ = from_pdb(pdb)
    system = system.to(args.device)
    flow = FlowOperator(Trainer.load_model(Path(CHECKPOINTS[args.system]), device=args.device))
    gen = torch.Generator(device=args.device).manual_seed(args.seed + i)

    model_d, md_d, model_r, md_r, bonds = [], [], [], [], []
    t0 = time.time()
    for b in range(0, len(mine), args.batch):
        idx = mine[b: b + args.batch]
        s = starts[idx, 0]
        hist = torch.from_numpy(np.stack([np.asarray(traj[[f - lag, f]], dtype=np.float32) for f in s]))
        res = rollout(flow, system.expand(len(s)), hist.to(args.device), n_steps=args.steps,
                      lag_ps=lag * 200.0, steps=args.ode_steps, generator=gen)
        x = res.frames.float().cpu().numpy()[:, :, ca]  # [B, S, nCA, 3]
        for j, f in enumerate(s):
            x0 = np.asarray(traj[f][ca], dtype=np.float32)[None]
            m = np.concatenate([x0, x[j]])
            y = np.asarray(traj[f: f + lag * args.steps + 1: lag][:, ca], dtype=np.float32)
            model_d.append(feat.assign(m)), md_d.append(feat.assign(y))
            model_r.append(long_rollout.ca_rmsd_to(m, native)), md_r.append(long_rollout.ca_rmsd_to(y, native))
        bonds.append(res.bond_drift[:, -1].float().cpu().numpy())  # bond_drift is [B, steps]
        print(f"shard {i}/{n}: {b + len(idx)}/{len(mine)} rollouts ({time.time() - t0:.0f} s)", flush=True)
    np.savez(out / f"shard{i}of{n}.npz", index=mine, model_dtraj=np.stack(model_d), md_dtraj=np.stack(md_d),
             model_rmsd=np.stack(model_r), md_rmsd=np.stack(md_r), final_bond_rms_A=np.concatenate(bonds),
             step_ns=args.step_ns)


def load_swarm(out: Path) -> dict:
    """Shards of one swarm, concatenated in start order."""
    starts = np.load(out / "starts.npy")
    parts = [np.load(f) for f in sorted(out.glob("shard*of*.npz"))]
    order = np.concatenate([p["index"] for p in parts])
    if sorted(order.tolist()) != list(range(len(starts))):
        raise SystemExit(f"{out}: shards cover {len(order)} of {len(starts)} starts")
    cat = lambda k: np.concatenate([p[k] for p in parts])[np.argsort(order)]
    return {"starts": starts, "model_d": cat("model_dtraj"), "md_d": cat("md_dtraj"), "model_r": cat("model_rmsd"),
            "md_r": cat("md_rmsd"), "bonds": cat("final_bond_rms_A"), "dt": float(parts[0]["step_ns"])}


def analyze(args) -> None:
    out = Path(args.out) / args.system
    d = Path("runs/msm") / args.system
    sw = load_swarm(out)
    starts, model_d, md_d, model_r, md_r, bonds, dt = (sw[k] for k in ("starts", "model_d", "md_d", "model_r", "md_r",
                                                                       "bonds", "dt"))
    folded_set, frac_f = np.load(d / "folded_set.npy"), np.load(d / "frac_folded_state.npy")
    md_full_dtraj = np.load(d / "dtraj.npy")
    md_dt = json.loads((d / "summary.json").read_text())["dt_ns"]
    state = starts[:, 1]
    states = np.unique(state)
    groups = [np.nonzero(state == k)[0] for k in states]
    rng = np.random.default_rng(0)
    picks = [rng.integers(0, len(groups), len(groups)) for _ in range(args.n_boot)]
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]

    res = {"system": args.system, "n_starts": int(len(starts)), "n_states": int(len(states)), "step_ns": dt,
           "span_ns": float((model_d.shape[1] - 1) * dt), "final_bond_rms_A": float(bonds.mean()),
           "rmsd_folded_frac": {"model": float((model_r[:, 1:] < build_msm.FOLDED_A).mean()),
                                "md_swarm": float((md_r[:, 1:] < build_msm.FOLDED_A).mean())},
           "lags": {}}
    for lag_ns in args.lags:
        lag = round(lag_ns / dt)
        r = {"md_full": msm_model.estimate([md_full_dtraj], round(lag_ns / md_dt), folded_set, frac_f, md_dt)}
        for name, dd in (("md_swarm", md_d), ("model", model_d)):
            r[name] = msm_model.estimate(list(dd), lag, folded_set, frac_f, dt)
        diffs = {k: [] for k in KEYS}
        boots = {"md_swarm": {k: [] for k in KEYS}, "model": {k: [] for k in KEYS}}
        for pick in picks:
            ii = np.concatenate([groups[g] for g in pick])
            a = msm_model.estimate(list(md_d[ii]), lag, folded_set, frac_f, dt)
            b = msm_model.estimate(list(model_d[ii]), lag, folded_set, frac_f, dt)
            for name, v in (("md_swarm", a), ("model", b)):
                if v is not None:
                    for k in KEYS:
                        boots[name][k].append(v[k])
            if a is not None and b is not None:
                for k in KEYS:
                    diffs[k].append(b[k] / a[k] if k != "pcca_folded_population" and k != "folded_fraction"
                                    else b[k] - a[k])
        for name in boots:
            r[f"{name}_ci"] = {k: ci(v) for k, v in boots[name].items()}
            r[f"{name}_n_ok"] = len(boots[name]["t2_us"])
        r["model_vs_md_swarm"] = {k: ci(v) for k, v in diffs.items()}  # ratio for times, difference for populations
        # where the crossings happen: P(other PCCA+ set one lag later | start microstate), per state
        in_f = np.isin(np.arange(len(frac_f)), folded_set)

        def cross(dd):
            a, b = dd[:, :-lag].ravel(), dd[:, lag:].ravel()
            p = np.full(len(frac_f), np.nan)
            for k in np.unique(a):
                sel = a == k
                p[k] = float((in_f[b[sel]] != in_f[k]).mean())
            return p

        pm, pd = cross(model_d), cross(md_d)
        both = ~np.isnan(pm) & ~np.isnan(pd)
        r["crossing_per_state"] = {"model": np.nan_to_num(pm, nan=-1).tolist(), "md_swarm": np.nan_to_num(pd, nan=-1).tolist()}
        r["crossing_summary"] = {
            "folded_states": {"model": float(np.nanmean(pm[in_f & both])), "md_swarm": float(np.nanmean(pd[in_f & both]))},
            "unfolded_states": {"model": float(np.nanmean(pm[~in_f & both])), "md_swarm": float(np.nanmean(pd[~in_f & both]))},
            "pearson_over_states": float(np.corrcoef(pm[both], pd[both])[0, 1])}
        res["lags"][str(lag_ns)] = r
        print(f"lag {lag_ns:g} ns")
        for name in ("md_full", "md_swarm", "model"):
            v = r[name]
            c = r.get(f"{name}_ci", {})
            if v is None:
                print(f"  {name:9s} no estimate")
                continue
            print(f"  {name:9s} " + "  ".join(f"{k} {v[k]:.3g}" + (f" [{c[k][0]:.3g}, {c[k][1]:.3g}]" if k in c else "")
                                              for k in KEYS[:4]), flush=True)
        mv = r["model_vs_md_swarm"]
        print("  model/md_swarm  " + "  ".join(f"{k} [{mv[k][0]:.3g}, {mv[k][1]:.3g}]" for k in KEYS[:4]))
        cs = r["crossing_summary"]
        print(f"  P(cross in one lag): folded states model {cs['folded_states']['model']:.3f} vs MD "
              f"{cs['folded_states']['md_swarm']:.3f}; unfolded states model {cs['unfolded_states']['model']:.3f} "
              f"vs MD {cs['unfolded_states']['md_swarm']:.3f}; r over states {cs['pearson_over_states']:.2f}")
    print(f"folded (RMSD<2.5) model {res['rmsd_folded_frac']['model']:.3f}  md swarm {res['rmsd_folded_frac']['md_swarm']:.3f}"
          f"  bond {res['final_bond_rms_A']:.3f} A")
    (out / "summary.json").write_text(json.dumps(res, indent=1))


def compare(args) -> None:
    """Paired comparison of two swarms from the same starts: ``--out`` relative to ``--base``."""
    d = Path("runs/msm") / args.system
    a, b = load_swarm(Path(args.base) / args.system), load_swarm(Path(args.out) / args.system)
    if not np.array_equal(a["starts"], b["starts"]):
        raise SystemExit("the two swarms do not share starts")
    folded_set, frac_f = np.load(d / "folded_set.npy"), np.load(d / "frac_folded_state.npy")
    state = a["starts"][:, 1]
    groups = [np.nonzero(state == k)[0] for k in np.unique(state)]
    rng = np.random.default_rng(0)
    picks = [rng.integers(0, len(groups), len(groups)) for _ in range(args.n_boot)]
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else None
    rel = lambda k, x, y: x / y if k not in ("pcca_folded_population", "folded_fraction") else x - y
    names = {"base": args.base, "out": args.out, "base_step_ns": a["dt"], "out_step_ns": b["dt"]}
    res = {"system": args.system, **names, "lags": {}}

    def folded_frac(r, ii):
        return float((r[ii][:, 1:] < build_msm.FOLDED_A).mean())

    ff = {"model": [], "md_swarm": []}
    for pick in picks:
        ii = np.concatenate([groups[g] for g in pick])
        for name, key in (("model", "model_r"), ("md_swarm", "md_r")):
            ff[name].append(folded_frac(b[key], ii) - folded_frac(a[key], ii))
    res["rmsd_folded_frac_out_minus_base"] = {n: {"point": folded_frac(b[k], slice(None)) - folded_frac(a[k], slice(None)),
                                                  "ci": ci(ff[n])}
                                              for n, k in (("model", "model_r"), ("md_swarm", "md_r"))}
    res["final_bond_rms_A"] = {"base": float(a["bonds"].mean()), "out": float(b["bonds"].mean()),
                               "out_minus_base_ci": ci([b["bonds"][np.concatenate([groups[g] for g in p])].mean()
                                                        - a["bonds"][np.concatenate([groups[g] for g in p])].mean()
                                                        for p in picks])}
    for lag_ns in args.lags:
        la, lb = round(lag_ns / a["dt"]), round(lag_ns / b["dt"])
        r = {}
        for name, key in (("model", "model_d"), ("md_swarm", "md_d")):
            pa = msm_model.estimate(list(a[key]), la, folded_set, frac_f, a["dt"])
            pb = msm_model.estimate(list(b[key]), lb, folded_set, frac_f, b["dt"])
            vals = {k: [] for k in KEYS}
            for pick in picks:
                ii = np.concatenate([groups[g] for g in pick])
                x = msm_model.estimate(list(a[key][ii]), la, folded_set, frac_f, a["dt"])
                y = msm_model.estimate(list(b[key][ii]), lb, folded_set, frac_f, b["dt"])
                if x is not None and y is not None:
                    for k in KEYS:
                        vals[k].append(rel(k, y[k], x[k]))
            r[name] = {"base": pa, "out": pb, "n_ok": len(vals["t2_us"]),
                       "out_vs_base": {k: {"point": rel(k, pb[k], pa[k]) if pa and pb else None, "ci": ci(v)}
                                       for k, v in vals.items()}}
            print(f"lag {lag_ns:g} ns {name:8s} " + "  ".join(
                f"{k} {pa[k]:.3g}->{pb[k]:.3g} [{r[name]['out_vs_base'][k]['ci'][0]:.3g}, "
                f"{r[name]['out_vs_base'][k]['ci'][1]:.3g}]" for k in KEYS[:4]) if pa and pb else
                  f"lag {lag_ns:g} ns {name}: no estimate", flush=True)
        res["lags"][str(lag_ns)] = r
    f = res["rmsd_folded_frac_out_minus_base"]
    print(f"folded (RMSD<2.5) out-base: model {f['model']['point']:+.3f} {f['model']['ci']}  "
          f"md swarm {f['md_swarm']['point']:+.3f} {f['md_swarm']['ci']}  bonds {res['final_bond_rms_A']}")
    (Path(args.out) / args.system / "compare.json").write_text(json.dumps(res, indent=1))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=("run", "analyze", "compare"))
    p.add_argument("--system", required=True, choices=build_msm.SYSTEMS)
    p.add_argument("--per-state", type=int, default=3)
    p.add_argument("--step-ns", type=float, default=5.0)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--ode-steps", type=int, default=32)
    p.add_argument("--batch", type=int, default=48)
    p.add_argument("--shard", default="0/1")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--lags", type=float, nargs="+", default=[50.0, 200.0])
    p.add_argument("--n-boot", type=int, default=300)
    p.add_argument("--out", default="runs/msm_swarm")
    p.add_argument("--starts", default=None, help="reuse a saved starts.npy (run)")
    p.add_argument("--base", default="runs/msm_swarm", help="swarm to compare --out against (compare)")
    args = p.parse_args()
    {"run": run, "analyze": analyze, "compare": compare}[args.mode](args)


if __name__ == "__main__":
    main()
