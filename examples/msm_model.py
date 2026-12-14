"""Model rollouts on the MD Markov state model's microstates.

    PYTHONPATH=examples python examples/msm_model.py --system cln025 runs/cln025_1us
    PYTHONPATH=examples python examples/msm_model.py --system bba runs/bba_1us
    PYTHONPATH=examples python examples/msm_model.py --system nug2 runs/nug2_1us

Takes the featurizer, folded PCCA+ set and per-state folded fractions that
``build_msm.py`` saved under ``runs/msm/<system>/`` and places on the same
200 microstates:

* **model**: every ``model_start*.xtc`` under ``<rollouts>/seed*/`` (frames
  at the rollout step read from ``summary.json``, 5 or 1 ns), each preceded by
  its real MD start frame;
* **paired MD**: the MD that follows the same starts, over the same span, at
  the same spacing -- the model's data volume, from the real dynamics.

Both are estimated identically at ``--lags`` (reversible maximum likelihood,
largest connected set), read as a two-state process like the MD MSM
(``build_msm.msm_kinetics``), with 95% intervals from resampling starts
(the model's seeds for one start travel together). The full-MD MSM at the same
lag is the reference. Writes ``runs/msm/<system>/model_<name>.json``.
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np

import build_msm
import long_rollout

warnings.filterwarnings("ignore", category=UserWarning)


def estimate(dtrajs: list[np.ndarray], lag: int, folded_set, frac_f, dt_ns: float) -> dict | None:
    from deeptime.markov import TransitionCountEstimator
    from deeptime.markov.msm import MaximumLikelihoodMSM

    try:
        c = TransitionCountEstimator(lag, "sliding").fit(dtrajs).fetch_model().submodel_largest()
        m = MaximumLikelihoodMSM(reversible=True).fit(c).fetch_model()
        out = build_msm.msm_kinetics(m, folded_set, frac_f, dt_ns)
        out["active_states"] = int(m.n_states)
        out["active_fraction"] = float(c.selected_count_fraction)
        return out
    except (ZeroDivisionError, ValueError, IndexError):
        # the largest connected set holds only one basin (pi_F = 0 or 1), or too few states
        return None


def boot(groups: list[list[np.ndarray]], lag, folded_set, frac_f, dt_ns, n=500, seed=0) -> dict:
    rng = np.random.default_rng(seed)
    res = []
    for _ in range(n):
        pick = rng.integers(0, len(groups), len(groups))
        r = estimate([d for i in pick for d in groups[i]], lag, folded_set, frac_f, dt_ns)
        if r is not None:
            res.append(r)
    keys = ("folded_fraction", "pcca_folded_population", "t2_us", "tau_fold_us", "tau_unfold_us")
    if not res:
        return {"n_ok": 0}
    return {"n_ok": len(res), **{k: [float(np.percentile([r[k] for r in res], q)) for q in (2.5, 97.5)]
                                  for k in keys}}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("rollouts", help="directory with seed*/model_start*.xtc and seed*/rmsd.npz")
    p.add_argument("--system", required=True, choices=build_msm.SYSTEMS)
    p.add_argument("--lags", type=float, nargs="+", default=[50.0, 200.0], help="ns")
    p.add_argument("--msm-dir", default="runs/msm")
    p.add_argument("--n-boot", type=int, default=500)
    p.add_argument("--name", default=None, help="output tag; default is the rollout directory name")
    args = p.parse_args()

    import mdtraj as md

    d = Path(args.msm_dir) / args.system
    feat = build_msm.load(d / "featurizer.pkl")
    folded_set = np.load(d / "folded_set.npy")
    frac_f = np.load(d / "frac_folded_state.npy")
    md_summary = json.loads((d / "summary.json").read_text())
    _, _, _, traj_path, _ = long_rollout.SYSTEMS[args.system]
    traj = np.load(traj_path, mmap_mode="r")
    ca, _ = build_msm.ca_indices(args.system)
    dt = json.loads(next(Path(args.rollouts).glob("seed*/summary.json")).read_text())["lag_ns"]  # model step, ns
    step = round(dt / 0.2)  # in 200 ps MD frames

    model_groups: dict[int, list[np.ndarray]] = {}
    md_groups: dict[int, list[np.ndarray]] = {}
    for seed_dir in sorted(Path(args.rollouts).glob("seed*")):
        starts = np.load(seed_dir / "rmsd.npz")["starts"]
        top = md.load(str(seed_dir / "topology_heavy.pdb")).topology
        for i, s in enumerate(starts):
            x = md.load(str(seed_dir / f"model_start{i}.xtc"), top=top).xyz[:, ca] * 10.0
            x0 = np.asarray(traj[s][ca], dtype=np.float32)[None]
            model_groups.setdefault(int(s), []).append(feat.assign(np.concatenate([x0, x])))
            if int(s) not in md_groups:
                y = np.asarray(traj[s: s + step * len(x) + 1: step][:, ca], dtype=np.float32)
                md_groups[int(s)] = [feat.assign(y)]
    keys = sorted(model_groups)
    mg, pg = [model_groups[k] for k in keys], [md_groups[k] for k in keys]
    n_model = sum(len(g) for g in mg)
    span_us = (len(mg[0][0]) - 1) * dt / 1000
    print(f"{args.system}: {len(keys)} starts, {n_model} model trajectories x {span_us:.1f} us", flush=True)

    # full-MD MSM at the same lags, on the 1 ns discrete trajectory
    md_dtraj = np.load(d / "dtraj.npy")
    result = {"system": args.system, "rollouts": args.rollouts, "step_ns": dt, "n_starts": len(keys),
              "n_model_traj": n_model, "span_us": span_us, "lags": {}}
    for lag_ns in args.lags:
        lag = round(lag_ns / dt)
        full = estimate([md_dtraj], round(lag_ns / md_summary["dt_ns"]), folded_set, frac_f, md_summary["dt_ns"])
        r = {"md_full": full,
             "model": estimate([x for g in mg for x in g], lag, folded_set, frac_f, dt),
             "model_ci": boot(mg, lag, folded_set, frac_f, dt, args.n_boot),
             "md_paired": estimate([x for g in pg for x in g], lag, folded_set, frac_f, dt),
             "md_paired_ci": boot(pg, lag, folded_set, frac_f, dt, args.n_boot)}
        result["lags"][str(lag_ns)] = r
        print(f"lag {lag_ns:.0f} ns")
        for k in ("md_full", "md_paired", "model"):
            v = r[k]
            ci = r.get(f"{k}_ci", {})
            if v is None:  # e.g. folded and unfolded starts never connected: no folding process
                print(f"  {k:10s} no two-state estimate on the largest connected set")
                continue
            print(f"  {k:10s} " + "  ".join(
                f"{q} {v[q]:.3g}" + (f" [{ci[q][0]:.3g}, {ci[q][1]:.3g}]" if q in ci else "")
                for q in ("pcca_folded_population", "t2_us", "tau_fold_us", "tau_unfold_us")), flush=True)
    (d / f"model_{args.name or Path(args.rollouts).name}.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
