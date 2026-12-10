"""Markov state models of the DESRES fast-folding trajectories.

    PYTHONPATH=examples python examples/build_msm.py --system cln025
    PYTHONPATH=examples python examples/build_msm.py --system bba
    PYTHONPATH=examples python examples/build_msm.py --system nug2

The whole prepared MD trajectory (``data/<name>_heavy.npy``, 200 ps frames) is
read every ``--stride`` frames (default 1 ns) and featurized as inverse C-alpha
pair distances (|i - j| >= 3, in 1/A). TICA at ``--tica-lag``, kinetic map,
``--dim`` dimensions (default 2), then k-means into ``--n-clusters``
microstates fitted on every ``--fit-every``-th frame and assigned to all.

Why 2 ICs of inverse distances: a scan over {distances, inverse distances,
sigmoid contacts} x {2, 4, 8} ICs x {kinetic, commute} map found that with
more ICs the slowest MSM process stops being folding. On BBA the 2-state
PCCA+ split becomes two unfolded sets (median RMSD 7.8 / 10 A); on NuG2 it
becomes a ~300 us process inside the folded state (2.4 / 3.2 A). With 2 ICs
of inverse distances every system splits into folded and unfolded.

From the discrete trajectory:

* implied timescales with Bayesian-MSM 95% intervals over a lag grid;
* at ``--msm-lag``: a reversible maximum-likelihood MSM, a 2-state PCCA+
  split, and a Chapman-Kolmogorov test on the PCCA+ sets. Two 95% intervals:
  the Bayesian-MSM posterior, and a bootstrap over ``--n-blocks`` contiguous
  blocks. Quote the block one -- the posterior assumes independent counts and
  comes out several times narrower when there are only ~10 folding events;
* folding kinetics read as a two-state process: the slowest implied timescale
  t2 = 1 / (k_f + k_u) and the PCCA+ populations give tau_fold = t2 / pi_F and
  tau_unfold = t2 / pi_U. (Counting core-to-core passages on the 1 ns RMSD
  trace instead picks up every brief excursion: on Chignolin it gives waits
  4x shorter than t2 allows.)
* the stationary folded fraction (C-alpha RMSD < 2.5 A, the threshold every
  evaluation in this project uses), against the raw MD fraction with a
  10-block bootstrap interval.

Writes ``<out>/<system>/``: ``featurizer.pkl`` (pair indices, TICA model,
cluster centres -- what is needed to place model frames on the same states),
``dtraj.npy``, ``rmsd.npy``, ``tics.npy``, ``its.npz``, ``folded_set.npy`` and
``summary.json``.
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np

import long_rollout

FOLDED_A = 2.5
SYSTEMS = ("bba", "cln025", "nug2")
LAGS_NS = (1, 2, 5, 10, 20, 30, 50, 75, 100, 150, 200, 300)


def ca_indices(system: str) -> tuple[np.ndarray, np.ndarray]:
    """C-alpha indices into the heavy-atom array, and the native C-alpha coordinates (A)."""
    import mdtraj as md

    _, pdb, native_pdb, _, _ = long_rollout.SYSTEMS[system]
    top = md.load(pdb)
    heavy_top = top.atom_slice(top.topology.select("not element H")).topology
    ca = heavy_top.select("name CA")
    nat = md.load(native_pdb)
    native = nat.atom_slice(nat.topology.select("name CA")).xyz[0] * 10.0
    return ca, native


def pair_distances(ca_xyz: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    """[N, nCA, 3] -> [N, nPairs] distances in the input's units."""
    return np.linalg.norm(ca_xyz[:, pairs[:, 0]] - ca_xyz[:, pairs[:, 1]], axis=-1).astype(np.float32)


def featurize(ca_xyz: np.ndarray, pairs: np.ndarray, kind: str) -> np.ndarray:
    d = pair_distances(ca_xyz, pairs)
    return d if kind == "dist" else (1.0 / d).astype(np.float32)


class Featurizer:
    """Pair distances -> TICA -> nearest cluster centre; fitted on MD, applied to anything."""

    def __init__(self, pairs, tica, centers, kind="inv"):
        self.pairs, self.tica, self.centers, self.kind = pairs, tica, centers, kind

    def tics(self, ca_xyz: np.ndarray) -> np.ndarray:
        return self.tica.transform(featurize(ca_xyz, self.pairs, self.kind))

    def assign(self, ca_xyz: np.ndarray) -> np.ndarray:
        y = self.tics(ca_xyz)
        d = ((y[:, None, :] - self.centers[None]) ** 2).sum(-1)
        return d.argmin(1)


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if name == "Featurizer":  # pickled from ``python build_msm.py``, i.e. as __main__.Featurizer
            return Featurizer
        return super().find_class(module, name)


def load(path: Path) -> Featurizer:
    with open(path, "rb") as f:
        return _Unpickler(f).load()


def block_ci(x: np.ndarray, n_blocks: int = 10, seed: int = 0) -> list[float]:
    """95% interval on a mean by bootstrapping contiguous blocks."""
    m = np.array([b.mean() for b in np.array_split(x, n_blocks)])
    idx = np.random.default_rng(seed).integers(0, n_blocks, (2000, n_blocks))
    return [float(np.percentile(m[idx].mean(1), 2.5)), float(np.percentile(m[idx].mean(1), 97.5))]


def msm_kinetics(msm, folded_set: np.ndarray, frac_folded_state: np.ndarray, dt_ns: float) -> dict:
    """Folding kinetics of one MSM, two-state reading of its slowest process.

    ``folded_set``: microstate symbols of the folded PCCA+ set. With relaxation
    time t2 = 1 / (k_f + k_u) and populations pi_F, pi_U of the two sets,
    tau_fold = 1 / k_f = t2 / pi_F and tau_unfold = t2 / pi_U.
    """
    act = msm.count_model.state_symbols
    pi = msm.stationary_distribution
    pi_f = float(pi[np.isin(act, folded_set)].sum())
    t2 = float(msm.timescales(1)[0] * dt_ns / 1000)  # timescales() is in trajectory steps
    return {
        "folded_fraction": float(pi @ frac_folded_state[act]),  # RMSD < 2.5 A, reweighted
        "pcca_folded_population": pi_f,
        "t2_us": t2, "tau_fold_us": t2 / pi_f, "tau_unfold_us": t2 / (1 - pi_f),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--system", required=True, choices=SYSTEMS)
    p.add_argument("--stride", type=int, default=5, help="frames of 200 ps; 5 = 1 ns")
    p.add_argument("--tica-lag", type=float, default=5.0, help="ns")
    p.add_argument("--features", default="inv", choices=("inv", "dist"),
                   help="inverse C-alpha distances (default) or distances")
    p.add_argument("--dim", type=int, default=2, help="TICA dimensions")
    p.add_argument("--n-clusters", type=int, default=200)
    p.add_argument("--fit-every", type=int, default=10)
    p.add_argument("--msm-lag", type=float, default=None, help="ns; omit to only compute implied timescales")
    p.add_argument("--n-samples", type=int, default=200, help="Bayesian MSM posterior samples")
    p.add_argument("--n-blocks", type=int, default=10, help="contiguous blocks for the bootstrap")
    p.add_argument("--n-boot", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="runs/msm")
    args = p.parse_args()

    from deeptime.clustering import KMeans
    from deeptime.decomposition import TICA
    from deeptime.markov import TransitionCountEstimator
    from deeptime.markov.msm import BayesianMSM, MaximumLikelihoodMSM
    from deeptime.util.validation import implied_timescales

    t0 = time.time()
    out = Path(args.out) / args.system
    out.mkdir(parents=True, exist_ok=True)
    dt_ns = args.stride * 0.2
    _, _, _, traj_path, _ = long_rollout.SYSTEMS[args.system]
    ca, native = ca_indices(args.system)
    traj = np.load(traj_path, mmap_mode="r")
    n = len(ca)
    pairs = np.array([(i, j) for i in range(n) for j in range(i + 3, n)])

    feats, rmsd = [], []
    for a in range(0, traj.shape[0], 200_000):
        x = np.asarray(traj[a: a + 200_000: args.stride][:, ca], dtype=np.float32)
        feats.append(featurize(x, pairs, args.features))
        rmsd.append(long_rollout.ca_rmsd_to(x, native))
    feats, rmsd = np.concatenate(feats), np.concatenate(rmsd).astype(np.float32)
    print(f"{args.system}: {len(feats)} frames x {feats.shape[1]} distances, {len(feats) * dt_ns / 1000:.1f} us "
          f"({time.time() - t0:.0f} s)", flush=True)

    tlag = round(args.tica_lag / dt_ns)
    dim = args.dim
    tica = TICA(lagtime=tlag, dim=dim, scaling="kinetic_map").fit(feats).fetch_model()
    y = tica.transform(feats).astype(np.float32)
    del feats
    km = KMeans(n_clusters=args.n_clusters, init_strategy="kmeans++", max_iter=100, fixed_seed=args.seed,
                n_jobs=32).fit(y[:: args.fit_every]).fetch_model()
    dtraj = km.transform(y).astype(np.int32)
    feat = Featurizer(pairs, tica, km.cluster_centers.astype(np.float32), args.features)
    with open(out / "featurizer.pkl", "wb") as f:
        pickle.dump(feat, f)
    np.save(out / "dtraj.npy", dtraj)
    np.save(out / "rmsd.npy", rmsd)
    np.save(out / "tics.npy", y[:, :2])
    print(f"TICA dim {dim}, IC timescales "
          f"{(tica.timescales(tlag)[:dim] * dt_ns).round(1)} ns; k-means done ({time.time() - t0:.0f} s)", flush=True)

    # per-microstate RMSD statistics
    k = args.n_clusters
    med = np.array([np.median(rmsd[dtraj == i]) if (dtraj == i).any() else np.nan for i in range(k)])
    frac_f = np.array([(rmsd[dtraj == i] < FOLDED_A).mean() if (dtraj == i).any() else 0.0 for i in range(k)])

    lags = [round(l / dt_ns) for l in LAGS_NS if round(l / dt_ns) * 20 < len(dtraj)]
    models = []
    for lag in lags:
        counts = TransitionCountEstimator(lag, "effective").fit(dtraj).fetch_model().submodel_largest()
        models.append(BayesianMSM(n_samples=args.n_samples).fit(counts).fetch_model())
    its = implied_timescales(models, n_its=5)
    n_its = its.max_n_processes
    np.savez(out / "its.npz", lags_ns=np.array(lags) * dt_ns,
             its_ns=np.array([its.timescales_for_process(i) for i in range(n_its)]) * dt_ns,
             its_samples_ns=np.array([its.samples_for_process(i) for i in range(n_its)]) * dt_ns)
    print("implied timescales (ns), slowest 3, by lag:")
    for j, lag in enumerate(lags):
        ts = [its.timescales_for_process(i)[j] * dt_ns for i in range(min(3, n_its))]
        print(f"  lag {lag * dt_ns:6.0f} ns: " + "  ".join(f"{t:9.0f}" for t in ts), flush=True)

    summary = {
        "system": args.system, "n_frames": int(len(dtraj)), "dt_ns": dt_ns, "total_us": len(dtraj) * dt_ns / 1000,
        "n_pairs": int(len(pairs)), "features": args.features, "tica_lag_ns": args.tica_lag, "tica_dim": dim,
        "n_clusters": k,
        "md_folded_fraction": float((rmsd < FOLDED_A).mean()),
        "md_folded_fraction_ci": block_ci((rmsd < FOLDED_A).astype(float)),
    }
    print("MD folded fraction:", summary["md_folded_fraction"], summary["md_folded_fraction_ci"], flush=True)

    if args.msm_lag is not None:
        lag = round(args.msm_lag / dt_ns)
        counts = TransitionCountEstimator(lag, "effective").fit(dtraj).fetch_model().submodel_largest()
        msm = MaximumLikelihoodMSM(reversible=True).fit(counts).fetch_model()
        bayes = BayesianMSM(n_samples=args.n_samples).fit(counts).fetch_model()
        act = msm.count_model.state_symbols
        memb = msm.pcca(2).assignments
        pc_med = [float(np.median(rmsd[np.isin(dtraj, act[memb == m])])) for m in range(2)]
        folded_set = act[memb == int(np.argmin(pc_med))]
        ml = msm_kinetics(msm, folded_set, frac_f, dt_ns)
        samples = [msm_kinetics(x, folded_set, frac_f, dt_ns) for x in bayes.samples]
        ci = {key: [float(np.percentile([x[key] for x in samples], q)) for q in (2.5, 97.5)] for key in ml}
        # The Bayesian posterior treats every count as independent and is far too narrow when
        # the trajectory holds only ~10 folding events; resample contiguous blocks instead.
        blocks = np.array_split(dtraj, args.n_blocks)
        rng = np.random.default_rng(args.seed)
        boots = []
        for _ in range(args.n_boot):
            pick = [blocks[i] for i in rng.integers(0, args.n_blocks, args.n_blocks)]
            c = TransitionCountEstimator(lag, "effective").fit(pick).fetch_model().submodel_largest()
            boots.append(msm_kinetics(MaximumLikelihoodMSM(reversible=True).fit(c).fetch_model(),
                                      folded_set, frac_f, dt_ns))
        block = {key: [float(np.percentile([x[key] for x in boots], q)) for q in (2.5, 97.5)] for key in ml}
        ck =msm.ck_test([MaximumLikelihoodMSM(reversible=True).fit(
            TransitionCountEstimator(lag * m, "effective").fit(dtraj).fetch_model().submodel_largest()).fetch_model()
            for m in range(1, 6)], n_metastable_sets=2)
        summary["msm"] = {"lag_ns": args.msm_lag, "active_states": int(msm.n_states),
                          "active_fraction": float(counts.selected_count_fraction),
                          **ml, "ci_bayes": ci, "ci_block": block, "pcca_median_rmsd_A": pc_med,
                          "ck_predicted": np.real(ck.predictions).tolist(),
                          "ck_estimated": np.real(ck.estimates).tolist()}
        np.save(out / "folded_set.npy", folded_set)
        np.save(out / "frac_folded_state.npy", frac_f)
        np.save(out / "median_rmsd_state.npy", med)
        print("msm:", {kk: v for kk, v in summary["msm"].items() if not kk.startswith("ck")}, flush=True)

    summary["wall_s"] = time.time() - t0
    (out / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
