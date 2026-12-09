"""Score eval_barnase_barstar.py rollouts against the same runs' MD.

    python examples/analyze_barnase_barstar.py runs/bnbs_zeroshot [runs/bnbs_twochain ...]

Model frames are at 10, 15, ..., 200 ns (39 steps of 5 ns after the MD history
at 0 and 5 ns); MD is read at the same frames. Intervals are 95% bootstraps
over runs, with a run's replicas averaged first. Endpoints and predictions:
docs/barnase_barstar.md.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

import eval_barnase_barstar as ev

N_BOOT = 10_000


def load_shards(out: str) -> dict:
    parts = [np.load(p, allow_pickle=True) for p in sorted(Path(out).glob("shard*of*.npz"))]
    d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0].files if k != "meta"}
    d["meta"] = json.loads(str(parts[0]["meta"]))
    return d


def boot(per_run: np.ndarray, stat=np.mean, seed: int = 0) -> list[float]:
    idx = np.random.default_rng(seed).integers(0, len(per_run), (N_BOOT, len(per_run)))
    v = np.array([stat(per_run[i]) for i in idx])
    return [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]


def by_run(runs: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Average replicas within a run. Returns (run ids, [n_runs, ...])."""
    u = np.unique(runs)
    return u, np.stack([np.nanmean(values[runs == k], 0) for k in u])


def md_traces(m, X, runs: np.ndarray, times: np.ndarray, top) -> dict:
    """COM, fnat, worst contact and relative move for MD at the model's times; NaN past a short run's end."""
    score = ev.Scorer(m, top)
    off, length = np.array(m["offsets"]), np.array(m["lengths"])
    out = {k: np.full((len(runs), len(times)), np.nan) for k in ("com_A", "fnat", "worst_A", "rel_move_A")}
    for i, k in enumerate(runs):
        ok = times < length[k]
        idx = off[k] + np.concatenate([[times[0] - (times[1] - times[0])], times[ok]])
        fr = torch.from_numpy(np.asarray(X[idx]))
        s = score(fr[1:])
        for key in ("com_A", "fnat", "worst_A"):
            out[key][i, ok] = s[key]
        out["rel_move_A"][i, ok] = ev.relative_moves(fr[:1], fr[1:].unsqueeze(0), score.na)[0].numpy()
    return out


def superpose_all(x: np.ndarray, ref: np.ndarray) -> np.ndarray:
    xc = x - x.mean(1, keepdims=True)
    r = ref - ref.mean(0)
    u, _, vt = np.linalg.svd(np.einsum("nai,aj->nij", xc, r))
    d = np.sign(np.linalg.det(u @ vt))
    u[:, :, -1] *= d[:, None]
    return np.einsum("nai,nij->naj", xc, u @ vt)


def rmsf(frames: np.ndarray) -> np.ndarray:
    """Per-atom RMSF of [N, n, 3] after two rounds of superposition onto the mean."""
    ref = frames[0]
    for _ in range(2):
        al = superpose_all(frames, ref)
        ref = al.mean(0)
    return np.sqrt(((al - ref) ** 2).sum(-1).mean(0))


def analyze(out: str) -> dict:
    import mdtraj as md

    d = load_shards(out)
    m, f, X = ev.load_data()
    top = md.load(str(ev.DATA / "topology_heavy.pdb")).topology
    lag, steps = d["meta"]["lag"], d["meta"]["steps"]
    times = lag * np.arange(2, steps + 2)  # 10 ... 200 ns
    na_res = top.chain(0).n_residues
    res = {"meta": d["meta"], "n_rollouts": int(len(d["run"]))}

    for kind in ("bound", "unbound"):
        sel = d["kind"] == kind
        if not sel.any():
            continue
        runs = d["run"][sel]
        u, mo = {}, {}
        for key in ("com_A", "fnat", "worst_A", "rel_move_A", "bond_rms_A", "step_A"):
            ids, mo[key] = by_run(runs, d[key][sel].astype(float))
        mdt = md_traces(m, X, ids, times, top)
        r = {"n_runs": int(len(ids)), "n_rollouts": int(sel.sum())}

        def pair(name, mo_run, md_run, stat=np.mean):
            ok = np.isfinite(md_run)  # a short MD run has no frame at the latest times
            mo_run, md_run = mo_run[ok], md_run[ok]
            diff = mo_run - md_run
            r[name] = {"model": float(stat(mo_run)), "md": float(stat(md_run)), "model_ci": boot(mo_run, stat),
                       "md_ci": boot(md_run, stat), "diff": float(np.mean(diff)), "diff_ci": boot(diff)}

        pair("frac_bound", (mo["fnat"] >= ev.BOUND).mean(1), np.nanmean(mdt["fnat"] >= ev.BOUND, 1))
        pair("mean_fnat", mo["fnat"].mean(1), np.nanmean(mdt["fnat"], 1))
        pair("mean_com_A", mo["com_A"].mean(1), np.nanmean(mdt["com_A"], 1))
        pair("com_at_200ns_A", mo["com_A"][:, -1], mdt["com_A"][:, -1])
        r["bond_rms_A"] = {"mean": float(mo["bond_rms_A"].mean()), "ci": boot(mo["bond_rms_A"].mean(1)),
                           "at_200ns": float(mo["bond_rms_A"][:, -1].mean())}
        # worst contact: over every model frame, not averaged
        w = d["worst_A"][sel]
        r["worst_contact"] = {"frac_ge_2.0A": float((w >= 2.0).mean()), "min_A": float(w.min()),
                              "median_A": float(np.median(w)), "md_frac_ge_2.0A": float(np.nanmean(mdt["worst_A"] >= 2.0))}

        # first step, from real MD history (5 -> 10 ns): every rollout, against each run's MD
        m1 = d["rel_move_A"][sel][:, 0]
        md1 = mdt["rel_move_A"][:, 0]
        rr = np.random.default_rng(2).integers(0, len(ids), (N_BOOT, len(ids)))
        rep = {k: np.where(runs == k)[0] for k in ids}

        def pct_ci(q):
            vm, vd = [], []
            for i in rr:
                vm.append(np.percentile(np.concatenate([m1[rep[ids[j]]] for j in i]), q))
                vd.append(np.percentile(md1[i], q))
            return [float(np.percentile(vm, 2.5)), float(np.percentile(vm, 97.5))], \
                   [float(np.percentile(vd, 2.5)), float(np.percentile(vd, 97.5))]

        r["first_step_rel_move_A"] = {}
        for q in (50, 95):
            cm, cd = pct_ci(q)
            r["first_step_rel_move_A"][f"p{q}"] = {"model": float(np.percentile(m1, q)), "model_ci": cm,
                                                    "md": float(np.percentile(md1, q)), "md_ci": cd}
        r["rel_move_all_steps_A"] = {"model_p50": float(np.percentile(d["rel_move_A"][sel], 50)),
                                     "model_p95": float(np.percentile(d["rel_move_A"][sel], 95)),
                                     "md_p50": float(np.nanpercentile(mdt["rel_move_A"], 50)),
                                     "md_p95": float(np.nanpercentile(mdt["rel_move_A"], 95))}
        # pooled COM distribution 10-200 ns
        r["com_pooled_A"] = {"model_p5_50_95": np.percentile(d["com_A"][sel], [5, 50, 95]).tolist(),
                             "md_p5_50_95": np.nanpercentile(mdt["com_A"], [5, 50, 95]).tolist(),
                             "model_frac_gt_50A": float((d["com_A"][sel] > 50).mean()),
                             "md_frac_gt_50A": float(np.nanmean(mdt["com_A"] > 50))}
        if kind == "unbound":
            reach_mo = d["fnat"][sel].max(1) >= ev.BOUND
            reach_md = np.nanmax(mdt["fnat"], 1) >= ev.BOUND
            off, length = np.array(m["offsets"]), np.array(m["lengths"])
            reach_md_1ns = np.array([f["fnat"][off[k] : off[k] + length[k]].max() >= ev.BOUND for k in ids])
            r["association"] = {
                "model_runs": int(reach_mo.sum()), "of": int(len(reach_mo)),
                "md_runs_at_model_times": int(reach_md.sum()), "md_runs_any_frame_1ns": int(reach_md_1ns.sum()),
                "model_run_ids": [int(k) for k in runs[reach_mo]], "md_run_ids": [int(k) for k in ids[reach_md_1ns]],
            }
        if kind == "bound" and d["ca"][sel][0].size:
            ca_mo = np.stack([c.astype(np.float32) for c in d["ca"][sel]])  # [R, S, nCA, 3]
            off = np.array(m["offsets"])
            ca_idx = top.select("name CA")
            md_ca = np.stack([np.asarray(X[off[k] + times])[:, ca_idx] for k in ids])  # [runs, S, nCA, 3]
            reps = d["replica"][sel]
            chains = {"barnase": slice(0, na_res), "barstar": slice(na_res, None)}
            r["rmsf"] = {}
            for name, sl in chains.items():
                md_r = rmsf(md_ca[:, :, sl].reshape(-1, *md_ca[0, 0, sl].shape))
                sets = [rmsf(ca_mo[reps == k][:, :, sl].reshape(-1, *md_ca[0, 0, sl].shape)) for k in np.unique(reps)]
                mo_r = np.mean(sets, 0)
                r["rmsf"][name] = {"pearson": float(np.corrcoef(md_r, mo_r)[0, 1]),
                                   "per_set_pearson": [float(np.corrcoef(md_r, s)[0, 1]) for s in sets],
                                   "scale": float(mo_r.mean() / md_r.mean()),
                                   "md_mean_A": float(md_r.mean()), "model_mean_A": float(mo_r.mean()),
                                   "md": md_r.tolist(), "model": mo_r.tolist()}
        res[kind] = r

    Path(out, "summary.json").write_text(json.dumps(res, indent=1))
    show(res)
    return res


def show(res: dict) -> None:
    print(f"== {res['meta']['encoding']}  ({res['n_rollouts']} rollouts)")
    for kind in ("bound", "unbound"):
        if kind not in res:
            continue
        r = res[kind]
        print(f"-- {kind}: {r['n_runs']} runs, {r['n_rollouts']} rollouts")
        for key in ("frac_bound", "mean_fnat", "mean_com_A", "com_at_200ns_A"):
            x = r[key]
            print(f"  {key:16s} model {x['model']:.3f} [{x['model_ci'][0]:.3f}, {x['model_ci'][1]:.3f}]  "
                  f"MD {x['md']:.3f} [{x['md_ci'][0]:.3f}, {x['md_ci'][1]:.3f}]  "
                  f"diff {x['diff']:+.3f} [{x['diff_ci'][0]:+.3f}, {x['diff_ci'][1]:+.3f}]")
        b = r["bond_rms_A"]
        print(f"  bond RMS         {b['mean']:.3f} [{b['ci'][0]:.3f}, {b['ci'][1]:.3f}], at 200 ns {b['at_200ns']:.3f}")
        w = r["worst_contact"]
        print(f"  worst contact    >=2.0 A in {w['frac_ge_2.0A']:.4f} of frames (MD {w['md_frac_ge_2.0A']:.4f}), "
              f"min {w['min_A']:.2f}, median {w['median_A']:.2f}")
        for q, x in r["first_step_rel_move_A"].items():
            print(f"  1st-step rel move {q}: model {x['model']:.2f} [{x['model_ci'][0]:.2f}, {x['model_ci'][1]:.2f}]  "
                  f"MD {x['md']:.2f} [{x['md_ci'][0]:.2f}, {x['md_ci'][1]:.2f}]")
        a = r["rel_move_all_steps_A"]
        print(f"  rel move, all steps: model p50 {a['model_p50']:.2f} p95 {a['model_p95']:.2f} | "
              f"MD p50 {a['md_p50']:.2f} p95 {a['md_p95']:.2f}")
        c = r["com_pooled_A"]
        print(f"  COM pooled p5/50/95: model {np.round(c['model_p5_50_95'], 1)}  MD {np.round(c['md_p5_50_95'], 1)}  "
              f">50 A: model {c['model_frac_gt_50A']:.4f} MD {c['md_frac_gt_50A']:.4f}")
        if "association" in r:
            a = r["association"]
            print(f"  association: model {a['model_runs']}/{a['of']}, MD {a['md_runs_at_model_times']} at model times, "
                  f"{a['md_runs_any_frame_1ns']} at 1 ns")
        if "rmsf" in r:
            for name, x in r["rmsf"].items():
                print(f"  RMSF {name:8s} r {x['pearson']:.3f} (sets {np.round(x['per_set_pearson'], 3)}), "
                      f"scale {x['scale']:.2f} (MD {x['md_mean_A']:.2f}, model {x['model_mean_A']:.2f} A)")


if __name__ == "__main__":
    for o in sys.argv[1:]:
        analyze(o)
