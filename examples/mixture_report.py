"""Inventory the prepared corpora and derive the mixture's ``sigma_data``.

    python examples/mixture_report.py --config examples/train_prod.yaml

Prints one row per corpus -- systems, runs, frames, simulated time, frame
interval, temperatures, the lag band the config gives it in frames and in
nanoseconds -- and then the pooled superposed heavy-atom RMS displacement that
``sigma_data`` should be set from.

Why pool rather than guess: ``sigma_data`` is the EDM scale of the *target*, and
the target here is a displacement whose size varies by a factor of five across
the mixture (1.7 A for a 0.2 ns ATLAS step, 13 A for a 100 ns mdCATH step at
450 K). Setting it from one corpus puts most of the others in the wrong noise
band. The pooled value is weighted by each corpus's configured mixture weight,
not by its size, because the weight is what decides how often the model actually
sees that corpus.

With ``--check`` it also verifies that every corpus's shortest run can hold the
widest window its lag band asks for, which is the failure that silently drops
trajectories at training time.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def load_manifest(prepared: Path) -> dict:
    return json.loads((prepared / "manifest.json").read_text(encoding="utf-8"))


def corpus_rows(entry: dict, names: set[str] | None) -> dict:
    prepared = Path(entry["prepared_dir"])
    m = load_manifest(prepared)
    chains = [c for c in m["chains"]
              if int(entry.get("min_residues", 0)) <= c["n_residues"] <= int(entry.get("max_residues", 10**9))]
    if names is not None:
        chains = [c for c in chains if c["name"] in names]
    runs = [r for c in chains for r in c["runs"]]
    frames = sum(int(r["n_frames"]) for r in runs)
    fi = sorted({float(c["frame_interval_ps"]) for c in chains}) or [0.0]
    temps = sorted({float(r.get("temperature_k", c.get("temperature_k", 300.0)))
                    for c in chains for r in c["runs"]})
    shortest = min((int(r["n_frames"]) for r in runs), default=0)
    res = [c["n_residues"] for c in chains]
    return {
        "systems": len(chains), "runs": len(runs), "frames": frames,
        "frame_interval_ps": fi[0] if len(fi) == 1 else fi,
        "sim_ms": frames * fi[0] / 1e9 if len(fi) == 1 else None,
        "temperatures": temps, "shortest_run": shortest,
        "residues": (min(res), int(np.median(res)), max(res)) if res else None,
        "chains": chains,
    }


def displacement(chains: list[dict], lo: int, hi: int) -> float | None:
    """RMS displacement over the lag band, pooled over systems and temperatures."""
    vals = []
    for c in chains:
        d = c.get("rms_displacement_A")
        if not d:
            continue
        if all(isinstance(v, dict) for v in d.values()):  # mdCATH: by temperature
            for by_lag in d.values():
                vals += [v for k, v in by_lag.items() if v is not None and lo <= int(k) <= hi]
        else:
            vals += [v for k, v in d.items() if v is not None and lo <= int(k) <= hi]
    return float(np.sqrt(np.mean(np.square(vals)))) if vals else None


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", default="examples/train_prod.yaml")
    p.add_argument("--splits", default=None, help="restrict to <splits>/<name>_train.txt")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()

    import yaml
    spec = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    history_len = int(spec.get("model", {}).get("history_len", 2))

    print(f"{'corpus':16s} {'systems':>8s} {'runs':>8s} {'frames':>11s} {'sim':>9s} {'step':>8s} "
          f"{'lag band':>18s} {'residues':>16s} {'T (K)':>18s}")
    rows, total_frames = [], 0
    for entry in spec["datasets"]:
        name = entry["name"]
        names = None
        if args.splits:
            f = Path(args.splits) / f"{name}_train.txt"
            if f.exists():
                names = {ln.split()[0] for ln in f.read_text(encoding="utf-8").splitlines()
                         if ln.strip() and not ln.lstrip().startswith("#")}
        try:
            r = corpus_rows(entry, names)
        except FileNotFoundError:
            print(f"{name:16s} {'-- not prepared --':>40s}")
            continue
        lo, hi = int(entry["lag_frames_min"]), int(entry["lag_frames_max"])
        fi = r["frame_interval_ps"]
        band = f"{lo}-{hi} fr" if not isinstance(fi, float) else f"{lo * fi / 1000:g}-{hi * fi / 1000:g} ns"
        res = f"{r['residues'][0]}/{r['residues'][1]}/{r['residues'][2]}" if r["residues"] else "-"
        temps = ",".join(f"{t:g}" for t in r["temperatures"][:5]) + ("+" if len(r["temperatures"]) > 5 else "")
        sim = f"{r['sim_ms']:.2f} ms" if r["sim_ms"] else "-"
        step = f"{fi / 1000:g} ns" if isinstance(fi, float) else "mixed"
        print(f"{name:16s} {r['systems']:8d} {r['runs']:8d} {r['frames']:11,d} {sim:>9s} {step:>8s} "
              f"{band:>18s} {res:>16s} {temps:>18s}")
        total_frames += r["frames"]
        rows.append((entry, r, lo, hi))
        if args.check:
            span = history_len * hi
            if r["shortest_run"] <= span:
                n_short = sum(1 for c in r["chains"] for run in c["runs"] if int(run["n_frames"]) <= span)
                print(f"{'':16s}   note: {n_short} runs are <= the {span}-frame window this band needs "
                      f"(shortest {r['shortest_run']}); they will be dropped at load")

    print(f"\ntotal frames in the mixture: {total_frames:,}")
    print(f"\n{'corpus':16s} {'weight':>7s} {'RMS displacement over its band (A)':>36s}")
    num, den = 0.0, 0.0
    for entry, r, lo, hi in rows:
        d = displacement(r["chains"], lo, hi)
        w = float(entry.get("weight", 1.0))
        if d is not None:
            num += w * d ** 2
            den += w
        print(f"{entry['name']:16s} {w:7.2f} {('%.2f' % d) if d is not None else 'not measured':>36s}")
    if den:
        print(f"\npooled sigma_data (weight-weighted RMS): {np.sqrt(num / den):.2f} A")
        print(f"config says sigma_data: {spec.get('model', {}).get('sigma_data')}")


if __name__ == "__main__":
    main()
