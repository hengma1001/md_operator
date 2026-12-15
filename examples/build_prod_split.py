"""Resolve one non-leaking train/val split across every corpus of the production mixture.

    python examples/build_prod_split.py --out data/splits_prod

The corpora overlap. 173 CATH domains are in both mdCATH and MSR_cath2; 38 of
the 50 ONE_cath1 systems are mdCATH training domains; every megasim mutant
belongs to a wild-type family that other mutants share. Splitting each corpus on
its own would put a domain in mdCATH's training set and in MSR_cath2's
validation set at the same time, and the validation loss would then be measuring
a protein the model trained on.

So the split is resolved once, globally, from the frozen per-corpus splits that
``mol_ensemble_gen/splits`` already publishes (dated 2026-08-28 for mdCATH and
2026-12-14 for megasim). The rule is one sentence:

    a protein that is held out, benchmarked or sealed in ANY corpus is never
    trained on in ANY corpus.

Names are reconciled through a canonical id per protein -- ``cath2_1a6sA00``,
``cath1_1a6sA00`` and ``1a6sA00`` are one domain; ``msmut_X`` and the directory
``X`` are one mutant -- so the rule can be applied across corpora that each
spell the same protein differently.

mdCATH's sealed ``test_60`` is dropped from training *and* from validation: a
sealed set is for final reporting, and scoring it in the training loop would
unseal it. ATLAS's 82-chain test split lives in a different directory and is
never read here.

Writes ``<out>/<corpus>_{train,val}.txt`` plus ``<out>/report.json`` recording
every overlap found and every name dropped, with the reason.

**One leakage axis is not checked here:** whether an ATLAS chain is the same
protein as a CATH domain under a different name. ATLAS is keyed by PDB chain and
the CATH corpora by domain, and deciding that needs a sequence alignment across
~8,000 systems. It is recorded as an open risk in the protocol rather than
silently assumed away.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

SPLITS = Path("/homes/heng.ma/Research/pkgs/mol_ensemble_gen/splits")


def read(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(path)
    return [ln.split()[0] for ln in path.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.lstrip().startswith("#")]


def canon(name: str) -> str:
    """Canonical protein id, so the same protein matches across corpora."""
    for prefix in ("cath2_", "cath1_", "msmut_"):
        if name.startswith(prefix):
            return name[len(prefix):]
    if name.startswith("mswt_"):  # mswt_<wt>__<view> -> the wild type
        return name[len("mswt_"):].rsplit("__", 1)[0]
    return name


def manifest_names(prepared: Path) -> list[str]:
    m = json.loads((prepared / "manifest.json").read_text(encoding="utf-8"))
    return [c["name"] for c in m["chains"]]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", default="data/splits_prod")
    p.add_argument("--data", default="data", help="root holding the prepared corpora")
    args = p.parse_args()
    out, root = Path(args.out), Path(args.data)
    out.mkdir(parents=True, exist_ok=True)

    # ---- the frozen per-corpus splits -----------------------------------
    mdcath_train, mdcath_val, mdcath_test = (read(SPLITS / f) for f in ("train_4842.txt", "val_496.txt", "test_60.txt"))
    msr_train, msr_val = read(SPLITS / "msr_cath2_train.txt"), read(SPLITS / "msr_cath2_val.txt")
    one_train, one_val = read(SPLITS / "one_cath1_train.txt"), read(SPLITS / "one_cath1_val.txt")
    one_held = read(SPLITS / "one_cath1_heldout.txt")
    mg = SPLITS / "megasim"
    mut_train, mut_val = read(mg / "train_mutants.txt"), read(mg / "val_mutants.txt")
    mut_held, mut_bench = read(mg / "heldout_mutants.txt"), read(mg / "bench_mutants.txt")
    wt_train, wt_val = read(mg / "train_wt_folded.txt"), read(mg / "val_wt_folded.txt")
    wt_bench = read(mg / "bench_wt.txt")
    for extra in ("train_wt_disp_unfolded.txt", "train_wt_ff14sb_unfolded.txt"):
        wt_train += read(mg / extra)
    for extra in ("val_wt_disp_unfolded.txt", "val_wt_ff14sb_unfolded.txt"):
        if (mg / extra).exists():
            wt_val += read(mg / extra)
    atlas_split = json.loads(Path("runs/atlas_flowfull/atlas_split.json").read_text(encoding="utf-8"))

    # ---- the global never-train set -------------------------------------
    never_train: dict[str, str] = {}

    def forbid(names, reason):
        for n in names:
            never_train.setdefault(canon(n), reason)

    forbid(mdcath_test, "mdcath test_60 (sealed)")
    forbid(mdcath_val, "mdcath val_496")
    forbid(msr_val, "msr_cath2 val")
    forbid(one_held, "one_cath1 heldout")
    forbid(one_val, "one_cath1 val")
    forbid(mut_held, "megasim heldout_mutants")
    forbid(mut_bench, "megasim bench_mutants")
    forbid(mut_val, "megasim val_mutants")
    forbid(wt_bench, "megasim bench_wt")
    forbid(wt_val, "megasim val_wt")
    forbid(atlas_split["val"], "atlas val")

    sealed = {canon(n) for n in mdcath_test}

    corpora = {
        "mdcath": (root / "mdcath", mdcath_train, mdcath_val),
        "msr_cath2": (root / "msr_cath2", msr_train, msr_val),
        "one_cath1": (root / "one_cath1", one_train, one_val),
        "atlas": (root / "atlas", atlas_split["train"], atlas_split["val"]),
        "megasim_wt": (root / "megasim_wt", wt_train, wt_val),
        "megasim_mutants": (root / "megasim_mutants", mut_train, mut_val),
    }

    report: dict = {"rule": "held out, benchmarked or sealed anywhere -> never trained anywhere",
                    "never_train_canonical": len(never_train), "corpora": {}}
    for name, (prepared, train_names, val_names) in corpora.items():
        if not (prepared / "manifest.json").exists():
            report["corpora"][name] = {"error": f"no manifest at {prepared}"}
            print(f"[skip] {name}: no manifest at {prepared}")
            continue
        present = set(manifest_names(prepared))
        # megasim mutants are prepared under their directory name, the splits
        # spell them msmut_<dir>; match on the canonical id either way.
        by_canon: dict[str, list[str]] = {}
        for n in present:
            by_canon.setdefault(canon(n), []).append(n)

        def resolve(names):
            got = []
            for n in names:
                got += by_canon.get(canon(n), [])
            return sorted(set(got))

        val = resolve(val_names)
        train_all = resolve(train_names)
        dropped = {n: never_train[canon(n)] for n in train_all if canon(n) in never_train}
        train = [n for n in train_all if canon(n) not in never_train]
        val = [n for n in val if canon(n) not in sealed]
        (out / f"{name}_train.txt").write_text(
            f"# {name} production training systems. Built by examples/build_prod_split.py.\n"
            f"# Rule: a protein held out, benchmarked or sealed in any corpus is never trained on here.\n"
            + "\n".join(train) + "\n", encoding="utf-8")
        (out / f"{name}_val.txt").write_text(
            f"# {name} production validation systems. Built by examples/build_prod_split.py.\n"
            + "\n".join(val) + "\n", encoding="utf-8")
        report["corpora"][name] = {
            "n_in_manifest": len(present), "n_train": len(train), "n_val": len(val),
            "n_dropped_from_train": len(dropped),
            "dropped_reasons": {r: sum(1 for v in dropped.values() if v == r) for r in sorted(set(dropped.values()))},
            "n_split_names_not_in_manifest": len(set(train_names) | set(val_names))
                                             - len({canon(n) for n in train_all + val}),
        }
        print(f"{name:16s} {len(train):6d} train / {len(val):4d} val   "
              f"(dropped {len(dropped)} leaking: {report['corpora'][name]['dropped_reasons']})")

    # overlaps between corpora, for the record
    canon_sets = {}
    for name, (prepared, _, _) in corpora.items():
        if (prepared / "manifest.json").exists():
            canon_sets[name] = {canon(n) for n in manifest_names(prepared)}
    names = sorted(canon_sets)
    report["overlaps"] = {f"{a}&{b}": len(canon_sets[a] & canon_sets[b])
                          for i, a in enumerate(names) for b in names[i + 1:] if canon_sets[a] & canon_sets[b]}
    (out / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print("\noverlaps between corpora (canonical ids):", report["overlaps"])
    print("wrote", out)


if __name__ == "__main__":
    main()
