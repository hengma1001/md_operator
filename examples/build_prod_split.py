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

A system that this rule pulls out of a training list is **moved into that
corpus's validation list**, not thrown away: it is good MD data that the model
is now guaranteed never to have seen, which is exactly what validation wants.
mdCATH's sealed ``test_60`` is the one exception -- it is dropped from training
*and* from validation, because a sealed set is for final reporting and scoring
it in the training loop would unseal it. ATLAS's 82-chain test split lives in a
different directory and is never read here.

The moved systems are not a random sample of their corpus -- 289 of the 307 are
megasim point mutants of two proteins -- so each ``*_val.txt`` keeps them in a
separate labelled block and ``report.json`` lists them by name with the reason.
See ``docs/prod_protocol.md`` before reading a validation loss as a corpus-wide
number.

Writes ``<out>/<corpus>_{train,val}.txt`` plus ``<out>/report.json`` recording
every overlap found and every name dropped, with the reason.

Name matching is not enough for the zero-shot evaluation proteins. They live in
a different directory and so can never collide by name, but the same protein
can sit in a corpus under a CATH or PDB id of its own -- NuG2 is an engineered
protein G B1 variant, NTL9 is the N-terminal domain of ribosomal protein L9,
and both parents are everywhere. Every chain of every corpus is therefore
aligned against **all twelve** fast folders of Lindorff-Larsen et al. 2011
(``--no-homology`` to skip), and an outlier is moved from training to
validation -- for all twelve, not only the three scored today, so that scoring
the others later does not mean retraining.

**One leakage axis is still not checked here:** whether an ATLAS chain is the
same protein as a CATH domain under a different name. That is a different
question from the one above -- it is all-against-all across ~8,000 systems
rather than four queries against each -- and it is recorded as an open risk in
the protocol rather than silently assumed away.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

SPLITS = Path("/homes/heng.ma/Research/pkgs/mol_ensemble_gen/splits")

#: All twelve fast-folding proteins of Lindorff-Larsen, Piana, Dror & Shaw,
#: "How Fast-Folding Proteins Fold", Science 334, 517 (2011) -- the set this
#: project evaluates against, zero-shot. Three of them (Chignolin, BBA, NuG2)
#: are scored today; the rest are kept out so that scoring them later does not
#: require retraining.
#:
#: Provenance per sequence, because it matters which construct this is:
#:   * local DESRES topology under ``Research/FoldingTraj`` where we have one
#:     -- that is the exact sequence simulated, so it is preferred;
#:   * otherwise the RCSB entry the paper's Table 1 cites, fetched as FASTA.
#:
#: ``gb1_wildtype`` is not itself a fast folder: it is the wild type NuG2 was
#: engineered from, included so a GB1 relative that has drifted from NuG2's
#: redesigned hairpin is still caught. The other queries are already wild types
#: or parent domains for the same reason.
FAST_FOLDERS = {
    # ---- from the local DESRES trajectories --------------------------------
    "chignolin": "YYDPETGTWY",                                                  # CLN025
    "trp_cage": "DAYAQWLADGGPSSGRPPPS",                                         # TC10b, 2JOF with K8A
    "bba": "EQYTAKYKGRTFRNEKELRDFIEKFKGR",                                      # 1FME
    "villin": "LSDEDFKAVFGMTRSAFANLPLWLQQHLLKEKGLF",                            # 2F4K (HP35 Nle/Nle)
    "nug2": "DTYKLVIVLNGTTFTYTTEAVDAATAEKVFKQYANDAGVDGEWTYDAATKTFTVTE",         # 1MI0
    "alpha3d": "MGSWAEFKQRLAAIKTRLQALGGSEAELAAFEKEIAAFESELQAYKGKGNPEVEALRKEAAAIRDELQAYRHN",
    "lambda_repressor": "PLTQEQLEAARRLKAIWEKKKNELGLSYESVADKMGMGQSAVAALFNGINALNAYNAALLAKILKVSVEEFSPSIAREIY",
    # ---- from RCSB; no local copy of these four ----------------------------
    # 2F21 is *full-length* Pin1 (163 aa); the WW domain is its residues 6-45.
    # Using the whole entry as the query would normalise a 35-residue domain
    # hit down to ~21% and hide it -- the query has to be the domain.
    "ww_domain_pin1": "KLPPGWEKRMSADGRVYYFNHITNASQWERPSGNSSSGGK",
    # 2HBA is 50S ribosomal protein L9; NTL9 is its N-terminal 39 residues.
    "ntl9": "MKVIFLKDVKGMGKKGEIKNVADGYANNFLFKQGLAIEA",
    "bbl": "GSQNNDALSPAIRRLLAEWNLDASAIKGTGVGGRLTREDVEKHLAKA",                    # 2WXC
    "protein_b": "TIDQWLLKNAKEDAIAELKKAGITSDFYFNAINKAKTVEEVNALKNEILKAHA",        # 1PRB
    "homeodomain": "MKQWSENVEEKLKEFVKRHQRITQEELHQYAQRLGLNEEAIRQFFEEFEQRK",       # 2P6J
    # ---- the scaffold a designed fast folder was built from ----------------
    "gb1_wildtype": "MTYKLILNGKTLKGETTTEAVDAATAEKVFKQYANDNGVDGEWTYDDATKTFTVTE",
}

#: A hit must clear an absolute floor and a multiple of the query's own *median*
#: score over the corpora. The median and not a high percentile, because the
#: corpora really do contain homologs -- megasim alone holds 814 protein G B1
#: (1PGA) variants -- and a p99 computed over those puts the cut above 100%,
#: which excludes nothing. The median is unmoved by a few hundred relatives
#: among 30,000 chains.
HOMOLOGY_FLOOR, HOMOLOGY_OVER_MEDIAN = 0.40, 3.0

#: Below this length a local-alignment score says nothing: Chignolin is 10
#: residues, and 299 of 30,000 unrelated proteins match 4 or more of them by
#: chance. Short queries are tested for near-exact containment instead, which is
#: the only claim worth making about a 10-mer. Chignolin is the only query this
#: catches -- Trp-cage at 20 separates cleanly by alignment (best unrelated
#: chain 37.5%, under the 40% floor, and 11 of its 20 residues mismatched).
HOMOLOGY_MIN_QUERY_LEN, SHORT_QUERY_MAX_MISMATCH = 20, 1

_AA3 = {'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C', 'GLN': 'Q', 'GLU': 'E', 'GLY': 'G',
        'HIS': 'H', 'ILE': 'I', 'LEU': 'L', 'LYS': 'K', 'MET': 'M', 'PHE': 'F', 'PRO': 'P', 'SER': 'S',
        'THR': 'T', 'TRP': 'W', 'TYR': 'Y', 'VAL': 'V', 'HID': 'H', 'HIE': 'H', 'HIP': 'H', 'ASH': 'D',
        'GLH': 'E', 'LYN': 'K', 'CYX': 'C', 'NLE': 'L', 'MSE': 'M'}


def sequence_of(path: str) -> str:
    """One-letter sequence from a PDB's CA records, first model only."""
    out, seen = [], set()
    try:
        with open(path, "r", errors="replace") as fh:
            for ln in fh:
                if ln.startswith(("ATOM", "HETATM")) and ln[12:16].strip() == "CA":
                    key = (ln[21], ln[22:27])
                    if key not in seen:
                        seen.add(key)
                        out.append(_AA3.get(ln[17:20].strip().upper(), "X"))
                elif ln.startswith("ENDMDL"):
                    break
    except OSError:
        return ""
    return "".join(out)


def local_align(query: str, subject: str, match: int = 2, mismatch: int = -1, gap: int = -2) -> float:
    """Smith-Waterman score as a fraction of the query's self-score.

    Gapped rather than a sliding window because NuG1 and NuG2 differ from the
    wild type by a *lengthened* first hairpin; an ungapped comparison scores a
    relative with an indel far below what it is.
    """
    if not subject or not query:
        return 0.0
    q = np.frombuffer(query.encode(), dtype=np.uint8)
    s = np.frombuffer(subject.encode(), dtype=np.uint8)
    prev, best, ramp = np.zeros(len(q) + 1, dtype=np.int32), 0, np.arange(len(q)) * (-gap)
    for c in s:
        cur = np.zeros_like(prev)
        cur[1:] = np.maximum(prev[:-1] + np.where(q == c, match, mismatch), prev[1:] + gap)
        # the left term under a linear gap penalty is a running maximum
        run = np.maximum.accumulate(cur[1:] + ramp) - ramp
        np.maximum(cur[1:], np.roll(run, 1) + gap, out=cur[1:])
        np.maximum(cur, 0, out=cur)
        best = max(best, int(cur.max()))
        prev = cur
    return best / (match * len(query))


def best_containment(query: str, subject: str) -> int:
    """Fewest mismatches over all ungapped placements of ``query`` in ``subject``.

    The test for a query too short to align meaningfully.
    """
    if len(subject) < len(query):
        return len(query)
    q = np.frombuffer(query.encode(), dtype=np.uint8)
    s = np.frombuffer(subject.encode(), dtype=np.uint8)
    return min(int((s[i:i + len(q)] != q).sum()) for i in range(len(s) - len(q) + 1))


def _score_chain(job):
    name, corpus, path = job
    seq = sequence_of(path)
    scores = []
    for q in FAST_FOLDERS.values():
        if len(q) >= HOMOLOGY_MIN_QUERY_LEN:
            scores.append(local_align(q, seq))
        else:
            miss = best_containment(q, seq)
            # map "mismatches" onto the same 0-1 axis so one column type is used
            scores.append(1.0 - miss / len(q))
    return name, corpus, len(seq), scores


def homologs_of_eval_systems(corpora: dict, workers: int) -> tuple[dict, dict]:
    """Chains too close to a zero-shot evaluation protein to train on.

    Returns ``({canonical_name: reason}, report)``.
    """
    jobs = []
    for corpus, (prepared, _, _) in corpora.items():
        if not (prepared / "manifest.json").exists():
            continue
        m = json.loads((prepared / "manifest.json").read_text(encoding="utf-8"))
        jobs += [(c["name"], corpus, c["topology"]) for c in m["chains"]]
    print(f"[homology] aligning {len(jobs)} chains against {len(FAST_FOLDERS)} evaluation proteins")
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(_score_chain, jobs, chunksize=16))

    scores = np.array([r[3] for r in rows], dtype=np.float64)
    forbidden, detail = {}, {}
    for j, (qname, query) in enumerate(FAST_FOLDERS.items()):
        col = scores[:, j]
        med = float(np.median(col))
        short = len(query) < HOMOLOGY_MIN_QUERY_LEN
        cut = (1.0 - SHORT_QUERY_MAX_MISMATCH / len(query)) if short \
            else max(HOMOLOGY_FLOOR, HOMOLOGY_OVER_MEDIAN * med)
        idx = np.where(col >= cut)[0]
        hit = sorted(((float(col[i]), rows[i][0], rows[i][1], rows[i][2]) for i in idx), reverse=True)
        runner_up = float(np.sort(col)[-(len(hit) + 1)]) if len(col) > len(hit) else 0.0
        by_corpus: dict[str, int] = {}
        for _sc, _n, c, _ln in hit:
            by_corpus[c] = by_corpus.get(c, 0) + 1
        detail[qname] = {
            "test": "containment" if short else "smith-waterman",
            "query_len": len(query), "cut": round(cut, 3), "median": round(med, 3),
            "best_below_cut": round(runner_up, 3), "n_excluded": len(hit),
            # which corpora hold relatives at all -- a corpus absent here was
            # safe to train a model on and score this protein zero-shot
            "n_excluded_by_corpus": dict(sorted(by_corpus.items())),
            "excluded": [{"name": n, "corpus": c, "n_residues": ln, "score": round(sc, 3)}
                         for sc, n, c, ln in hit[:40]],
        }
        for sc, n, c, ln in hit:
            forbidden[canon(n)] = f"homolog of {qname} ({sc * 100:.0f}%)"
        top = ", ".join(f"{n} {sc * 100:.0f}%" for sc, n, _, _ in hit[:3]) or "none"
        more = f" (+{len(hit) - 3} more)" if len(hit) > 3 else ""
        print(f"[homology] {qname:18s} {detail[qname]['test']:14s} cut {cut * 100:3.0f}%  median {med * 100:3.0f}%"
              f"  next below {runner_up * 100:4.1f}%  ->  {len(hit):4d}: {top}{more}")
    return forbidden, detail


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
    p.add_argument("--no-homology", action="store_true",
                   help="skip the sequence check against the zero-shot evaluation proteins")
    p.add_argument("--homology-workers", type=int, default=32)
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

    # Name matching cannot see a protein that a corpus spells with its own PDB
    # or CATH id, which is how a GB1 domain ended up in the training set while
    # NuG2 was being scored zero-shot.
    homology: dict = {"skipped": True}
    if not args.no_homology:
        forbidden, homology = homologs_of_eval_systems(corpora, args.homology_workers)
        for cid, reason in forbidden.items():
            never_train.setdefault(cid, reason)

    report: dict = {"rule": "held out, benchmarked or sealed anywhere -> never trained anywhere",
                    "never_train_canonical": len(never_train),
                    "eval_homology": homology, "corpora": {}}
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

        val_held = [n for n in resolve(val_names) if canon(n) not in sealed]
        train_all = resolve(train_names)
        dropped = {n: never_train[canon(n)] for n in train_all if canon(n) in never_train}
        train = [n for n in train_all if canon(n) not in never_train]
        # A system pulled out of training because it overlaps a protein held
        # out somewhere is still good MD data, and it is already never-trained,
        # so it is validated here rather than thrown away. mdCATH's sealed
        # test_60 is the one exception: scoring it in the training loop would
        # unseal it, which is the only thing sealing it was for.
        held = set(val_held)
        moved = sorted(n for n in dropped if canon(n) not in sealed and n not in held)
        val = val_held + moved
        (out / f"{name}_train.txt").write_text(
            f"# {name} production training systems. Built by examples/build_prod_split.py.\n"
            f"# Rule: a protein held out, benchmarked or sealed in any corpus is never trained on here.\n"
            + "\n".join(train) + "\n", encoding="utf-8")
        lines = [f"# {name} production validation systems. Built by examples/build_prod_split.py.",
                 f"# {len(val_held)} from this corpus's own held-out split."] + val_held
        if moved:
            lines += [
                "#",
                f"# {len(moved)} more below, moved here out of the TRAINING list. Each overlaps a protein",
                "# held out elsewhere -- a homolog of a Lindorff-Larsen fast folder, or a system in another",
                f"# corpus's validation set. report.json -> corpora.{name}.moved_to_val gives the reason",
                "# per name. They are NOT a random sample of this corpus and in megasim they dominate it,",
                "# so a val loss over this file is not a corpus-wide number: docs/prod_protocol.md.",
            ] + moved
        (out / f"{name}_val.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        # The fast-folder relatives again, alone, so the training loop can score
        # them as their own line next to the pooled validation loss. They are
        # ~10% of the pooled draws and are mutants of two proteins, so the
        # pooled number on its own cannot be read -- see docs/prod_protocol.md.
        relatives = [n for n in moved if dropped[n].startswith("homolog of")]
        (out / f"{name}_val_relatives.txt").write_text(
            f"# {name} validation systems that are relatives of a Lindorff-Larsen fast folder.\n"
            f"# A SUBSET of {name}_val.txt, not a separate split: listed again here so the training\n"
            "# loop can report their loss apart from the rest. Built by examples/build_prod_split.py.\n"
            + ("\n".join(relatives) + "\n" if relatives else ""), encoding="utf-8")
        report["corpora"][name] = {
            "n_in_manifest": len(present), "n_train": len(train), "n_val": len(val),
            "n_val_held_out": len(val_held), "n_val_moved_from_train": len(moved),
            "n_dropped_from_train": len(dropped),
            "dropped_reasons": {r: sum(1 for v in dropped.values() if v == r) for r in sorted(set(dropped.values()))},
            "moved_to_val": {n: dropped[n] for n in moved},
            "n_split_names_not_in_manifest": len(set(train_names) | set(val_names))
                                             - len({canon(n) for n in train_all + val}),
        }
        print(f"{name:16s} {len(train):6d} train / {len(val):4d} val ({len(val_held)} held out "
              f"+ {len(moved)} moved out of train: {report['corpora'][name]['dropped_reasons']})")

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
