# Production run: every corpus at once, with temperature as an input

Written **before the run**. The design, split, endpoints and predictions below
are fixed. A later change goes in a dated amendment with its reason, not an
in-place edit.

**Status (2026-12-15): prepared and smoke-tested, not launched.** Nothing has
trained on this mixture yet.

## Question

Both transferable models so far trained on one corpus at 300 K and came out
*cold*. Zero-shot on the fast folders, the MSR_cath2 model reached about half
MD's RMSF amplitude (scale 0.62 on BBA, 0.53 on NuG2) and crossed between
basins far more slowly than the specialists; the ATLAS model reached MD's
amplitude on BBA but kept the same excess memory and unfolded Chignolin
([`msr_cath2_protocol.md`](msr_cath2_protocol.md),
[`atlas_protocol.md`](atlas_protocol.md)). Both were blamed on the same two
gaps: the model was trained at 300 K with **no way to know the temperature**,
and its training data contained **no folding transitions**.

This run closes both gaps and asks whether that is enough.

## Data

Every all-atom MD corpus on this machine that is not an evaluation set. Counts
are after the length cap and the split below, so they are the training mixture
itself, not the raw releases.

| corpus | systems | runs | frames | simulated | step | lag band | T (K) | force field |
|---|---|---|---|---|---|---|---|---|
| mdCATH | 4,581 | 114,525 | 53.2 M | 53.2 ms | 1 ns | 1–100 ns | 320–450 | charmm22star |
| MSR_cath2 | 989 | 38,926 | 3.93 M | 39.3 ms | 10 ns | 10–250 ns | 300 | amber ff99sb-ildn |
| ATLAS | 931 | 2,793 | 1.40 M | 0.28 ms | 0.2 ns | 0.2–20 ns | 300 | CHARMM36m |
| megasim WT | 277 | 1,923 | 0.19 M | 1.9 ms | 10 ns | 10–250 ns | 295 | amber ff99sb-disp / ff14sb |
| megasim mutants | 12,392 | 12,392 | 1.11 M | 11.1 ms | 10 ns | 10–250 ns | 295 | amber ff99sb-disp |
| ONE_cath1 | 38 | 948 | 0.39 M | 3.95 ms | 10 ns | 10–1000 ns | 300 | amber ff99sb-ildn |
| **total** | **19,208** | **171,507** | **60.2 M** | **~110 ms** | | **0.2–1000 ns** | **295–450** | four |

Against the two earlier runs this is about 17× the frames of ATLAS and
MSR_cath2 combined, four force fields instead of one, and a temperature range
instead of a single value.

**Deliberately excluded.** The DESRES fast folders (`dataset/folding_traj`,
`Research/FoldingTraj`) are the zero-shot evaluation systems; training on them
would invalidate every comparison this project has made. Chignolin, BBA and
NuG2 are the three scored so far, but **all twelve** of the Lindorff-Larsen
2011 set are held out, so that scoring the other nine later does not mean
retraining. The ATLAS 82-chain test split and mdCATH's sealed `test_60` are
likewise untouched.

Excluding the *directory* is not the same as excluding the *protein*. Seven of
the twelve have relatives somewhere in these corpora, and for five of those the
relatives were in the training lists — see "Homologs of the evaluation systems"
below. The 1,100 BioEmu octapeptides are
available and are **not** included: 8-residue peptides are far below the size
range the evaluations use, and the Chignolin result suggests very small
systems behave differently enough to deserve their own decision.

**Preparation.** `prepare_bioemu.py` (any BioEmu-layout release),
`prepare_atlas.py --resume`, `prepare_mdcath.py`. mdCATH is **indexed, not
converted**: its runs are read lazily from the original HDF5, because
converting 62.6 M frames of all-atom coordinates would cost roughly 900 GB and
this filesystem has about 2 TB free. What is written is a heavy-atom topology
per domain plus an index, 500 MB in all. The heavy-atom selection of the PDB
blob stored in each file matches the coordinate array's non-hydrogen columns
exactly; this is checked per domain and the domain is dropped if it disagrees
(0 of 5,398 disagreed).

Two data facts worth recording:

* **The megasim mutants write time stamps in nanoseconds** where every other
  BioEmu release uses picoseconds, though all of them declare
  `save_traj_ns: 10`. The gap check now reads the unit off the file. Compared
  against a fixed 10,000 ps it would have rejected all 21,458 mutants as
  irregular.
* **On mdCATH, temperature moves the step size more than lag does.** Pooled
  superposed heavy-atom RMS displacement over 300 sampled domains: 2.33 Å at
  320 K / 1 ns rising to 4.80 Å at 100 ns, against 7.45 Å at 450 K / 1 ns
  rising to 14.12 Å. That is the signal the temperature head exists to fit,
  and it is why `sigma_data` cannot be inherited from the 300 K configs.

## Split

The corpora overlap: 173 CATH domains are in both mdCATH and MSR_cath2, 42 in
both mdCATH and ONE_cath1, 16 in both MSR_cath2 and ONE_cath1, and every
megasim mutant shares a wild-type family with thousands of others. Splitting
each corpus alone would put a domain in one corpus's training set and another's
validation set.

`examples/build_prod_split.py` resolves it once, globally, from the frozen
per-corpus splits `mol_ensemble_gen/splits` publishes, under one rule:

> a protein that is held out, benchmarked or sealed in **any** corpus is never
> trained on in **any** corpus.

Names are reconciled through a canonical id, so `cath2_1a6sA00`,
`cath1_1a6sA00` and `1a6sA00` are recognised as one domain. mdCATH's sealed
`test_60` is excluded from training *and* from validation, since scoring it in
the training loop would unseal it.

A system this rule pulls out of a training list is **moved into that corpus's
validation list**, not discarded. It is good MD data the model is now
guaranteed never to have seen, which is what validation wants; and for the
fast-folder relatives it is the only validation signal anywhere near the
zero-shot targets. The sealed 60 are the one exception, for the reason above.

| corpus | train | val | — held out | — moved out of train |
|---|---|---|---|---|
| mdCATH | 4,832 | 506 | 496 | 10 (6 in MSR_cath2's val, 4 fast-folder relatives) |
| MSR_cath2 | 989 | 50 | 49 | 1 (in ONE_cath1's heldout) |
| ATLAS | 931 | 43 | 40 | 3 (villin ×2, ribosomal L9) |
| megasim WT | 277 | 52 | 40 | 12 (NTL9, BBL) |
| megasim mutants | 12,392 | 339 | 50 | 289 (NTL9, BBL) |
| ONE_cath1 | 38 | 11 | 11 | 0 |

Verified independently of the script that built it: **0** canonical ids appear
in any corpus's training list and any corpus's validation list, 0 of the sealed
60 appear in either, and all 309 moved ids appear in a validation list and in
no training list. (The table is before the 300-residue cap, which further
removes 24 mdCATH validation domains at load; the model sees 472.)

**The validation loss is not a corpus-wide number, and must not be read as
one.** The 315 moved systems are not a random sample: 308 of them are
fast-folder relatives, and 289 of those are megasim point mutants of two
proteins. Under the mixture weights that makes **9.9% of validation draws a
fast-folder relative**, and within megasim mutants 85% — that corpus's
validation loss now measures NTL9 and BBL mutants, not mutant diversity. So:

* so the training loop scores them **twice**: the pooled `loss` as before, and
  `relatives/loss` over the 308 fast-folder relatives alone, every
  `val_every`. If the two curves track each other the pooling is harmless; if
  they separate, the pooled number is being dragged and only the first is
  comparable to anything. (`extra_val_lists:` in the config, one list per
  corpus, written by the same script; the names are a subset of `val_list`,
  not a seventh dataset.)
* each `*_val.txt` also keeps the moved systems in a separate labelled block,
  and `report.json → corpora.<name>.moved_to_val` lists every one with its
  reason, so the block can be dropped outright if that turns out to be better;
* comparing this run's validation loss against the ATLAS or MSR_cath2 runs'
  was already meaningless (different data, different conditioning), and this
  makes it more so;
* checkpoint selection should not be driven by the pooled number. Checkpoints
  are written every 10k steps and all are kept, so nothing selects
  automatically — but a human reading the curve to pick one would be choosing
  partly on near-eval data, which is a weak form of leakage into the
  zero-shot claim for NTL9, BBL and villin.

### Homologs of the evaluation systems

Name matching cannot catch the case that matters. The fast folders live in
their own directory and can never collide by name, but several of them are
domains or variants of proteins that are everywhere: **NuG2** is an engineered
protein G B1 variant, **NTL9** is the N-terminal 39 residues of ribosomal
protein L9, **BBL** is a subunit-binding domain of E. coli 2-oxoglutarate
dehydrogenase, and the **WW domain** is Pin1's.

So every chain of every corpus — 29,800, not just the ones in the split — is
locally aligned (Smith-Waterman, linear gap) against **all twelve** fast
folders of Lindorff-Larsen et al. 2011, plus wild-type GB1 as the scaffold NuG2
was built from. All twelve, not only the three scored today, so that scoring
the rest later does not mean retraining.

Sequences are the local DESRES topology where one exists (that is the construct
actually simulated) and otherwise the RCSB entry the paper cites. Two of those
needed care: **2F21 is full-length Pin1**, so the query is its residues 6–45,
the WW domain itself — normalising a 35-residue domain hit against a
163-residue query would push it to ~21% and hide it; and **2HBA is ribosomal
protein L9**, so the query is its N-terminal 39, which is NTL9.

| query | len | median | cut | excluded | best left in training |
|---|---|---|---|---|---|
| Chignolin | 10 | — | containment, ≤1 mismatch | 0 | 3 mismatches (chance) |
| Trp-cage | 20 | 10% | 40% | 0 | 37.5% |
| BBA | 28 | 11% | 40% | 0 | 28.6% |
| Villin | 35 | 9% | 40% | **402** | 22.9% |
| NTL9 | 39 | 8% | 40% | **250** | 16.7% |
| WW domain (Pin1) | 40 | 6% | 40% | **242** | 16.2% |
| BBL | 47 | 6% | 40% | **54** | 17.0% |
| Homeodomain | 52 | 6% | 40% | **1** | 13.5% |
| Protein B | 53 | 6% | 40% | 0 | 30.2% |
| NuG2 | 56 | 5% | 40% | **814** | 13.4% |
| GB1 wild type | 56 | 5% | 40% | **814** | 11.6% |
| α3D | 73 | 4% | 40% | 0 | 11.0% |
| λ-repressor | 80 | 4% | 40% | **1** | 10.0% |

1,764 distinct chains are excluded, **308 of which were in the training lists**
— 1.6% of it. All 308 are now validation systems instead. (307 of them were
found by widening the check to all twelve; the 308th is `1em7A00`, the GB1
domain the NuG2 check caught one commit earlier.) What was actually being
trained on:

* **mdCATH `2hbaA00` and ATLAS `2hba_A` are ribosomal protein L9 itself**,
  100% to the NTL9 query, both in training. megasim adds 238 mutants of
  `2HBB` (an L9 variant) and 10 wild-type views, also in training.
* **megasim `2WXC` is BBL itself** — the protein, not a relative — at 94%,
  with 51 of its mutants, all in training. mdCATH `1balA00` is a second copy
  at 93%.
* **ATLAS holds two villin headpieces** at 87%, in training.
* **mdCATH `3kz3A00` is a λ-repressor** at 96%, in training.
* NuG2/GB1 (814) and the WW domain (242) were already outside the training
  lists, the first fixed in the previous commit and the second by where the
  frozen megasim split happened to fall. Both are now excluded explicitly.

Chignolin, Trp-cage, BBA, Protein B and α3D are clean, and were never at risk:
the first three are designed miniproteins and the last two separate by a wide
margin. A 10-residue query cannot be tested by alignment at all — 299 of the
29,800 chains reach 40% of Chignolin's self-score by chance, which is four
matched residues — so it uses near-exact containment, and the closest any
corpus comes is three mismatches.

The threshold is `max(40%, 3 × median)` and uses the **median**, not a high
percentile: the corpora really do contain hundreds of homologs, so a p99-based
cut lands above 100% and excludes nothing. **The cut sits in an empty region
for every query.** The narrowest gap between the lowest excluded chain and the
highest kept one is NuG2's, 50.0% against 18.8%; the others are wider still
(λ-repressor 95.6% against 10.0%). Nothing is near the boundary, in either
direction.

Where the relatives live, over all 29,800 chains:

| corpus | relatives of any of the 12 |
|---|---|
| megasim mutants | 1,702 |
| megasim WT | 54 |
| mdCATH | 5 |
| ATLAS | 3 |
| **MSR_cath2** | **0** |
| **ONE_cath1** | **0** |

This settles a question about work already published. **MSR_cath2 contains no
relative of any of the twelve**, so the MSR_cath2 model's zero-shot results are
clean for all of them. **ATLAS contains villin and ribosomal protein L9**, so
the ATLAS model's published Chignolin, BBA and NuG2 results stand — ATLAS has
nothing resembling those three — but villin and NTL9 would *not* be zero-shot
for that model, and the ATLAS protocol now says so.

Verified independently of the script that built the lists: re-reading the
written train lists and re-aligning all 19,459 systems from scratch gives
**0 above threshold** on all thirteen queries.

**One leakage axis is still not checked.** Whether an ATLAS chain is the same
protein as a CATH domain under a different name is a different question — it is
all-against-all across ~8,000 systems rather than four queries against each —
and has not been run. It is recorded here as an open risk rather than assumed
away. It does not affect the zero-shot evaluations, which the check above
covers; it affects whether the held-out validation sets are truly held out.

## Model and recipe

`examples/train_prod.yaml`. The recipe is the validated one — `flow_full`
(velocity weighting, `t = sigmoid(N(0,1))`, bond weight 0.05), displacement
target, 2-frame history spaced by the lag, batch 64 at lr 1e-4 on 4 GPUs. What
differs:

* **`temperature_conditioning: true`**, reference 300 K, scale 100 K. This is
  the point of the run. It also means the checkpoint is **not comparable** to
  the ATLAS or MSR_cath2 models: it is a different model family, and the
  earlier zero-shot numbers are a baseline, not a paired arm.
* **`sigma_data: 5.2`**, measured rather than guessed: the weight-weighted RMS
  of each corpus's displacement over the band it is trained on
  (`examples/mixture_report.py`). The single-corpus configs used 2.5–2.8, far
  below what hot mdCATH replicas move.
* **`lag_ref_ps: 10000`**, near the geometric mean of a band that now spans
  0.2 ns to 1000 ns — a factor of 5,000, against 100 for ATLAS.
* **`learned_topology_conditioning: true`** for every corpus. No ESMFold2 trunk
  cache exists for ATLAS or megasim, and the 314 GB mdCATH cache is keyed to a
  different atom order. One conditioning path for all, which is the weaker one.
* **Per-corpus lag bands and mixture weights.** Each corpus declares the lag
  band in frames its frame interval supports, and a weight: the share of
  training windows it should supply. Weights are
  mdCATH 0.35, MSR_cath2 0.25, ATLAS 0.20, megasim WT 0.10, mutants 0.07,
  ONE_cath1 0.03. They are a judgement, not a measurement, and are the first
  thing to tune if the run disappoints. Without them the mixture would be
  decided by how each release happened to be chunked: MSR_cath2's 38,926 runs
  would take 10× ATLAS's share for no scientific reason. The weight is spread
  evenly over a corpus's runs, and runs too short for their band are dropped
  *after* that, so the realized shares drift from the configured ones by up to
  0.4 points (ONE_cath1 0.026 against 0.030, mdCATH 0.342 against 0.350). The
  run prints both at startup; the realized column is the one to quote.

Three engineering changes were needed to make the mixture trainable at all,
and one bug had to be fixed:

* **Systems are built lazily and cached by path.** A `SystemConditioning` is
  ~4 MB and ~70 ms to build, and the mixture has ~19,500 distinct systems:
  eagerly that is ~49 GB and ~25 minutes per rank before the first step.
  Measured after the change: **3.5 GB and 123 s** to build all ~172,000 sources
  (38 s with the page cache warm).
* **Batches are grouped onto a few systems** (`group_size: 8`), so 64 windows
  touch 8 systems rather than 64.
* **`GroupedBatchSampler` keeps the grouping through shuffling.** The grouping
  lives in the *index*, and the loader shuffled indices, which destroyed it; a
  batch sampler now permutes whole groups instead of items and shards by group
  across ranks. Measured on the real mixture, 40 batches of 64 at the data
  path alone:

  | | ms/batch | distinct systems/batch | system-cache hits |
  |---|---|---|---|
  | ungrouped | 3,317 | 63.9 | 29 / 2,560 (1.1%) |
  | `group_size: 8` | **667** | 8.0 | 2,242 / 2,560 (87.6%) |

  **5.0× on the data path.** Without the sampler the grouping buys nothing: the
  ungrouped row is what the mixture would have trained at.

* **The log-uniform lag draw could leave its own band** (fixed here). The upper
  limit is widened to `hi + 0.999` so rounding gives `hi` a full share, but
  that lets the draw round to `hi + 1` — **0.67% of draws**, measured. A
  trajectory of exactly `span(hi) + 1` frames then has no legal start and the
  window draw raises `ValueError: high <= 0`. **856 of the mixture's 166,897
  kept trajectories (0.51%)** sit on that boundary, so the run would have
  crashed within minutes; the benchmark above hit it inside 40 batches. The
  draw is now clamped to the band. This was latent in the single-corpus runs,
  where the band was in effect `[lo, hi + 1]` rather than `[lo, hi]`.

### Measured before launch

On one idle H100 (93 GiB), production config, 2026-12-15:

* **Throughput.** 80 steps at batch 16 — the per-rank batch of the 4-GPU
  launch — in 26.2 s, **3.05 steps/s**. If 4 ranks hold that, 200k steps is
  about 18 h; allreduce on 132 M parameters and validation will add to it, so
  treat **~20–28 h** as the planning figure. It has not been measured on 4
  GPUs, because four were in use by another job.
* **Memory, worst case.** Grouped batching means a batch is a handful of
  systems, so the worst case is a batch entirely of the largest trainable
  system (mdCATH `3t5vA00`, 299 residues / 2,478 heavy atoms). At batch 16
  that peaks at **59.3 GiB allocated**. At batch 64 it does not fit at all:
  a single-GPU run of `train_prod.yaml` OOMs before step 1. **The config is
  for 4 GPUs; do not run it on one.**
* **Fragmentation.** Batch shapes swing from ~340 to ~2,478 atoms between
  steps, which strands memory in the caching allocator: cycling those shapes
  for 40 steps reserved 67.1 GiB against 59.3 allocated, **7.7 GiB stranded**.
  With `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` that falls to
  **0.4 GiB** for the same peak. The launch command sets it.
* **Host memory.** mdCATH is read from 5,398 open HDF5 handles, one per
  domain, cached per process. Measured at 0.4 MB per open-and-read handle, so
  4 ranks × 4 workers converge on about **29 GB** of the machine's 1.5 TB.
* **DDP.** A 2-rank `torchrun` smoke completes 12 steps and a validation pass,
  so the batch sampler shards without the rank mismatch that would hang
  collectives. 4-rank has not been run.

## Endpoints

On the held-out systems of every corpus, and on the fast folders zero-shot:

* val loss against train loss (the ATLAS definition: mean of 40 batch-loss
  lines in the 2k steps before each check, against EMA val loss), and beside it
  `relatives/loss` over the fast-folder relatives alone — the pooled number is
  9.9% those, and they are mutants of two proteins (see Split);
* per-residue CA RMSF Pearson r and scale against MD, with the MD
  self-agreement baseline, via `eval_atlas.py`;
* **temperature response**: RMSF scale at 450 K divided by RMSF scale at 320 K
  on held-out mdCATH domains, against MD's own ratio — the new endpoint, and
  the one the run exists for;
* lag response over 0.2–1000 ns; bond RMS; guided closest contact; drift;
* zero-shot 1 µs rollouts on Chignolin, BBA and NuG2 **at their real
  temperatures** (340, 325, 350 K), scored exactly as in
  `msr_cath2_protocol.md` so the three models line up.

## Predictions

To be scored after the run. Baselines in brackets are the MSR_cath2 and ATLAS
zero-shot numbers.

1. **Chemistry.** Bond RMS ≤ 0.25 Å on the validation set and on all three fast
   folders [0.17/0.16/0.17 and 0.14/0.15/0.11].
2. **Transfer holds.** Held-out RMSF Pearson r ≥ 0.85 median on the mdCATH and
   MSR_cath2 validation domains [MSR_cath2 run: 0.898, MD self 0.933].
3. **Temperature is used.** On held-out mdCATH domains the model's RMSF scale
   at 450 K is at least 1.5× its scale at 320 K. A model ignoring the input
   gives 1.0; MD's own displacement ratio is about 3.
4. **The cold-dynamics defect shrinks.** Zero-shot RMSF scale against MD is
   ≥ 0.80 on BBA and NuG2 [MSR_cath2 0.62 and 0.53; ATLAS 1.01 and 0.65].
5. **Memory improves.** The 10 ns lag-1 RMSD autocorrelation excess over paired
   MD is smaller than both earlier models' on at least 2 of 3 fast folders
   [MSR_cath2 +0.38/+0.28/+0.20; ATLAS +0.26/+0.25/+0.24].
6. **Folding appears.** At least one fast folder shows a basin crossing in the
   1 µs zero-shot rollouts [MSR_cath2: none on BBA or NuG2].
7. **No size regression.** Chignolin's median CA-RMSD is within 1.0 Å of the
   paired MD median [MSR_cath2 1.70 vs 0.99; ATLAS 3.70 vs 0.99].
8. **Scale pays.** The 100k checkpoint beats the 50k one on held-out RMSF r by
   a resolved margin, or the run is longer than it needs to be [on ATLAS,
   50k matched 100k on every endpoint].

Predictions 3 and 4 are the ones the run is for. 6 is the most uncertain: the
folding transitions come from megasim, whose proteins are 37–72 residues, and
nothing guarantees that transfers to the fast folders.

## Launch

```
python examples/build_prod_split.py --out data/splits_prod
python examples/mixture_report.py --config examples/train_prod.yaml --splits data/splits_prod --check
CUDA_VISIBLE_DEVICES=3 python -m md_operator.cli train \
    examples/train_prod_smoke.yaml --from-scratch        # ~2 min, one GPU
CUDA_VISIBLE_DEVICES=0,1,2,3 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    torchrun --standalone --nproc-per-node 4 -m md_operator.cli train \
    examples/train_prod.yaml --from-scratch
```

`expandable_segments` is not optional here — see the fragmentation measurement
above. `train_prod.yaml` needs four GPUs; its batch does not fit on one.

Rank 0 logs to wandb (project `md-operator`, run
`prod-mixture-6corpora-temperature`). `--no-wandb` turns it off;
`WANDB_MODE=offline` keeps it on disk under `runs/prod/wandb/` for a later
`wandb sync`. **Watch `val/loss` and `val/relatives/loss` together** — see
Split for why the pooled number alone cannot be read.

The GPUs on this machine are shared and the run needs four of them for roughly
a day, so it is started by `runs/prod_launch/wait_and_launch.sh`, which polls
until four GPUs have *no compute process on them* and only then launches.
Memory is not the test: a card at 1.4 GB and 0% can still be another user's.

200k steps × 64 windows = 12.8 M windows, about 0.2 passes over the mixture's
start points. Checkpoints every 10k, so a shorter run can be scored if 200k
proves unnecessary. The GPUs on this machine are shared; the run needs four of
them for roughly a day and should be scheduled accordingly.
