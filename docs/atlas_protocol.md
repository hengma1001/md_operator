# ATLAS: a transferable operator, flow-matching recipe

Written and committed **before the run**. The design, endpoints and predictions
below are fixed. A later change goes in a dated amendment with its reason, not
an in-place edit.

## Question

Every model so far learned one system (BBA, Chignolin, NuG2) and was scored on
held-out *time* of that system. Can the operator learn dynamics on ATLAS's
~1,000 proteins and carry them to **proteins it has never seen**?

[`scope_and_limits.md`](scope_and_limits.md) §3.3 calls cross-fold transfer
beyond the current state of the art, and
[`sampling_efficiency.md`](sampling_efficiency.md) §4 says the efficiency
argument only closes with transfer. So this is the experiment those two
documents point at. It is a first run, not an A/B: one recipe, one seed.

## Data

ATLAS v2 (`/nfs/.../dataset/atlas_md`): 1,238 chains, 3 × 100 ns each at 300 K,
CHARMM36m, one frame per 0.2 ns, heavy atoms only. All 1,238 directories are
complete (3 runs × 501 frames). Converted by `examples/prepare_atlas.py` to
per-run `.npy` files plus `data/atlas/manifest.json`.

| | |
|---|---|
| length cap | ≤ 300 residues: 974 of 1,238 chains (median length of all chains 172) |
| validation | 40 chains, all runs, by seeded permutation (`seed: 0`); list in `runs/atlas_flowfull/atlas_split.json` |
| training | 934 chains, 2,802 runs |
| test | the 82-chain ATLAS test split (`dataset/atlas/*.h5`), stored apart, not in `atlas_md`. **Not looked at** until a model is chosen on validation |

Why cap at 300: measured peak training memory at batch 16 on one rank is 4.1 GiB
at 60 residues, 16.7 at 150, 27.7 at 200 and 58.1 at 300. A long chain pads its
whole per-rank batch, and the cards are shared.

## Model and recipe

`examples/train_atlas_flow_full.yaml`.

* **From scratch.** The ESMFold2 warm-start checkpoint no longer exists.
* **Flow-matching recipe** (`flow_full`): velocity weighting,
  `t = sigmoid(N(0, 1))`. On BBA it gave 24% lower bond RMS than EDM and a
  folded fraction nearer MD's, at the cost of about 10 points of lag response
  ([`flow_ab_protocol.md`](flow_ab_protocol.md), Stage 2b).
* **Token conditioning from the in-package topology encoder.** No ESMFold2
  trunk cache exists for these chains. This is the weaker conditioning
  (README, Limitations).
* Lags 0.2–20 ns (1–100 frames, log-uniform), history of 2 frames spaced by the
  lag, displacement target.
* `sigma_data = 2.8 Å`, the manifest's pooled superposed heavy-atom RMS
  displacement over the lag band (974 chains ≤ 300 residues: 1.66 Å at
  0.2 ns, 2.23 at 1 ns, 2.99 at 5 ns, 3.80 at 20 ns), not BBA's 6 Å. These
  proteins are folded and move little.
* 100k steps, global batch 64 (16 per rank × 4 GPUs, DDP), lr 1e-4, warmup
  1k, cosine. Batch 64 / lr 1e-4 is the setting the large-batch pilot passed
  on 3 seeds ([`parallel.md`](parallel.md)).

## Endpoints, on the 40 validation chains

Scored by `examples/eval_atlas.py`, written while the model trains and fixed
before it is run on any checkpoint.

**Primary: per-chain CA RMSF Pearson r**, model against MD, median over chains
with a bootstrap over chains. MD RMSF is over the three 100 ns runs. The model's
is over 8 replicas × 100 steps at a 1 ns lag (100 ns), started from frame 0 of
each run. This is the standard ATLAS flexibility metric.

**Secondary:**

| metric | what it checks |
|---|---|
| lag fraction, 0.2 → 20 ns, `(model ratio − 1)/(MD ratio − 1)` | the dynamics transfer, not only the ensemble width |
| bond RMS, mean closest non-bonded heavy-atom contact | chemistry on unseen sequences |
| rollout drift: fraction of replicas whose CA-RMSD to the start exceeds 10 Å at 100 ns | stability; ATLAS chains stay folded in MD |
| fixed-noise validation error (`val_rmse_A@<k>sd`) vs the same on training chains | the transfer gap at the loss level |

Bootstrap intervals are over **chains**, since chains are the independent unit.

## Predictions

* **Training runs clean**: the step-0 gradient check passes, and validation
  loss on held-out chains falls throughout and stays within 10% of the training
  loss. Same-distribution proteins, no fold-level leakage control beyond the
  random split, so a small gap is expected.
* **RMSF Pearson r, median over chains: 0.5–0.75.** Above chance because local
  flexibility (termini, loops) is largely set by sequence position and
  packing, which the topology encoder can see. Below the published
  sequence-conditioned generators because there is no language-model or
  evolutionary conditioning.
* **Lag fraction 40–80%**, with a wide interval. MD's own displacement grows
  about 2.3× over the band (pooled), less than BBA's 2.9× over a 600× wider
  band, and flow_full was the weaker recipe on this axis on BBA.
* **Bond RMS ≤ 0.25 Å**, near flow_full's 0.17 Å on BBA at 40k steps.
* **Rollout drift ≤ 10% of replicas.** Folded globular proteins, short lag
  relative to their motions.

If RMSF Pearson comes out below 0.3, the model has not learned transferable
flexibility, and the next question is the conditioning, not the training
length.

## Launch

```
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=3,4,5,7 \
  torchrun --standalone --nproc-per-node 4 -m md_operator.cli train \
  examples/train_atlas_flow_full.yaml --from-scratch
```

Smoke tests before launch (2026-11-19), from scratch:

* 2 GPUs, batch 32, 200 steps: trains (loss 5.2 → 3.0; held-out validation
  tracks it). Without `expandable_segments` the allocator ran out of memory
  repeatedly and recovered each time by flushing its cache, down to 43 MB
  free. Varying chain lengths fragment it.
* 4 GPUs, batch 64, 300 steps, `expandable_segments`: no out-of-memory events.
  Peak 72 GB per card, including about 6 GB held by another user's idle
  processes. About 0.55 s per step, so about 15 h for 100k steps.
* `eval_atlas.py` on that 300-step checkpoint, 3 chains, short settings: runs
  end to end. MD lag ratio 0.2 → 20 ns is 2.28. The model is still noise
  (bond RMS 5.7 Å), as it should be at 300 steps.

Checkpoints every 10k steps. The 40 validation chains are scored at 50k and
at the end; the test split stays closed.
