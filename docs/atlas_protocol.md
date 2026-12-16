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

## Results (2026-11-20)

Training: 100k steps in 20 h on 4 GPUs (12:16 → 08:15), no failures, no
out-of-memory events. Evaluation: `examples/eval_atlas.py` with its defaults,
on the 40 validation chains, for the 50k checkpoint and the final one
(`runs/atlas_flowfull/eval_val_{50k,final}.json`). Intervals are 95% bootstraps
over chains. The test split is still closed.

| endpoint | prediction | 50k | final | verdict |
|---|---|---|---|---|
| validation loss vs training | falls throughout; within 10% | 6.9% above | 9.1% above | **held**, at the edge |
| CA RMSF Pearson r, median | 0.5–0.75 | 0.916 [0.847, 0.935] | 0.908 [0.861, 0.929] | **missed, high** |
| lag fraction 0.2 → 20 ns | 40–80% | 59% [52, 67] | 60% [53, 68] | held |
| bond RMS (MD 0.042 Å) | ≤ 0.25 Å | 0.124 Å | 0.121 Å [0.117, 0.127] | held |
| rollout drift > 10 Å | ≤ 10% of replicas | 4.1% [0.9, 8.1] | 5.6% [1.3, 11.3] | held (point); upper bound crosses 10% |

**Loss.** Validation loss fell at 44 of 49 checks; the five rises are each
≤ 0.0004. The gap to training loss widened steadily (3.4% at 10k, 6.9% at
50k, 9.1% at 100k) while validation error flattened (0.682 Å at 50k, 0.669 Å
at 100k). Training loss is a batch average and validation uses EMA weights, so
the gap is approximate. The second 50k steps fit the training chains and bought
nothing on held-out ones. The 50k and final checkpoints are indistinguishable
on every endpoint.

**RMSF came out well above the prediction, so it was checked against
baselines** (final checkpoint, scratch analysis, same 40 chains):

| per-chain Pearson r with MD RMSF, median | all residues | 10 residues trimmed from each end |
|---|---|---|
| model | 0.908 [0.861, 0.929] | 0.781 [0.761, 0.840] |
| packing baseline: −(CA neighbours within 10 Å in frame 0) | 0.577 [0.530, 0.615] | 0.565 [0.492, 0.607] |
| distance from the nearest terminus | 0.329 [0.243, 0.424] | — |
| MD run vs MD run (one 100 ns run against another) | 0.897 [0.868, 0.926] | 0.829 [0.779, 0.873] |
| model vs one MD run | 0.891 [0.828, 0.913] | — |

The model beats the packing baseline by about 0.3 with or without the termini,
so the result is not explained by floppy ends or by contact number. Against a
single MD run it scores 0.89, level with what a second independent MD run
scores (0.90): at this metric and this run length the model's flexibility
profile is about as good as another 100 ns of MD. Without the termini it falls
slightly short of MD self-agreement (0.78 vs 0.83). The prediction was
anchored on published sequence-only generators; the topology encoder plus the
real starting structure carries more than assumed.

The *magnitude* is off: the model's RMSF is 1.22× MD's per chain (median,
[1.13, 1.48]), 1.36× in the trimmed core. Correlation does not see this.
Worst chains: 1qnx_A (r 0.35), 2qud_A (0.40), 1lri_A (0.49).

**Close contacts, not covered by a prediction.** The closest non-bonded
heavy-atom contact in model samples averages 1.66 Å [1.62, 1.71] against MD's
2.39 Å; every one of the 40 chains is below 2.0 Å, where MD's minimum is
1.96 Å. Bonds are fine; non-bonded packing is not. This is the main defect,
and a clash or repulsion term is the obvious next change.

**Lag response** is 60% [53, 68] of MD's (model displacement grows 1.61× from
0.2 to 20 ns, MD 2.03× on these chains), inside the predicted band and
close to flow_full's figure on BBA.

Next, in this order: (1) a non-bonded repulsion term against the clash
defect; (2) a calibration check on RMSF magnitude; (3) only once a model is
chosen on validation, one scoring of the 82-chain test split.

## Amendment 1 (2026-11-20): the clash term, at sampling time

**Why not in the loss.** The obvious fix, `clash_weight` in the training loss,
was already tried on BBA and failed: the term fell 11× in training and moved
the sampled closest contact from 1.40 to 1.26 Å, i.e. not at all
([`training_scheme.md`](training_scheme.md) §8). It acts on the `x0`
prediction, a posterior mean, while clashes live in the sample. The same term
applied as **sampling-time guidance** (`md_operator.guidance.StericGuidance`)
took BBA from 1.26 to 2.26 Å with dynamics unchanged, at 6% cost and no
retraining. So the term is added there, to the existing final checkpoint.

**Two fixes it needed first** (both now tested):

1. *Disulfides.* ATLAS topologies have no CONECT records, so mdtraj gives no
   SG–SG bonds and every disulfide read as a 2.0 Å non-bonded clash: on 120
   training chains, 23% of MD frames had a "clash" below 2.2 Å, SG–SG being the
   commonest close pair. `from_mdtraj_topology` now bonds CYS SG pairs closer
   than 2.5 Å in the reference. The model never reads bonds, so the checkpoint
   is unchanged; the loss, the metrics and guidance are.
2. *Per-example exclusion.* `_clash_exclusion` built the excluded-pair mask
   from the first example's bonds and applied it to the whole batch, which is
   wrong for a batch of different proteins. It is now `[B, A, A]`, built per
   example and honouring `bond_mask`.

**Threshold.** With disulfides bonded, the per-frame closest non-bonded
heavy-atom contact in 120 training chains' MD (3,600 frames) has 0.1st/1st/5th
percentiles 2.31/2.35/2.40 Å, so the 2.3 Å threshold fires on 0.1% of real
frames. That is the calibration it had on BBA. Kept.

**Design.** `eval_atlas.py` on `final.pt`, 40 validation chains, settings as
before, run twice with the new code: unguided (rescore, since the contact
metric changed) and guided (`--guidance-strength 0.05 --guidance-steps 6
--guidance-min-dist 2.3`, BBA's settings). Guidance is on for every sample,
rollouts included.

**Predictions:**

* Closest contact, mean over chains: unguided stays ≈ 1.65 Å; guided rises to
  ≥ 2.1 Å (BBA reached 2.26 against a 2.3 threshold).
* Frames with a pair < 2.2 Å: unguided ≥ 90%, guided ≤ 25%.
* RMSF Pearson median within 0.03 of unguided; lag fraction within its CI;
  bond RMS no worse than +0.02 Å; drift no worse.
* RMSF magnitude ratio (model/MD) does not fall below 1.1. Guidance only moves
  atoms that collide, so it should not fix the 1.22× over-dispersion.

If the guided contact stays below 2.0 Å, the BBA settings are too weak for these
larger proteins, and the next step is a strength scan on training chains, not
validation ones.

### Amendment 1 results (2026-11-20)

`final.pt`, 40 validation chains, the new code, both runs at once on separate
GPUs (unguided 5.4 h, guided 6.3 h: guidance costs 17%). Files
`runs/atlas_flowfull/eval_val_final_{v2,guided}.json`. Differences are paired
by chain, 95% bootstrap over chains.

| | unguided | guided | paired difference | prediction | verdict |
|---|---|---|---|---|---|
| closest contact, mean over chains (MD 2.50 Å) | 1.69 Å [1.64, 1.74] | 2.28 Å [2.28, 2.28] | +0.60 [0.55, 0.64] | unguided ≈ 1.65, guided ≥ 2.1 | held |
| frames with a pair < 2.2 Å (MD 0%) | 95.9% | 0.0% | — | unguided ≥ 90%, guided ≤ 25% | held |
| chains below 2.0 Å | 39 of 40 | 0 of 40 | — | — | — |
| RMSF Pearson r, median | 0.908 [0.861, 0.929] | 0.908 [0.857, 0.931] | −0.001 [−0.002, 0.000] | within 0.03 | held |
| lag fraction | 59.6% [52.6, 68.2] | 59.5% [52.6, 68.2] | — | within CI | held |
| bond RMS (MD 0.042 Å) | 0.1215 Å | 0.1216 Å | +0.0002 | ≤ +0.02 | held |
| drift > 10 Å | 5.6% | 5.9% | +0.3 pt [0.0, 0.9] | no worse | held within noise (one replica) |
| RMSF magnitude, model/MD, median | 1.22 [1.13, 1.48] | 1.21 [1.14, 1.47] | — | stays ≥ 1.1 | held |

With disulfides bonded, the unguided numbers barely move from the first
scoring (contact 1.66 → 1.69 Å), so the clash defect was real, not a bonding
artifact. It is also worse than its mean suggests: 5% of unguided frames have a
pair closer than 0.96 Å.

Guidance removes it completely and changes nothing else measured. Every
dynamics and flexibility difference is below 0.002 in r and 0.3 points in
drift. One thing it does not do is produce MD-like packing. Guided contacts
pile up at the threshold (per-frame closest pair: 5th percentile 2.27 Å,
median 2.28 Å) where MD's median is 2.50 Å. Guidance pushes colliding atoms
to the wall and stops there. Contacts at exactly 2.3 Å are physical but tight;
an energy check (amber14, as on BBA) is the way to tell whether that matters.

**Status.** Guided sampling at these settings becomes the default for scoring
ATLAS checkpoints. The over-dispersed RMSF (1.2×) is now the main known defect.
The test split is still closed.

## Amendment 2 (2026-11-22): why is the model's RMSF 1.2× MD's?

**What the saved evaluation already shows** (final checkpoint, guided, 40
validation chains):

* The single-step kernel is not too wide: model/MD step size is 0.995
  [0.974, 1.006] at 0.2 ns and 0.871 [0.807, 0.922] at 20 ns.
* The RMSF excess is an additive offset of about +0.5 Å on every residue,
  roughly constant from MD RMSF 0.3 to 2 Å. Rigid residues come out 2× too
  mobile; the most flexible (MD > 2 Å) slightly too stiff (0.91×).
* Over the rollout the model wanders 1.19× [1.11, 1.38] further from its
  start than MD does (CA-RMSD to start, chain medians 4.0 vs 3.2 Å). Per
  chain this tracks the RMSF excess (r = 0.77).

Together: the step is the right size and the trajectory still ends up too
spread. That points at the rollout, not the kernel.

**Candidate causes and how they are separated** (`examples/diagnose_rmsf_excess.py`,
final checkpoint, unguided, 20 validation chains, 8 replicas; the same 90 ns
covered at 1, 2 and 5 ns lags, and at 1 ns with 96 instead of 32 ODE steps;
MD compared at exactly the model's times, from the same start frame):

| cause | predicts |
|---|---|
| per-step error accumulation (each step adds a little error that MD would undo) | the 90 ns ratio falls with fewer, longer steps (5 ns < 2 ns < 1 ns); ≈ 1 at 10 ns |
| slow drift per unit *time* (no restoring pull back to the native basin) | the ratio rises with time about equally at every lag |
| ODE solver bias | 96 vs 32 ODE steps changes the 90 ns ratio by more than 0.05 |
| pooling 8 replicas against 3 runs | per-trajectory ratio ≈ 1 while the pooled one is ≥ 1.15 |

**Prediction.** Accumulation over the rollout, not the kernel or the solver.
The ratio is within 0.1 of 1 at 10 ns and rises with time. The solver
changes it by less than 0.05. The per-trajectory ratio stays above 1.1, so
pooling is not the explanation. Whether it tracks step count or time is the
open part; leaning *time* (a one-chain smoke test, 2 replicas, rose from 1.02
to 1.41 over 90 ns even at 18 steps).

**Addendum before a follow-up run (2026-11-24).** The pooled ratio at 90 ns is
about 1.16 at every lag while the per-trajectory one falls from 1.24 to 1.09
with fewer steps. So fewer steps means less wandering within a replica but
more spread between replicas. Part of the pooled figure may be the 8-vs-3
trajectory count. The follow-up adds `pooled3_ratio`, 3 replicas (one per MD
start) pooled against MD's 3 runs, and the between-trajectory variance, for
the 1 ns and 5 ns configs. Prediction: `pooled3_ratio` sits below the 8-replica
pooled ratio by at least 0.03, and the model's between-trajectory variance
exceeds MD's at both lags.

### Amendment 2 results (2026-11-24)

20 validation chains, 8 replicas, final checkpoint, unguided. Medians over
chains, 95% bootstrap over chains. The follow-up reproduces the first run to
within 0.0002.

**Main run**, model/MD RMSF ratio:

| config | per-trajectory, 10 ns | per-trajectory, 90 ns | pooled (8 vs 3), 90 ns |
|---|---|---|---|
| 1 ns lag, 32 ODE steps | 0.95 [0.85, 1.04] | 1.24 [1.01, 1.42] | 1.16 [1.07, 1.50] |
| 2 ns lag | 0.87 | 1.19 | 1.15 |
| 5 ns lag | 0.92 | 1.09 | 1.16 |
| 1 ns lag, 96 ODE steps | 0.95 | 1.25 | 1.17 |

Paired at 90 ns, per-trajectory: 96 − 32 ODE steps +0.007 [0.002, 0.014];
2 ns − 1 ns lag −0.10 [−0.14, −0.06]; 5 ns − 1 ns −0.24 [−0.32, −0.17].
Growth from 10 to 90 ns: +0.30 [0.20, 0.42] at 1 ns, +0.15 [0.06, 0.23] at 5 ns.

**Follow-up**, matched trajectory counts:

| | 1 ns lag | 5 ns lag |
|---|---|---|
| pooled, 8 replicas vs 3 runs, 90 ns | 1.16 [1.07, 1.50] | 1.16 [0.96, 1.30] |
| pooled, 3 replicas vs 3 runs, 90 ns | 1.12 [1.01, 1.35] | 1.08 [0.90, 1.16] |
| paired, 3 − 8 replicas | −0.061 [−0.099, −0.022] | −0.079 [−0.110, −0.050] |
| between-trajectory variance, model − MD, median | +0.05 Å² (50% of chains above MD) | +0.14 Å² (75% above; mean CI spans 0) |
| RMSF Pearson r, 90 ns | 0.871 | 0.913 |

Paired, matched counts, 5 ns − 1 ns lag: −0.14 [−0.24, −0.06].

**Verdicts.**

* ODE solver: ruled out (+0.007, threshold 0.05). Held.
* Pooling: part of it. Matching 3 replicas to MD's 3 runs removes 0.06–0.08 of
  the excess. The per-trajectory ratio still stays above 1.1 at 1 ns, so
  pooling is not the whole story. Prediction (≥ 0.03) held.
* Accumulation over the rollout: confirmed. The excess starts near 1 at 10 ns
  and grows with time. Prediction held.
* Step count vs time: mostly step count, against my lean towards time.
  Covering 90 ns in 18 steps instead of 90 removes 60% of the
  per-trajectory excess. A smaller time-driven rise remains at 5 ns. Part of
  the 5 ns gain may be its kernel being 13% too narrow (Amendment 2 above),
  offsetting rather than fixing.
* Between-trajectory spread larger than MD's at both lags: not at 1 ns; at
  5 ns in 75% of chains, but with a mean interval that spans 0. Partly held.

**So the headline 1.21× decomposes into** about 0.06–0.08 of evaluation
artifact (8 replicas pooled against 3 runs) plus about 0.12 of real excess
from per-step error compounding along a 1 ns rollout. Rolling out at 5 ns
brings the matched ratio to 1.08 [0.90, 1.16], no longer distinguishable from
MD, and lifts RMSF Pearson from 0.87 to 0.91.

**Changes that follow.**

1. `eval_atlas.py` should pool replicas in sets matched to MD's run count
   (3 replicas per set, averaged over sets) so the ratio compares like with
   like.
2. For ensemble properties, roll out at the longest lag the kernel handles
   well (5 ns here), not 1 ns.
3. The compounding itself is a training question: the model sees only MD
   histories and never its own outputs. Training on self-generated histories
   (noise injection or short unrolled rollouts) targets it directly. Earlier
   unrolled-loss attempts (semigroup penalty) failed for a different reason,
   a short Euler proxy for the real sampler, which would need avoiding here.

## Amendment 3 (2026-12-01): RMSF pooled at MD's trajectory count

`eval_atlas.py` now groups replicas into sets of one per MD run (3 trajectories,
one from each start), pools each set as MD's three runs are pooled, and
averages the profiles over sets. `--replicas` defaults to 9 (3 sets); a count
that is not a multiple of the run count is an error. The RMSF scale
(mean model / mean MD per chain) is a reported endpoint with a bootstrap
interval. The old all-replica figure is kept as `*_pooled_all` for
continuity. This changes the measurement, not the model, so it applies to
every checkpoint scored from here on. The test split stays closed.

**Rescoring** `final.pt`, 40 validation chains, guidance as in Amendment 1,
9 replicas:

* 1 ns rollout (the protocol's endpoint, 100 steps). Predictions: RMSF scale
  median 1.10–1.17; the pooled-all scale reproduces ≈ 1.21 within 0.03;
  RMSF Pearson within 0.02 of 0.908.
* 5 ns rollout (`--rollout-lag 25 --rollout-steps 20`, the same 100 ns).
  Predictions: RMSF scale 1.00–1.12, Pearson ≥ 0.90.

### Amendment 3 results (2026-12-01)

`final.pt`, guided, 40 validation chains, 9 replicas (3 matched sets).
`runs/atlas_flowfull/eval_val_final_matched_{1ns,5ns}.json`.

| | 1 ns rollout (100 steps) | 5 ns rollout (20 steps) | paired, 5 ns − 1 ns |
|---|---|---|---|
| **RMSF scale, matched**, median | 1.22 [1.10, 1.41] | 1.11 [0.93, 1.27] | −0.12 [−0.17, −0.07] |
| RMSF scale, all replicas pooled (old method) | 1.27 | 1.17 | — |
| paired, matched − all pooled | −0.050 [−0.055, −0.045] | −0.063 [−0.071, −0.056] | — |
| **RMSF Pearson r**, median | 0.915 [0.878, 0.931] | 0.934 [0.909, 0.952] | +0.028 [0.014, 0.042] |
| drift > 10 Å | 5.8% | 1.4% | — |
| closest contact | 2.28 Å | 2.28 Å | — |
| bond RMS | 0.122 Å | 0.124 Å | — |
| lag fraction (independent of the rollout) | 60% [53, 68] | 60% [53, 68] | — |

**Against the predictions.**

* 1 ns, RMSF scale 1.10–1.17: **missed**, 1.22. Pearson within 0.02 of 0.908:
  held (0.915). Pooled-all reproduces 1.21 within 0.03: **missed**, 1.27.
* 5 ns, RMSF scale 1.00–1.12: held (1.11). Pearson ≥ 0.90: held (0.934).

**Why the 1 ns predictions missed.** The matching does what it should: on the
same samples it lowers the ratio by 0.050 [0.045, 0.055]. But this set of
rollouts came out more dispersed than the earlier one (pooled-all 1.27 against
1.21 with 8 replicas; a ninth replica adds about 0.01). The per-chain scale
varies by 0.06 (median SD) between sets of the same model, and the median
over 40 chains has an interval 0.3 wide. A single scoring pins the
1 ns scale only to about ±0.15. The 1.10–1.17 prediction subtracted the
pooling correction from one draw of a noisy number, and the next draw was
higher. The paired comparisons are the reliable figures, not the
unpaired medians.

**What stands.** At 1 ns the model is still over-dispersed by about 1.2×.
The pooling artifact was real but smaller than the 20-chain diagnostic
suggested (0.05–0.06, not 0.06–0.08). Rolling out at 5 ns is better on every
rollout endpoint at once, paired on the same chains: scale −0.12, Pearson
+0.028, drift 5.8% → 1.4%, with contacts and bonds unchanged.

**Change of operating setting.** ATLAS rollouts for ensemble properties use
`--rollout-lag 25 --rollout-steps 20` (5 ns) from here on. The pre-registered
1 ns endpoint is still computed and reported next to it, not replaced.

## Zero-shot on the fast folders: pre-registration (2026-12-14)

Written before any rollout. The MSR_cath2 model has already been run zero-shot
on Chignolin, BBA and NuG2
([`msr_cath2_protocol.md`](msr_cath2_protocol.md), "Zero-shot on the fast
folders"). It came out *cold*: about half MD's RMSF amplitude, slow
decorrelation and no folding transitions. Chignolin was the exception: it
loosened into a near-native state off MD's landscape, 30% of frames beyond MD's
7 kT ([`msm.md`](msm.md), zero-shot TICA). Does the ATLAS model
(`runs/atlas_flowfull/final.pt`, untouched since the amendments above) do the
same?

| | ATLAS training | MSR_cath2 training | Chignolin | BBA | NuG2 |
|---|---|---|---|---|---|
| residues | 38–300 (1st percentile 46) | 51–199 | 10 | 28 | 56 |
| temperature | 300 K, no temperature input | 300 K, no temperature input | 340 K | 325 K | 350 K |
| force field | CHARMM36m | amber ff99sb-ildn | CHARMM22* | CHARMM22* | CHARMM22* |
| lags | 0.2–20 ns | 10–250 ns | | | |
| trajectory length | 100 ns | µs | | | |

Against MSR_cath2, ATLAS is nearer on force field and size, and 10 ns is
inside its lag band. It is equally far on temperature. It is farther on
trajectory length: a 1 µs rollout is 10× the longest ATLAS trajectory.

**Protocol.** Identical to the MSR_cath2 zero-shot runs except for the
checkpoint:
* `examples/long_rollout.py runs/atlas_flowfull/final.pt --system
  {cln025,bba,nug2} --lag 50 --steps 100 --seed {0,1,2} --n-starts {8,8,16}`;
* 1 µs at 10 ns steps from the same start frames, 32 ODE steps;
* no guidance, as in the MSR_cath2 and specialist runs.

Outputs go to `runs/zs_atlas/<system>/`. Scoring:
* `compare_zero_shot.py`, against the specialist and MD;
* `rmsf_fast_folders.py --every-ns 10`;
* the TICA out-of-landscape fraction, from `plot_tica.py`.

Seeds are averaged per start, with 95% bootstraps over starts. ATLAS −
MSR_cath2 differences are paired by start. The three seeds are sampling seeds
of one trained model.

**Predictions.** 1–6 restate the MSR_cath2 predictions for this checkpoint.
7–8 compare it with the MSR_cath2 model.
1. **Chemistry.** Final bond RMS ≤ 0.25 Å on each system (ATLAS validation
   0.12 Å).
2. **No blow-up.** On each system, ≤ 5% of model frames lie above the 99th
   percentile of the held-out MD's CA-RMSD to native. This is less certain
   than for MSR_cath2: 1 µs is 10× ATLAS's trajectory length, and 5.6% of
   ATLAS validation replicas drifted beyond 10 Å within 100 ns.
3. **Cold.** The 10 ns lag-1 RMSD autocorrelation exceeds the paired MD's on
   all three systems (300 K training, no temperature input).
4. **Folding.**
   * BBA folded fraction ≤ 0.10.
   * NuG2 |model − paired MD| ≤ 0.20, and no NuG2 start folds or unfolds.
   * Chignolin loosens as the MSR_cath2 model did: its median CA-RMSD is at
     least 0.3 Å above the paired MD's median (MSR_cath2 1.70 against 0.99 Å).
     Chignolin is still 4× smaller than the smallest ATLAS chain.
5. **Specialists are closer.** The paired |mean RMSD − MD| is larger zero-shot
   than for the specialist on at least 2 of the 3 systems.
6. **Flexibility profile.** RMSF Pearson r against MD ≥ 0.6 on BBA and NuG2.
7. **Still cold.** RMSF scale against MD ≤ 0.85 on BBA and NuG2
   (MSR_cath2: 0.62 and 0.53; specialists 1.13 and 0.86). Temperature, the
   axis on which ATLAS is no nearer, is the main cause.
8. **Chignolin off-landscape.** More than 10% of Chignolin frames lie beyond
   MD's 7 kT in the TICA map (MSR_cath2 30%, specialist 1.2%).

ATLAS − MSR_cath2 differences in RMSF scale, autocorrelation and folded
fraction are reported with paired intervals, without a predicted direction.

## Zero-shot on the fast folders: results (2026-12-14)

Run as pre-registered: 3 sampling seeds × 8, 8 and 16 starts, the same start
frames as the MSR_cath2 runs (checked). Outputs are in
`runs/zs_atlas/{cln025,bba,nug2}/`.
* `compare.json`: against the specialist and MD.
* `compare_vs_msr.json` (new `--out` option of `compare_zero_shot.py`) and
  `atlas_minus_msr.json`: paired against the MSR_cath2 model.
* `<system>/rmsf.json`: from `rmsf_fast_folders.py --every-ns 10`.
* The TICA fractions are in [`msm.md`](msm.md), "The ATLAS model on the same
  map".

Seeds are averaged per start, and intervals are 95% bootstraps over starts.
One trained model; 8 starts on Chignolin and BBA is few.

| # | prediction | Chignolin | BBA | NuG2 | verdict |
|---|---|---|---|---|---|
| 1 | bond RMS ≤ 0.25 Å | 0.139 | 0.152 | 0.111 | **held** |
| 2 | ≤ 5% of frames above the MD tail p99 | 2.0% (MD 1.3%) | 1.5% (MD 1.0%) | 0.02% (MD 2.2%) | **held** |
| 3 | lag-1 RMSD autocorrelation above MD's | 0.68 vs 0.42: +0.26 [−0.02, +0.54] | 0.80 vs 0.55: +0.25 [+0.12, +0.38] | 0.69 vs 0.45: +0.24 [+0.10, +0.37] | **held**; Chignolin's interval touches 0 |
| 4 | BBA ≤ 0.10; NuG2 within ±0.20 with no start folding or unfolding; Chignolin median ≥ MD + 0.3 Å | median 3.70 vs 0.99 Å | 0.006 vs 0.029 | 0.59 vs 0.43: +0.16 [+0.05, +0.30] | **held** on BBA and Chignolin; NuG2 **missed**: see below |
| 5 | specialist closer on ≥ 2 of 3 (abs. mean-RMSD gap, zero-shot − specialist) | +1.74 [+0.03, +2.73] | +0.83 [+0.37, +1.18] | +0.67 [+0.26, +1.18] | **held**, all three resolved |
| 6 | RMSF r ≥ 0.6 on BBA and NuG2 | 0.94 [0.86, 0.97] | 0.98 [0.93, 0.98] | 0.85 [0.64, 0.91] | **held** |
| 7 | still cold: RMSF scale ≤ 0.85 on BBA and NuG2 | 1.89 [1.20, 3.96] | 1.01 [0.92, 1.12] | 0.65 [0.58, 0.81] | **missed** on BBA (MD amplitude); held on NuG2 |
| 8 | > 10% of Chignolin frames beyond MD's 7 kT | 15.0% [13.0, 17.0] | — | — | **held** |

On prediction 4, the NuG2 fraction is within ±0.20, and no folded start
unfolds. None of the six unfolded starts folds either; the closest, start 10,
reaches 2.83 Å. But the two island starts, which begin at 3.25 and 3.57 Å,
drop below 2.5 Å and stay: their folded fractions are 0.93 and 0.55, against
MD's 0.02 and 0.00. That counts as folding under the 2.5 Å definition, so
"no start folds" is missed. The MSR_cath2 model did the same on start 14
(0.48), which its write-up missed (note added in `msr_cath2_protocol.md`).

**ATLAS against MSR_cath2, paired by start.** No direction was predicted.

| | Chignolin | BBA | NuG2 |
|---|---|---|---|
| RMSF scale, ATLAS − MSR_cath2 | +0.94 [+0.56, +2.0] | **+0.39 [+0.30, +0.45]** | **+0.11 [+0.03, +0.19]** |
| lag-1 autocorrelation | **−0.12 [−0.19, −0.04]** | −0.03 [−0.08, +0.03] | +0.04 [−0.01, +0.08] |
| folded fraction | **−0.55 [−0.66, −0.39]** | −0.00 [−0.01, +0.01] | +0.06 [−0.00, +0.15] |
| abs. mean-RMSD gap to MD | **+1.91 [+0.60, +2.18]** | +0.53 [−0.04, +1.06] | +0.29 [−0.08, +0.70] |
| TICA outside 7 kT (points) | **−14.4 [−19.5, −10.1]** | −1.6 [−4.8, +0.3] | −0.5 [−5.3, +4.3] |

**ATLAS moves more but remembers as much.** On BBA its RMSF amplitude is
MD's (1.01), where the MSR_cath2 model reached 0.62. On NuG2 it is 0.65
against 0.53. The 10 ns autocorrelation is still about 0.25 above MD's on
both, and no closer than the MSR_cath2 model's. The mean RMSD is not closer to
MD's on any system. So the extra amplitude did not come with faster
dynamics. ATLAS may be nearer on amplitude because of its force field
(CHARMM36m) or its short lags; this run cannot tell them apart.

**Chignolin: ATLAS unfolds it; MSR_cath2 loosened it.**

| CA-RMSD percentile | 25th | 50th | 75th | 95th |
|---|---|---|---|---|
| zero-shot ATLAS | 2.86 | 3.70 | 4.83 | 6.52 |
| zero-shot MSR_cath2 | 0.92 | 1.70 | 2.6 | 4.2 |
| paired MD | 0.86 | 0.99 | 1.15 | 6.2 |

* Every start, folded or not, spends 71–96% of its frames above 2.5 Å.
* On the TICA map 82% of frames sit in MD's unfolded basin, against 21% for
  the whole MD.
* The unfolding uses MD's states: the outside fraction is half the
  MSR_cath2 model's.
* The RMSF scale is 1.89.

Both zero-shot models fail on the 10-residue peptide, in opposite directions.
ATLAS's smallest chain is 38 residues, nearer than MSR_cath2's 51, and that
did not help. One reading is that a peptide with no core is unstable under
a model that learned folded-protein fluctuations at 300 K. The model has no
temperature input to say that 340 K is hotter, so this is not a temperature
effect.

**Verdict.** 6 of 8 held: chemistry, stability, slow memory, profile shape,
the specialists being closer, and Chignolin off-landscape. Two missed:
* NuG2's island starts fold, under the strict reading of prediction 4;
* BBA is not cold in amplitude (prediction 7).

The ATLAS model is the warmer of the two zero-shot models. On BBA it gets
MD's amplitude. On Chignolin it overshoots into unfolding. On every system it
keeps the same excess memory as the MSR_cath2 model. Neither model replaces
a specialist for kinetics.

### RMSD traces (2026-12-15)

![Zero-shot RMSD traces: MD, MSR_cath2 and ATLAS](figures/zero_shot_atlas_fast_folders_rmsd.png)

*CA-RMSD to the native structure, one row per system. Four starts per system,
each panel showing the paired MD and both zero-shot models (seed 0), all drawn
every 10 ns. The specialist is left out; it is in the earlier figure
([`msr_cath2_protocol.md`](msr_cath2_protocol.md)). Right: distributions over
all held-out MD frames and every frame of every seed, so the folded
percentages there use the whole held-out MD, not the paired windows. Made by
`examples/plot_zero_shot_rmsd.py --specialist none --second
'runs/zs_atlas/{system}' --starts span`.*

**The starts shown differ from the earlier figure.** That one steps by
`n // 4`, which never reaches the last start. This one takes four evenly
spaced from the first start to the last (`--starts span`), so NuG2's start 16
is one of the two end-of-trajectory island starts. Neither rule picks. The
earlier figure re-renders byte-identical from the default options.

What the traces show:
* **Chignolin.** The ATLAS model (magenta) leaves the folded band in every
  panel and ranges over 2–8 Å, where MD (blue) sits below 1.5 Å and the
  MSR_cath2 model (green) hovers at 2–3 Å on the threshold. Start 3 is the
  unfolded start: MD refolds within about 130 ns and stays, the MSR_cath2
  model stays at ~3 Å, and the ATLAS model never comes back. The two failure
  modes are side by side here, loosening against unfolding.
* **BBA.** The ATLAS model's trace has about MD's amplitude, swinging over
  5–12 Å, while the MSR_cath2 model's is visibly flatter. This is the RMSF
  scale difference (1.01 against 0.62) in the time domain.
* **NuG2.** Start 11 is an unfolded start: MD climbs to 9–11 Å, and the ATLAS
  model slides the other way, down to 4 Å by 600 ns. Start 16 is an island
  start: the ATLAS model drops below 2.5 Å within 200 ns and stays, while MD
  and the MSR_cath2 model stay near 3 Å. These are the two behaviours behind
  the strict miss on prediction 4.

## Note (2026-12-16): no protein G relative, but ATLAS does hold villin and L9

Every one of ATLAS's 1,305 chains was locally aligned against all twelve
Lindorff-Larsen 2011 fast folders and against wild-type protein G B1.

**For the three systems scored above, ATLAS is clean.** Nothing in it resembles
Chignolin, BBA or NuG2 — the closest to NuG2 is `1huf_A` at 10.7%, inside the
chance band — so the zero-shot results above stand as zero-shot.

**Three other fast folders are a different matter.** ATLAS contains two villin
headpieces at 87% and `2hba_A`, which is ribosomal protein L9 itself, at 100%
against the NTL9 query. The ATLAS model was trained on all of them. So **villin
and NTL9 would not be zero-shot for this model**, and any future evaluation of
the ATLAS checkpoint on those two has to say so. The nine remaining fast
folders are clean for it.

All three chains are now excluded from the production training split. Method in
[`prod_protocol.md`](prod_protocol.md), "Homologs of the evaluation systems".
