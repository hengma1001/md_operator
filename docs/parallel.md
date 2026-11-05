# Multi-GPU training and inference

One process per GPU, launched with `torchrun`. Without `torchrun` everything
runs as before on one device. The code is in `md_operator.parallel`.

```
# training: data parallel; batch_size in the YAML is the GLOBAL batch
torchrun --standalone --nproc-per-node 4 .venv/bin/md-operator train cfg.yaml --from-scratch

# evaluation: start points are sharded across ranks; rank 0 prints and writes
torchrun --standalone --nproc-per-node 4 examples/eval_bba.py ckpt.pt --out eval.json
torchrun --standalone --nproc-per-node 4 examples/eval_nug2.py ckpt.pt --out eval.json

# rollout: replicas are dealt across ranks and gathered back in replica order
torchrun --standalone --nproc-per-node 4 .venv/bin/md-operator rollout ckpt.pt --topology x.pdb --replicas 64
```

Choose GPUs with `CUDA_VISIBLE_DEVICES`. To run two jobs at once, give the
second one a different `--master-port`.

## What is and is not the same as one GPU

| | under `torchrun` |
| --- | --- |
| training | Same optimization problem: global batch, steps, epochs and learning-rate schedule are all unchanged. Each rank draws its own noise, so the run is a different seed, not a bit-identical replay. Validation and checkpoints run on rank 0 alone, so they are exactly the single-GPU computation. |
| evaluation (per-start endpoints) | **Identical numbers.** Every draw is seeded by its start, and `map_ordered` reassembles results in start order. `tests/test_parallel.py` checks this exactly. The isotropic bond control draws off the global RNG and is the one exception. |
| evaluation (rollout endpoints) | `conformational_coverage` and `rollout_stability` run one batch of replicas off one generator, so they are not sharded. Every rank computes them, so they take as long as on one GPU. |
| rollout CLI | Each rank seeds `seed + rank`. With one GPU that is the old behavior; with several, the replicas are different (equally valid) draws. |

The semigroup training penalty (`loss.semigroup_weight > 0`) is rejected under
DDP. It runs several differentiated forwards per backward, which DDP's reducer
does not support.

## Throughput: data parallelism needs a real per-GPU batch

Measured on BBA (`train_bba_1fme_flow_full.yaml`, 132M parameters, bf16) on
this node's H100 NVLs, in steady state:

| global batch | 1 GPU | 4 GPUs (DDP) |
| --- | --- | --- |
| 32 | 133 ms/step, 241 windows/s | 121 ms/step, 264 windows/s |
| 64 | 137 ms/step, 466 windows/s | (2 GPUs) 128 ms/step, 501 windows/s |
| 128 | 193 ms/step, 663 windows/s | 128 ms/step, 1000 windows/s |
| 256 | 352 ms/step, 728 windows/s | 154 ms/step, 1662 windows/s |

At the configs' batch of 32 the model is **launch-bound**. One GPU takes
102 ms at batch 8 and 133 ms at batch 32, so splitting 32 four ways saves almost
nothing, and the gradient all-reduce adds back about 20 ms per step. NVLink
here only joins pairs (0-1, 2-3, 4-5, 6-7), so a 4-GPU group crosses sockets.

So DDP buys wall-clock time only at a larger global batch. That changes the
optimization: fewer steps per epoch, and the learning rate probably needs
retuning. It is a training decision, not a free speed-up. Also note that one
GPU at batch 64 is nearly twice the throughput of batch 32, with no
parallelism at all.

## Evaluation speed and agreement

`eval_bba.py` on `runs/flowab_40000/edm_s1` with `--lag-starts 48
--bond-starts 16 --clash-starts 16 --mobility-starts 24` took 625 s on one GPU
and 387 s on four (1.6x). The remainder is mostly the coverage and rollout
endpoints, which every rank runs whole.

Of the 85 numeric fields in the two `eval.json` files, 57 are bit-identical.
Every other field but one agrees to 5e-4 A or better, which is the
nondeterminism of a GPU rerun. The exception is `isotropic_bond_rms_A`, the
global-RNG control noted above.

## Large-batch pilot (pre-registered 2026-11-04, before it ran)

**Question.** Can the flow_full recipe train at global batch 256 on multiple
GPUs instead of 32, at the same number of windows seen, without getting worse?
If so, 5 epochs drop from about 7.5 h to about 1 h.

**Reference.** `runs/flowab_40000/flow_full_s{0,1,2}`: batch 32, 40k steps,
1.28M windows (1.28 epochs), lr 5e-5. Across the three seeds:

* lag fraction 70.5-75.5%
* bond RMS 0.171-0.179 A
* folded fraction 3-10%
* seed 0's validation error at 0.05σ_d is 0.283 A

**Arms.** All are seed 0 and from scratch, at batch 256 for 5,000 steps (the
same 1.28M windows), with DDP on an NVLink pair at 128 windows per GPU. Only the
learning rate differs:

| arm | lr | rule |
| --- | --- | --- |
| `b256_lr5e-5` | 5e-5 | unchanged: 8x fewer updates at the same rate |
| `b256_lr1.4e-4` | 1.41e-4 | square-root scaling, sqrt(8) |
| `b256_lr4e-4` | 4e-4 | linear scaling, 8x |

Warmup is 150 steps (3% of the run). Validation runs every 250 steps (every
64k windows, as at batch 32).

**Pass**, judged against the batch-32 seed range plus the per-seed CI half-width
(about 1.5 pts on lag):

* lag fraction ≥ 69%
* bond RMS ≤ 0.185 A
* validation error at 0.05σ_d ≤ 0.297 A (+5%)

Evaluation is `eval_bba.py` with the A/B settings, so the numbers are paired
with the reference by start.

**Decision.** If an arm passes, the best-passing lr becomes the large-batch
setting, and 5-epoch runs use it. If none passes, large batch is not a free swap
at this budget, and batch 32 stays. With one seed this is a screen, not an A/B.

**Prediction.**

* The unscaled arm under-trains (8x fewer optimizer steps) and fails on bond
  RMS.
* Square-root scaling passes.
* Linear scaling is at risk of instability, because the new heads run at 10x,
  i.e. 4e-3. Gradients are clipped at 1.0 throughout, which damps all three.

### Pilot results (2026-11-04)

Report: `runs/batch_pilot/comparison.txt`. Each arm is paired by start against
`flow_full_s0` (batch 32). Each arm took 33 min on two GPUs, against 116 min
for batch 32 on one, a 3.5x speed-up. That includes validation every 250
steps.

| | batch 32 (ref, s0) | 256, lr 5e-5 | 256, lr 1.4e-4 | 256, lr 4e-4 | pass if |
| --- | --- | --- | --- | --- | --- |
| lag fraction | 75.5% | 68.3% | 67.6% | 68.2% | ≥ 69% |
| bond RMS | 0.171 A | 0.483 A | 0.293 A | **0.174 A** | ≤ 0.185 A |
| val error at 0.05σ_d | 0.283 A | 0.387 A | 0.315 A | **0.275 A** | ≤ 0.297 A |
| mean closest contact | 1.09 A | 0.60 A | 0.88 A | 1.06 A | |
| folded fraction (MD 3.5%) | 3.3% | 0.0% | 6.7% | 6.4% | |
| clipped steps, 2nd half | 100% | 100% | 100% | 91% | |

**Outcome: no arm passes, so batch 32 stays.**

The linear-scaled arm (4e-4) passes on chemistry and validation. Its
validation error is lower than batch 32's at every noise level. It fails only
on the lag fraction: 68.2% against the 69% bar, a paired difference of
−7.3 [−8.8, −6.0] pts against seed 0.

**Against the prediction:**

* The unscaled arm under-trains: confirmed. It fails everything, with bond RMS
  0.48 A.
* Square-root scaling passes: **wrong**. It is in between and fails all three.
* Linear scaling risks instability: **wrong**. It was the most stable and the
  best of the three.

**What the lag result suggests, which this pilot cannot settle.** The lag
fraction is 67.6-68.3% in all three arms, so it does not depend on the
learning rate. That points at the batch itself. 5,000 optimizer updates
instead of 40,000 seem to cost the lag conditioning (which flow_full learns
almost only from its rare high-noise samples) in a way that a larger step does
not buy back. But it is one seed, and the batch-32 seeds themselves span
70.5-75.5%. Settling it would take a seeded comparison, or an intermediate
batch (64 at lr 1e-4, say).

## Follow-up: seeds, and batch 64 (pre-registered 2026-11-05, before it ran)

**Questions.**

1. Is the lag deficit of `b256_lr4e-4` real, or one seed's luck? Add seeds 1
   and 2 (2 GPUs each, as before).
2. Does an intermediate batch keep the lag response? `b64_lr1e-4`: batch 64,
   lr 1e-4 (linear scaling, 2x), 20,000 steps (the same 1.28M windows), warmup
   300, validation every 1,000 steps (64k windows). One GPU per run, no DDP,
   seeds 0, 1 and 2.

**Reference.** `flow_full_s{0,1,2}` (batch 32): lag fraction 75.5 / 70.5 /
74.4% (mean 73.5%), bond RMS mean 0.175 A, validation error at 0.05σ_d
0.283 A (all three seeds within 0.001 A).

**Pass**, on the 3-seed mean, with the same bars as the pilot:

* lag fraction ≥ 69%
* bond RMS ≤ 0.185 A
* validation error at 0.05σ_d ≤ 0.297 A

For question 1, the deficit counts as real if the t-over-seeds interval on
the paired lag difference (`compare_arms.py`, paired by seed) excludes 0.

**Decision.** If `b64_lr1e-4` passes, it becomes the recommended single-GPU
setting: about 2x faster, no DDP needed. `b256_lr4e-4` is adopted only if it
passes on three seeds. If neither passes, batch 32 stays.

**Prediction.**

* `b256_lr4e-4` seeds 1 and 2 land at 66-70% lag, and the deficit is real
  (about −5 pts over seeds, interval excludes 0). Bonds and validation pass on
  every seed.
* `b64_lr1e-4` lands about halfway: around 71% lag, passing all three bars,
  with a paired lag difference of about −2 pts whose interval may include 0.

### Follow-up results (2026-11-05)

Report: `runs/batch_pilot/comparison_followup.txt`. Each arm is paired by seed
and start against `flow_full_s{0,1,2}`. Training times are per run:

| | batch 32 (ref) | b256, lr 4e-4 | b64, lr 1e-4 | pass if |
| --- | --- | --- | --- | --- |
| lag fraction, per seed | 75.5 / 70.5 / 74.4% | 68.2 / 71.8 / 75.5% | 72.5 / 72.2 / 69.5% | |
| lag fraction, mean | 73.5% | **71.8%** | **71.4%** | ≥ 69% |
| paired lag diff (t over seeds) | | −1.6 [−13.9, +10.6] pts | −2.0 [−10.4, +6.3] pts | |
| bond RMS, mean | 0.175 A | **0.180 A** | **0.161 A** | ≤ 0.185 A |
| val error at 0.05σ_d | 0.283 A | **0.275 A** | **0.277 A** | ≤ 0.297 A |
| folded fraction (MD 3.5%) | 6.8% | 11.6% | 7.7% | |
| training time | 116 min, 1 GPU | 32 min, 2 GPUs | 51 min, 1 GPU | |

**Outcome: both arms pass on the 3-seed mean.** By the pre-registered
decision, `b64_lr1e-4` becomes the recommended single-GPU setting, at 2.3x
faster. `b256_lr4e-4` is adopted as the fast multi-GPU setting, at 3.6x on
two GPUs.

* **The seed-0 lag deficit was seed luck.** Seeds 1 and 2 at batch 256 are
  +1.3 and +1.1 pts above their batch-32 partners. The pilot's "the batch
  costs lag" reading does not hold up.
* **Batch 64 is the cleaner of the two.**
  * Its bonds are better on every seed: −0.014 [−0.017, −0.011] A, which
    excludes 0.
  * Its folded fraction is unchanged.
* **Batch 256 has two soft spots, neither significant over seeds.**
  * Seed 2's bond RMS (0.193 A) is over the bar on its own.
  * Its folded fraction is higher on 3/3 seeds (+4.8 pts pooled; the
    t interval includes 0).
* **Validation error is lower than batch 32's** at every noise level, on 3/3
  seeds, for both arms.
* **Passing is not equivalence.** The seed-level lag intervals are about
  ±10 pts wide, because batch 32's own seeds span 5 pts. A lag cost of a few
  points can't be ruled out.

**Against the prediction:**

* `b256_lr4e-4` deficit real, at about −5 pts: **wrong**. It is −1.6 pts, and
  the interval includes 0.
* `b64_lr1e-4` around 71% and passing, about −2 pts, interval may include 0:
  right on all three.

The example configs are unchanged (batch 32), so new runs stay comparable to
the existing A/B. To use the faster setting, copy
`runs/batch_pilot/b64_lr1e-4.yaml` (batch 64, lr 1e-4, warmup 300, steps 2x
fewer than batch 32 for the same windows).
