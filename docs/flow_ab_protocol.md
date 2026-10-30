# Flow-matching A/B: protocol

Written and committed **before any run**. The endpoints, margins and decision
rules below are fixed. If a result tempts a change to them, record the change
and the reason here; don't edit them in place. This project has published
artifacts three times by choosing how to measure after seeing the data
(mobility at 6 starts, MD clashes at 5 frames, coverage without burn-in).

## Question

Does training with the literal flow-matching objective (`weighting: velocity`,
`1/t²`) produce a better propagator than EDM weighting, with everything else
held fixed?

What this does **not** test: the velocity *parameterization* or the
flow-matching *solver*. The first is algebraically a no-op (architecture §6.1),
and the second has already been measured (§6.3). Only the objective can change
what the network learns.

**Hypothesis.** Velocity weighting puts 73% of the gradient above `sigma_data`,
against EDM's 50%. That is the same direction as the `min_snr` change that was
meant to rescue lag conditioning, and further along it. So the lag response
should rise.

## Why both arms are retrained from scratch

Every earlier BBA run was warm-started from the ESMFold2 checkpoint
(`runs_bba_fixed.log`: "warm start: loaded 350 tensors"), and that file no
longer exists. A new run could not share its initialization, so none of the
earlier runs is a valid comparator, including `bba_1fme_fixed`. Their numbers
below are context only.

Two pieces of infrastructure were wrong for a from-scratch A/B and were fixed
first:

* **Initial weights were unseeded.** The CLI built the model before anything
  set a seed, so two launches with the same config started from different
  weights. `md-operator train` now seeds before construction, and
  `--seed` sets it. That means the same seed gives the same initial weights,
  and the two arms can be paired.
* **Validation could not compare weightings.** `val_loss_flow` is scaled by
  each run's own weighting. The trainer now also reports the unweighted `y0`
  error at seven fixed noise levels (`val_rmse_A@<k>sd`, `k = e^-3..e^3`). Its
  noise seed does not depend on the training seed, so every run is scored on
  the same draws.

## Design

| | |
|---|---|
| System | BBA (1FME-0), held-out tail from frame 1,003,000 |
| Arms | `edm` (`train_bba_1fme.yaml`), `velocity` (`train_bba_1fme_flow.yaml`); optional `min_snr` (`train_bba_1fme_minsnr.yaml`) |
| Difference | `loss.weighting` only (checked: the three configs differ in nothing else) |
| Init | random, `--from-scratch` |
| Seeds | 0, 1, 2 per arm |
| Budget | 20k steps, batch 32, as the configs say (subject to the gate) |
| Pairing | by seed (same initial weights and data order) and by start (the evaluator seeds each start's noise by its frame index) |

Why include `min_snr`: `runs/bba_1fme_minsnr` predates the autocast fix (see
`logs/README.md`), so `min_snr` has never been measured on a trainer that
works. Without it, a velocity win can't say whether velocity beats `min_snr` or
only beats EDM.

## Stage 1 — Pilot gate

Train `edm` seed 0 and evaluate it with the full protocol below. This run is
also that arm's seed-0 run. Warm-started reference: bond RMS 0.131 Å, lag
fraction 78% [61, 100], `val_target_rmse_A` 2.92.

* **Pass:** bond RMS ≤ 0.30 Å **and** lag fraction ≥ 30% (point estimates).
  Run Stage 2 at 20k steps.
* **Fail:** rerun the pilot at 40k steps and apply the gate again. If it still
  fails, stop and report. Comparing objectives on a model that hasn't learned
  the dynamics would measure which arm fails differently.

The thresholds are loose on purpose. The gate asks whether the model is in the
regime where the comparison means something, not whether it matches the warm
start.

## Evaluation (identical for every checkpoint)

```
eval_bba.py final.pt --lag-starts 192 --bond-starts 48 --clash-starts 48 --mobility-starts 96
```

At 48 starts the lag-fraction interval was 39 points wide. At 192 it should
be about 20, which is comparable to the effect worth detecting.

## Endpoints

**Primary.** Lag fraction, 0.2 → 125 ns: `(model ratio − 1)/(MD ratio − 1)`.
Reported as the paired difference `arm − edm`.

**Guardrails** (non-inferiority; the margins are fixed here):

| metric | worse means | margin |
|---|---|---|
| bond RMS | higher | +10% of the `edm` mean |
| mean closest non-bonded contact | lower | −0.10 Å |
| semigroup composed/direct | further from 1 | +0.03 |

A guardrail **holds** when the whole decision interval for "how much worse" is
below the margin. It is **breached** when the whole interval is above the
margin. Anything else is **inconclusive**, which is not the same as holding.

**Descriptive only** (reported, never decisive): the fixed-noise validation
errors, mobility Pearson, coverage (folded fraction, fraction inside MD's
p1–p99 band), and the ODE-solver error profile of the best seed in each arm
(`compare_ode_solvers.py`). Coverage frames are correlated within a rollout, so
its frame bootstrap is too narrow. Read its seed-level spread.

## Analysis

`examples/compare_arms.py`, through `examples/flow_ab.sh compare`. For each
metric and seed, the difference is bootstrapped over shared start indices. The
pooled difference gets two intervals:

* a hierarchical bootstrap (resample seed pairs, then starts);
* a t interval over the three per-seed differences.

The **decision interval is their union**. With three seeds the bootstrap can
draw only ten seed combinations and understates the tail. The t interval
captures only seed spread. Neither is trustworthy alone.

The script refuses to compare evals whose MD arrays differ, because that means
the starts were not paired.

## Decision rules

| primary (decision interval) | guardrails | outcome |
|---|---|---|
| excludes 0, positive | all hold | **adopt** `velocity` for BBA; go to Stage 4 |
| excludes 0, positive | any breached | **mixed**: report both and stop; the trade-off is the user's call |
| excludes 0, positive | any inconclusive | add seeds 3 and 4 to both arms **once**, then re-decide; still inconclusive counts as mixed |
| includes 0 | — | **null**: report the interval as the bound on the effect, not as "no difference" |
| excludes 0, negative | — | **reject** |

With `min_snr` included, each arm is decided against `edm` by the same rules.
`velocity − min_snr` is reported descriptively.

## Stage 4 — NuG2 replication (only after "adopt")

Two seeds per arm on `train_nug2_long.yaml`, from scratch, 40k steps. Score
with `eval_nug2.py`, pooled over the 8 held-out blocks. Same primary endpoint
and guardrails. The question is whether the gain survives at 56 residues.

## Running it

```
GPUS="1 3 4" examples/flow_ab.sh pilot     # Stage 1
GPUS="1 3 4" examples/flow_ab.sh eval      # evaluates the pilot -> gate
GPUS="1 3 4" examples/flow_ab.sh train     # Stage 2 (ARMS="edm velocity min_snr" for the third arm)
GPUS="1 3 4" examples/flow_ab.sh eval
             examples/flow_ab.sh compare   # -> runs/flowab/comparison.json
```

Every stage skips finished work, so an interrupted stage can be re-run. Runs
land in `runs/flowab/<arm>_s<seed>/`, logs in `logs/training/flowab/`.

## Results

### Stage 1 — pilot at 20k steps: **failed the gate** (2026-10-30)

`runs/flowab/edm_s0`, full evaluation protocol.

| gate | threshold | pilot | warm-started reference |
|---|---|---|---|
| bond RMS | ≤ 0.30 Å | **0.332 Å** [0.328, 0.335] | 0.131 Å |
| lag fraction | ≥ 30% | 82% [72, 93] | 78% [61, 100] |

It failed on chemistry alone. The dynamics are already at the warm start's
level or better:

* lag fraction 82% [72, 93];
* semigroup 1.034 [0.980, 1.091], whose interval includes 1, where the warm
  start's excluded it;
* mobility Pearson 0.986.

The atom geometry is not. Closest non-bonded contact is 0.81 Å, against
1.29 Å for the warm start. That fits what the training configs already said
the warm start was worth: the stereochemistry in the pretrained atom stack.

Validation bond loss was still falling when the cosine schedule ran the
learning rate out: 0.089 at 10k, 0.068 at 20k, against the warm start's
0.054. So the protocol's fallback, rerunning at 40k steps, has a concrete
reason to work. It goes under `runs/flowab_40000/` (`STEPS=40000`); the 20k
pilot stays as a record and takes no part in the comparison.

### Stage 1 — pilot at 40k steps: **passed** (2026-10-30)

`runs/flowab_40000/edm_s0`.

| gate | threshold | 40k pilot | 20k pilot |
|---|---|---|---|
| bond RMS | ≤ 0.30 Å | **0.219 Å** [0.217, 0.222] | 0.332 |
| lag fraction | ≥ 30% | **82%** [72, 94] | 82% |

The extra steps went into chemistry. Bond RMS fell by a third and the closest
contact rose from 0.81 to 1.01 Å, while the dynamics stayed where they were:
lag fraction 82%, semigroup 1.049 [0.995, 1.107], mobility 0.987.

Validation bond loss ended at 0.043, *below* the warm start's 0.054, yet the
sampled bond RMS is still higher (0.219 against 0.131 Å). The validation
term scores a one-shot prediction at a training noise level; the evaluator
scores the end of a 32-step solve. A noted gap, not a gate input.

Stage 2 therefore runs at 40k steps. The arms are `edm`, `velocity` and
`min_snr`, with seeds 0–2. This pilot is `edm` seed 0.
