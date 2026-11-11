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

### Stage 2 — the A/B: **velocity null, min_snr mixed; EDM stays** (2026-10-30)

`runs/flowab_40000/`, three arms, seeds 0–2, 40k steps, from scratch. Full
report: `runs/flowab_40000/comparison.txt`. Differences are `arm − edm`, with
the decision interval (the union of hierarchical bootstrap and t over seeds).

| metric | edm | velocity − edm | min_snr − edm |
|---|---|---|---|
| **lag fraction** (primary) | 83.0% | −1.0 [−2.7, +0.6] pts | **+1.2 [+0.9, +1.5]** pts |
| bond RMS (guardrail, margin +0.023 Å) | 0.231 Å | +0.146 [+0.119, +0.172] **breached** | +0.094 [+0.075, +0.113] **breached** |
| mean closest contact (guardrail, margin −0.10 Å) | 1.01 Å | −0.25 [−0.30, −0.20] **breached** | −0.16 [−0.19, −0.13] **breached** |
| semigroup (guardrail, margin 0.03) | 1.060 | held | held |
| mobility Pearson | 0.987 | +0.000 | +0.000 |
| folded fraction (MD 4%) | 22% | −4 pts, seeds disagree | −0 pts, seeds disagree |

Decisions under the rules above:

* **velocity: null.** Its interval on the primary includes 0. The point
  estimate is negative, and two guardrails are breached by well over their
  margins. Not adopted.
* **min_snr: mixed.** It is positive on the primary, but by 1.2 points,
  against a breach of +41% bond RMS and 0.16 Å closer contacts. Reported and
  stopped, as the rules say. In my reading the trade is not close.
* Stage 4 (NuG2) does not run: nothing was adopted.

**Mechanism.** The fixed-noise validation error shows exactly the trade the
weighting was designed to make, and that it doesn't pay. Every seed of both
reweighted arms is better at high noise and worse at low noise:

| σ/σ_d | 0.05 | 0.14 | 0.37 | 1 | 2.7 | 7.4 | 20 |
|---|---|---|---|---|---|---|---|
| edm (Å) | 0.307 | 0.612 | 1.138 | 2.077 | 3.614 | 4.975 | 5.659 |
| velocity − edm | +0.057 | +0.077 | +0.055 | +0.027 | −0.012 | −0.020 | −0.013 |
| min_snr − edm | +0.056 | +0.056 | +0.022 | −0.002 | −0.007 | −0.003 | −0.003 |

The high-noise gain is under 0.5%; the low-noise loss is about 18%. Low-noise
accuracy is what sets the atom geometry at the end of the solve, and the lag
response was never limited by the high-noise regime: EDM reaches 83% without
help. The premise that EDM "starves conditioning" came from the 9% and −2%
runs, and both of those ran on the autocast-frozen trainer.

**The clipping confound** (raised before the analysis). Velocity's raw
gradient is about 10× EDM's, so it was clipped at every logged interval (median
|g| 8.9 over the last 10k steps). EDM and min_snr were not clipped at all in
the second half. So velocity's result is partly "under permanent clipping."
min_snr has no such confound and moves the same way, by about two-thirds as
much. So the direction is the weighting's, not the clip's. A
magnitude-matched velocity arm could close some of velocity's extra gap to
min_snr, but no plausible version of it gets back to EDM.

**Seed-to-seed spread is small** for every metric except coverage. Per-seed
lag fractions lie within 2 points; bond RMS within 0.02 Å. Coverage (folded
fraction) varies by 7 points between seeds of a single arm, so it can't
separate these arms at three seeds.

### Stage 2b — the full flow-matching recipe (amendment, written before it ran, 2026-10-31)

Requested after Stage 2. Arm `flow_full` (`train_bba_1fme_flow_full.yaml`)
uses velocity weighting **and** flow matching's own time distribution,
`t = sigmoid(N(0, 1))` with no `ln σ_data` shift. Against `edm` it changes
three loss keys (`weighting`, `time_dist`, `p_std`), so it compares recipes,
not one knob. Same seeds 0–2, 40k steps, from scratch, same evaluation. It is
compared against the existing `edm` and `velocity` runs, with the endpoints,
margins and decision rules unchanged.

**Where it trains**, measured on 10⁶ draws at σ_data = 6:

| | median σ/σ_d | P(σ > σ_d) | P(σ > 4σ_d) | P(σ > 16σ_d) |
|---|---|---|---|---|
| `edm` / `velocity` arms | 1.00 | 49.9% | 17.8% | 3.2% |
| `flow_full` | 0.17 | 3.6% | 0.08% | 0.000% |

The sampler starts at σ = 16σ_d, a level this arm essentially never trains on.

**Prediction:**
* Lag fraction **below** `edm`'s, probably by a lot. Conditioning acts at high
  noise, and this arm barely trains there.
* Low-noise validation error **at or below** `edm`'s.
* Bond RMS uncertain. The low-noise emphasis should help it, but the first
  solver steps run where the network is untrained.

If the lag fraction comes out at or above `edm`'s, the explanation in Stage 2
(the lag response is set by the high-noise regime) is wrong and has to be
revisited.

### Stage 2b results (2026-10-31)

Report: `runs/flowab_40000/comparison_flow_full.txt`. Differences are
`flow_full − edm`, pooled over seeds 0–2; brackets are the decision interval.

| endpoint | `edm` | `flow_full` | difference | verdict |
|---|---|---|---|---|
| lag fraction (primary) | 83.0% | 73.5% | −9.6 [−18.1, −1.0] pts | excludes 0, negative |
| bond RMS | 0.231 Å | 0.175 Å | −0.056 [−0.071, −0.040] Å | held (better) |
| mean closest contact | 1.01 Å | 1.12 Å | +0.10 [−0.11, +0.31] Å | inconclusive |
| semigroup ratio | 1.060 | 1.073 | +0.013 [−0.038, +0.064] | inconclusive |
| mobility Pearson | 0.9865 | 0.9867 | +0.0002 [−0.003, +0.004] | — |

**Outcome: reject.** The primary interval excludes 0 on the wrong side, and
every seed is lower (−6.4, −13.2, −9.1 pts).

**Against the prediction:**
* Lag fraction below `edm`'s: **confirmed**, by about 10 points. That is
  "clearly", not "by a lot". The Stage 2 explanation, that the lag response is
  set in the high-noise regime, survives a test it could have failed.
* Low-noise validation error at or below `edm`'s: **confirmed**. It is lower
  at σ ≤ 0.37σ_d in 3/3 seeds (−0.024 Å at 0.05σ_d) and higher at σ ≥ 2.7σ_d
  in 3/3 (+0.30 Å at 20σ_d).
* Bond RMS: it went the good way, −24%, in every seed. Starting the solver
  where the network is barely trained did not cost chemistry.

**Descriptive, not decided on.** For both of these the frame bootstrap is too
narrow, so only the t-over-seeds intervals are quoted:
* Folded fraction is 6.8% against `edm`'s 22.0% and MD's 3.5%; the difference
  is −15.3 pts [−23.1, −7.4]. `edm` over-folds about 6×, `flow_full` about 2×.
* Inside the MD band: 98.0% against 92.6%, a difference of +5.4 pts
  [+1.6, +9.2].

So this arm trades conditioning strength (the primary) for chemistry and a
closer equilibrium distribution. These are two of the things EDM does worst.
The rules reject it, and that stands. But the trade suggests a time
distribution that keeps EDM's high-noise coverage and adds low-noise mass.
That would be a new, separately pre-registered arm, not a re-reading of this
one.

**Clipping:** `flow_full` was clipped on 100% of logged steps in the second
half (median |g| 5.5; `edm` 0.71, 0%). The confound recorded for `velocity`
applies here too.

### Stage 3 — ODE-solver error profile (descriptive, 2026-11-02)

`compare_ode_solvers.py` with its defaults: 24 starts × 8 samples at a 5 ns
lag, paired by seed. The reference is the σ-space Karras solver at 256 steps.
It was run on the best seed of each arm by the primary endpoint: `edm_s1`,
`velocity_s1`, `min_snr_s1` and `flow_full_s0`. Output is in
`runs/flowab_40000/<run>/ode_solvers.json` and the logs are
`logs/training/flowab_40000/ode_*.log`.

RMSD to the converged sample, in Å (bootstrap 95% CIs are within about ±10%):

| solver | steps | `edm` | `velocity` | `min_snr` | `flow_full` |
|---|---|---|---|---|---|
| σ / karras | 4 | 1.72 | 1.86 | 1.78 | 1.72 |
| t / karras | 4 | 0.91 | 0.87 | 0.90 | 0.92 |
| σ / karras | 8 | 0.33 | 0.35 | 0.34 | 0.31 |
| t / karras | 8 | 0.35 | 0.32 | 0.35 | 0.36 |
| σ / karras | 16 | 0.082 | 0.084 | 0.088 | 0.078 |
| t / karras | 16 | 0.122 | 0.107 | 0.126 | 0.132 |
| σ / karras | 32 | 0.025 | 0.024 | 0.026 | 0.023 |
| t / karras | 32 | 0.043 | 0.035 | 0.043 | 0.045 |

* **The profile does not depend on the training objective.** All four arms
  agree within their CIs at every step count. That includes `flow_full`,
  even though it never trained at the σ = 16σ_d where the solver starts.
  Whatever the objective changes, it is not how hard the ODE is to integrate.
* **The t-space solver wins only at 4 steps** (−47% to −54% in every arm). It
  also fixes the 4-step chemistry: bond RMS 0.24–0.40 Å, against 0.81–1.04 Å
  in σ-space. The two are about even at 8 steps (−10% to +16%). At 16 and 32
  steps, t-space is **28–95% worse** in relative terms. In §6.3 the two tied
  there, but that was the old warm-started checkpoint (σ/karras 0.116 Å at 16
  steps). The from-scratch models are easier for the σ solver (0.08 Å), while
  t-space is unchanged. So the high-step ranking depends on the checkpoint. In absolute terms the gap is at most 0.05 Å,
  against a 5.5 Å MD step. Part of the relative gap is the reference itself:
  a σ-space solve converges toward its own 256-step discretization.
* `t/linear` is far worse everywhere above 4 steps (+250% to +1060%). It is not
  a usable schedule here. `t/shifted` is between the two Karras schedules.
* **Step size:** at convergence every arm steps 4.8–4.9 Å against MD's 5.5 Å,
  so all of them under-displace by about 12%. That is true of all three
  objectives, so it is not something the objective sets. At 4 steps the
  t-space solver shrinks the step further, to 4.1–4.3 Å, while σ-space
  overshoots to 6.0–6.1 Å.

**Practical reading:** use t/karras for rollouts at 4 steps, and σ/karras at 16
steps or more. At 8 steps either is fine. This holds for every objective tried.

### flow_full at 5 epochs (prediction written before evaluation, 2026-11-05)

`runs/bba_1fme_flowfull_5ep` uses the flow_full recipe at seed 0, batch 32,
155,938 steps. That is 5 epochs, or 3.9x the A/B's 40k steps. It is evaluated
with the A/B settings and paired by start against `flow_full_s0` and
`edm_s0`. It is one seed, so this is descriptive, not an A/B.

**Question.** Does flow_full's lag deficit against EDM (−9.6 pts over seeds)
close with more training? flow_full sees few high-noise samples, so it may
just learn the lag axis slowly.

**Prediction.**

* The lag fraction rises from 75.5% to about 79%, which closes about half of
  seed 0's −6.4 pt gap to EDM.
* Bond RMS stays at or below 0.171 A.
* The folded fraction stays within flow_full's 3-10% range.

### flow_full at 5 epochs: results (2026-11-05)

Report: `runs/bba_1fme_flowfull_5ep/comparison.txt`, paired by start against
seed 0 of each 40k arm. The intervals are per-start bootstraps from a single
seed, so they cover start-to-start noise, not seed-to-seed noise:

| | flow_full 40k | EDM 40k | flow_full 5 ep | 5 ep − flow_full 40k |
| --- | --- | --- | --- | --- |
| lag fraction | 75.5% | 81.9% | 77.3% | +1.8 [+0.6, +3.0] pts |
| bond RMS | 0.171 A | 0.219 A | **0.108 A** | −0.063 [−0.064, −0.062] A |
| mean closest contact | 1.09 A | 1.03 A | **1.60 A** | +0.51 [+0.47, +0.55] A |
| semigroup ratio | 1.085 | 1.049 | 1.050 | −0.035 [−0.053, −0.019] |
| folded fraction (MD 3.5%) | 3.3% | 18.1% | **26.9%** | +23.7 pts (interval too narrow) |
| inside MD band | 98.5% | 94.5% | 93.3% | −5.3 [−6.8, −3.7] pts |
| val error at 0.05σ_d | 0.283 A | 0.306 A | 0.252 A | −0.031 A |

**Against the prediction:**

* Lag fraction to about 79%: **partly**. It rose 1.8 pts, closing 28% of the
  gap to EDM rather than half. At 3.9x the training, the lag deficit mostly
  persists, so slow learning is not the whole explanation.
* Bond RMS at or below 0.171 A: right, and by far more than predicted
  (0.108 A).
* Folded fraction stays at 3-10%: **wrong**. At 26.9% the rollouts now
  over-fold, beyond EDM's 18%, against an MD baseline of 3.5%.

**Reading.** Longer training improves the local, per-step quantities a lot:
bonds, contacts, semigroup consistency, and validation error at every noise
level. But the long-rollout distribution drifts toward the folded state. One
seed and 8 replicas can't separate a real shift from rollout correlation
(seed 1 at 40k was already 10%). Still, the contrast between flow_full's 40k
seeds (3-10%) and the 5-epoch run (27%) is large. A per-checkpoint coverage
curve on this run would show whether the folded fraction rises steadily with
training.

### Folded fraction along the 5-epoch run (prediction written before it ran, 2026-11-09)

**Question.** Does the over-folding grow steadily with training, or does it
appear late, in the low-learning-rate tail of the cosine schedule?

**Method.** `examples/coverage_curve.py` runs only the coverage section of
`eval_bba.py`, with its defaults: 200 steps of 5 ns, 50 steps of burn-in, 32
ODE steps. It is run on the EMA weights at:

* steps 20k, 40k, 60k, 80k, 100k, 120k and 140k;
* `final.pt` (155,938);
* `flow_full_s0` from the 40k A/B, as the reference.

Each checkpoint gets 3 seeds of 8 replicas. The interval is a bootstrap over
the 24 replicas, because frames within a rollout are correlated. Seed 0
reproduces `eval_bba.py`, so the final checkpoint should give 26.9% and the
reference 3.3% at seed 0.

**Caveat.** A mid-run checkpoint is not a model trained to that length. Its
learning rate has not annealed, so the curve shows the trajectory of one run,
not a step-count sweep.

**Prediction.**

* The folded fraction rises roughly steadily with training: under 10% at 40k,
  and 15-30% at the end (3-seed mean).
* The reference stays under 10%.

### Folded fraction along the 5-epoch run: results (2026-11-09)

Report: `runs/bba_1fme_flowfull_5ep/coverage_curve.json`, from
`logs/training/flowfull_5ep/coverage_curve.log`. Seed 0 reproduces
`eval_bba.py` exactly: 26.9% for the final checkpoint and 3.3% for the
reference. MD is 3.5%.

| checkpoint | folded (24 replicas) | 95% CI | per seed (0 / 1 / 2) | inside MD band |
| --- | --- | --- | --- | --- |
| 20k | 3.5% | [1.8, 5.5] | 4 / 4 / 3 | 98.7% |
| 40k | 7.4% | [4.3, 10.8] | 8 / 8 / 7 | 95.8% |
| 60k | 9.5% | [6.1, 13.2] | 11 / 7 / 11 | 98.0% |
| 80k | 13.5% | [8.8, 18.3] | 19 / 8 / 14 | 95.1% |
| 100k | 19.3% | [14.4, 24.4] | 22 / 15 / 22 | 93.6% |
| 120k | 18.9% | [13.7, 24.3] | 22 / 12 / 23 | 93.8% |
| 140k | 21.1% | [15.4, 26.8] | 27 / 16 / 21 | 93.7% |
| final (156k) | 20.4% | [14.8, 25.9] | 27 / 15 / 19 | 94.9% |
| `flow_full_s0`, 40k A/B run (reference) | 4.7% | [2.0, 7.8] | 3 / 4 / 6 | 98.1% |

**Against the prediction:**

* A steady rise: **mostly right**. The folded fraction climbs from 3.5% to
  19% over the first 100k steps, then plateaus at about 20%, through the
  annealed tail. It is not a late, low-learning-rate effect.
* Under 10% at 40k: right (7.4%).
* 15-30% at the end: right (20.4%).
* The reference stays under 10%: right (4.7%).

**Reading.**

* The over-folding is real and builds up with training. At 20k steps the
  model matches MD (3.5%). From 80k on, every checkpoint is clearly above it.
* Seed 0's 26.9% from the earlier evaluation was the high end. The 3-seed
  value is 20%.
* At 40k, the mid-run checkpoint (7.4%) folds more than the fully annealed 40k
  run (4.7%), though their intervals overlap.
* So far, the training length that is best for rollouts is not the one that
  is best for chemistry. Bonds and validation error keep improving to the
  end, while the folded fraction degrades after about 40k steps. This is one
  run of one recipe, though.

### Does long training over-fold on Chignolin too? (pre-registered 2026-11-10, before it ran)

**Question.** BBA's long flow_full run over-folds more as training goes on:
3.5% folded at 20k steps, about 20% from 100k on, against 3.5% in MD. Is that
specific to BBA, which is marginally stable? And is it specific to the
flow_full recipe? EDM at 40k already over-folded on BBA (18-25%).

**Arms.** Both are Chignolin, seed 0, from scratch, batch 32, lr 5e-5, 160,000
steps (10.6 epochs over 481k training frames), with checkpoints every 20k:

* `examples/train_cln025_flow_full_long.yaml` (flow_full)
* `examples/train_cln025_long.yaml` (EDM, the control)

They differ only in the three loss keys that separate the two recipes on BBA.
Neither can be compared directly with `runs/cln025`, which was warm-started
from a checkpoint that no longer exists.

**Measurement.** `examples/coverage_curve.py --system cln025` at every
checkpoint, with 3 seeds × 8 replicas, 200 rollout steps of 5 ns, and 50 steps
of burn-in. Folded means CA-RMSD < 2.5 A to `data/natives/CLN025_native.pdb`.
The MD reference is the whole trajectory: **78.3% [71.5, 84.7]**, from a
40-block bootstrap, with blocks ranging over 28-100%. The held-out tail is
81.7%. (The DCD's own `CLN0.pdb` is the unfolded start structure, at 2%, and
must not be used as the native.)

**Reading rule.** An arm over-folds if its replica interval lies wholly above
84.7%, the top of MD's interval. Chignolin starts near the ceiling, so a shift
the size of BBA's is compared on the log-odds scale. BBA's 3.5% → 20% is
+1.9 in log-odds. At Chignolin's 78% that would be about 96%.

**Prediction.**

* flow_full starts near MD (under 85% at 20k) and rises with training to
  90-96% at the end, so it over-folds by the rule.
* The EDM control also ends above MD's interval, and within 5 pts of flow_full.
  The drift is a training-length effect, not a flow_full one.

### Chignolin long runs: results (2026-11-10)

Report: `logs/training/cln025_long/coverage_curve.json`. Both arms trained in
about 5.4 h on one GPU each. The MD reference is 78.3% [71.5, 84.7], from the
whole trajectory. Each cell is 24 replicas, with a replica-bootstrap interval:

| checkpoint | flow_full | EDM | flow_full − EDM |
| --- | --- | --- | --- |
| 20k | 96.9% [93.5, 99.4] | 94.8% [90.1, 98.6] | +2.1 [−3.1, +7.7] |
| 40k | 96.7% [93.5, 99.2] | 96.9% [92.9, 99.6] | −0.1 [−4.4, +4.6] |
| 60k | 71.3% [61.9, 79.9] | 82.4% [71.3, 92.3] | −11.1 [−24.9, +2.9] |
| 80k | 97.0% [93.5, 99.4] | 85.9% [75.0, 94.9] | +11.1 [+1.5, +22.6] |
| 100k | 95.9% [91.6, 99.2] | 86.9% [78.5, 94.2] | +9.0 [+0.7, +18.0] |
| 120k | 91.1% [85.2, 96.0] | 85.8% [75.5, 94.3] | +5.3 [−4.9, +16.7] |
| 140k | 94.4% [90.1, 98.0] | 88.7% [79.3, 95.7] | +5.7 [−2.5, +15.6] |
| final (160k) | **94.1%** [89.8, 97.7] | **89.4%** [79.3, 97.3] | +4.8 [−4.3, +15.3] |

**By the reading rule** (over-folded if the interval lies wholly above
84.7%):

* flow_full over-folds at every checkpoint except 60k.
* EDM over-folds at 20k and 40k only. From 60k on, its intervals reach into
  MD's.

**Against the prediction:**

* flow_full under 85% at 20k, rising with training: **wrong**. It is already
  at 96.9% at 20k, and there is no upward trend. It sits at 91-97% throughout,
  apart from the 60k dip.
* flow_full ends at 90-96%: right (94.1%).
* EDM ends above MD's interval: **wrong by the rule**. Its point estimate is
  89.4%, but the interval starts at 79.3%.
* EDM within 5 pts of flow_full at the end: right (+4.8, interval includes 0).

**Reading.**

* **Chignolin does not reproduce BBA's pattern.** On BBA the over-folding
  builds with training. On Chignolin both recipes over-fold from the first
  checkpoint, and the folded fraction does not grow. The training-length
  story is not supported as a general effect.
* **If anything, the long run eases EDM back toward MD.** It falls from 95-97%
  at 20-40k to 86-89%. flow_full stays high.
* **flow_full folds more than EDM at 80k and 100k,** with intervals that
  exclude 0. At the end the difference (+4.8) is not resolved.
* **Both arms dip at 60k.** The two runs share seed 0 and so share data order,
  which makes a data-order effect plausible, but this does not test it.
* **The validation loss falls throughout in both arms,** and again does not
  track the rollout distribution.

**Limits.**

* One training seed per arm. The replica intervals do not include
  seed-to-seed variation, which on BBA was comparable in size.
* These from-scratch runs cannot be compared with the warm-started
  `runs/cln025`. Its free-energy match (78.2% folded by Q > 0.5) used
  a different criterion and a different checkpoint.

### Chignolin long runs, seeds 1 and 2 (pre-registered 2026-11-10, before it ran)

The same two configs, at seeds 1 and 2, with two runs sharing each of GPUs 0
and 1. The coverage curve is run at all 8 checkpoints, exactly as for seed 0.

**Questions.**

1. Does flow_full fold more than EDM? Measured as the final-checkpoint
   difference, paired by training seed, with a t-interval over the 3 seeds.
2. Is the 60k dip a property of seed 0's data order? If so, it should not
   recur at seeds 1 and 2.
3. Does EDM's fall from 95-97% to 86-89% after 40k repeat?

**Prediction.**

* flow_full − EDM at the final checkpoint is about +5 pts on the 3-seed mean,
  with a seed interval that includes 0.
* No dip at 60k for seeds 1 and 2.
* EDM's decline after 40k repeats in at least one of the two new seeds.

### Chignolin long runs, three seeds: results (2026-11-11)

Report: `logs/training/cln025_long/coverage_curve{,_s12}.json`. Seeds 1 and 2
shared GPUs two to a card: 6.3 steps/s each, against 8.2 alone, so all four
runs took 7 h. Folded fraction by training seed (0 / 1 / 2), with MD at 78.3%
[71.5, 84.7]:

| checkpoint | flow_full | mean | EDM | mean | flow_full − EDM (t over seeds) |
| --- | --- | --- | --- | --- | --- |
| 20k | 96.9 / 98.1 / 94.4 | 96.5 | 94.8 / 95.6 / 90.0 | 93.5 | +3.0 [−0.1, +6.1] |
| 40k | 96.7 / 96.2 / 91.1 | 94.7 | 96.9 / 88.5 / 98.1 | 94.5 | +0.2 [−18.2, +18.6] |
| 60k | 71.3 / 85.9 / 91.3 | 82.9 | 82.4 / 94.1 / 94.5 | 90.4 | −7.5 [−17.4, +2.4] |
| 80k | 97.0 / 97.7 / 83.0 | 92.6 | 85.9 / 83.2 / 90.6 | 86.6 | +5.9 [−23.6, +35.5] |
| 100k | 95.9 / 86.7 / 88.5 | 90.4 | 86.9 / 88.9 / 87.4 | 87.7 | +2.6 [−11.8, +17.0] |
| 120k | 91.1 / 98.1 / 89.9 | 93.0 | 85.8 / 91.6 / 91.4 | 89.6 | +3.4 [−7.4, +14.2] |
| 140k | 94.4 / 93.6 / 85.2 | 91.1 | 88.7 / 88.4 / 94.4 | 90.5 | +0.6 [−20.4, +21.6] |
| final | 94.1 / 89.9 / 85.9 | **90.0** | 89.4 / 90.1 / 87.7 | **89.0** | **+0.9 [−7.6, +9.4]** |

Averaged over all checkpoints, then over seeds:

* flow_full: 91.4% [85.4, 97.4]
* EDM: 90.2% [86.6, 93.9]

Both intervals lie above MD's.

**Against the prediction:**

* flow_full − EDM is about +5 pts, with an interval that includes 0:
  **partly**. The interval includes 0, but the difference is +0.9, not +5.
  Seed 0's +4.8, and its "resolved" +9 to +11 at 80-100k, were seed noise.
* No 60k dip at seeds 1 and 2: **mixed**.
  * flow_full seed 1 drops 11 pts at 60k; seed 2 does not.
  * flow_full also drops 11 pts at 100k, seed 1.
  * The jumps between successive checkpoints have a standard deviation of
    5-11 pts for flow_full and 2-6 pts for EDM, so the dip is within that
    noise. It is not a data-order effect.
* EDM's decline after 40k repeats in at least one new seed: **weakly**. Late
  minus early is −5.0 [−14.3, +4.3] pts for EDM, against −5.6 [−6.8, −4.3]
  for flow_full.

**Reading.**

* **Both recipes over-fold Chignolin by about 11 pts** (about 90% against
  78%), from the first checkpoint on. The recipe makes no difference.
* **On Chignolin, more training does not increase the folded fraction.** If
  anything, both arms ease by about 5 pts after 40k. That is opposite to
  BBA's single-seed rise from 3.5% to 20%.
* **Seed 0's single-seed reading was wrong on both counts:**
  * It showed flow_full folding more than EDM. Over three seeds, the two are
    the same.
  * It showed EDM alone recovering after 40k. Over three seeds, both arms ease
    by a similar amount.
* **The method lesson is the same as the batch pilot's.** Even with intervals
  over replicas, one training seed and one checkpoint can't separate recipes.
  The jumps between checkpoints and the spread between seeds are both larger
  than the replica interval.
* **BBA's rising curve is also one seed.** It was monotone across 8
  checkpoints, so it is more robust than a single point. But it is not yet
  established either.
