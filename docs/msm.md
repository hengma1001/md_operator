# Markov state models of the fast folders

2026-12-10. MSMs of the three DESRES fast-folding trajectories that have
trained md_operator models (Chignolin, BBA, NuG2), built from the MD alone.
They are the kinetic reference that model rollouts are placed on: the same
microstates, the same lag, the same two-state reading.

## Recipe

`examples/build_msm.py --system {cln025,bba,nug2} --msm-lag 200`; outputs in
`runs/msm/<system>/`.

* **Data.** The whole prepared trajectory, every 1 ns. That includes the
  frames the models were trained on, since this is the MD reference, not a
  test.

  | system | trajectory | length | temperature |
  |---|---|---|---|
  | Chignolin | CLN025-0 | 106.9 µs | 340 K |
  | BBA | 1FME-0 | 222.9 µs | 325 K |
  | NuG2 | NuG2-0 | 369.9 µs | 350 K |
* **Features.** Inverse Cα–Cα distances, |i − j| ≥ 3.
* **TICA and clustering.** TICA at a 5 ns lag, kinetic map, **2 ICs**. Then
  k-means into 200 microstates.
* **MSM.** Reversible maximum likelihood at a **200 ns lag**, with a 2-state
  PCCA+ split.
* **Folding read as two-state.** The slowest implied timescale
  t2 = 1/(k_f + k_u) and the folded PCCA+ population π_F give
  τ_fold = t2/π_F and τ_unfold = t2/π_U.
* **Folded fraction.** Cα-RMSD < 2.5 Å, the project's threshold: each
  microstate's folded fraction, weighted by the stationary distribution.
* **Intervals.** 95%, from resampling 10 contiguous blocks of the
  trajectory. The Bayesian-MSM posterior, also saved, assumes independent
  counts. With ~10 folding events it comes out 5–20× narrower (NuG2 τ_fold
  30–36 µs against 19–118 µs), so it is not quoted.

**Why 2 ICs of inverse distances.** A scan covered:
* features: distances, inverse distances and sigmoid contacts;
* 2, 4 or 8 ICs;
* kinetic or commute map.

With more ICs the slowest process stops being folding. On BBA the PCCA+
split becomes two unfolded sets (median RMSD 7.8 and 10 Å). On NuG2 it
becomes a ~300 µs process inside the folded state (2.4 and 3.2 Å), probably
a one-off event in the trajectory. With 2 ICs of inverse distances every
system splits folded/unfolded.

**Why not count transitions on the RMSD trace directly.** I tried core sets
at RMSD < 2.5 Å and > 4 Å on Chignolin at 1 ns. Counting passages between them
picks up every brief excursion: τ_fold 69 ns and τ_unfold 262 ns. That is
4–8× shorter than the MSM's estimates and inconsistent with its 0.42 µs
slowest relaxation.

## MD results

| | Chignolin | BBA | NuG2 |
|---|---|---|---|
| implied timescale t2 at lag 100 / 200 / 300 ns | 0.40 / 0.42 / 0.42 µs | 3.06 / 3.67 / 3.81 µs | 15.6 / 17.9 / 18.6 µs |
| t2 at 200 ns, block CI | 0.42 [0.36, 0.53] µs | 3.7 [2.9, 5.2] µs | 17.9 [12.0, 39.4] µs |
| PCCA+ median RMSD, folded / unfolded | 0.93 / 5.09 Å | 3.90 / 8.44 Å | 1.76 / 9.78 Å |
| π_F (folded PCCA+ population) | 0.79 [0.72, 0.84] | 0.26 [0.13, 0.38] | 0.54 [0.25, 0.80] |
| **τ_fold** | **0.54 [0.44, 0.71] µs** | **14.1 [9.9, 30.0] µs** | **33 [19, 118] µs** |
| **τ_unfold** | **1.99 [1.46, 2.60] µs** | **5.0 [3.5, 7.6] µs** | **39 [18, 114] µs** |
| folded (RMSD < 2.5 Å): MSM / raw MD | 0.79 / 0.78 | 0.041 / 0.042 | 0.45 / 0.49 |
| Chapman–Kolmogorov, max error over 1–5 × lag | 0.025 | 0.005 | 0.004 |
| active set | 200 / 200 | 200 / 200 | 177 / 200 (96% of counts) |

* **Chignolin** has converged: t2 is flat from a 100 ns lag on.
* **Chignolin and BBA** agree with Lindorff-Larsen et al., *Science* 2011
  (same trajectories): Chignolin τ_fold 0.6 µs and τ_unfold 2.2 µs; BBA
  18 µs and 5 µs. Their state definition was contact-based, not this PCCA+ one.
* **BBA**'s folded PCCA+ set (π_F 0.26, median RMSD 3.9 Å) is broader than
  RMSD < 2.5 Å (4%). It includes the native-like states that the NMR
  structure's strict threshold rejects.
* **BBA and NuG2** have t2 still rising slowly with lag (+4% and +4% from 200
  to 300 ns), so their times are slight underestimates. The block intervals
  are wide because the trajectories hold ~15 (BBA) and ~10 (NuG2) folding
  events.

## TICA landscapes

![TICA free energy, RMSD map and model density for the three fast folders](figures/tica_fast_folders.png)

`examples/plot_tica.py`. The axes are the 2 kinetic-map ICs the MSMs are
built on. Rows:
1. MD free energy, with the microstate centres marked by PCCA+ set;
2. MD mean Cα-RMSD per bin;
3. frames visited by the 1 µs model rollouts at 5 ns steps;
4. the same at 1 ns steps.

Rows 3 and 4 are drawn over the MD's contours at 1, 3, 5 and 7 kT. They
start from 8–16 frames, so they show coverage, not an equilibrium. The
stratified swarm is the equilibrium test.

* **IC1 is folding on all three systems.** The folded basin is at
  low IC1 for Chignolin and BBA, and at high IC1 for NuG2.
* **BBA has a second unfolded direction**, along IC2 at high IC1. Its folded
  states are a long, shallow arm, not a deep basin, which is why π_F (0.26)
  is so much larger than the fraction below 2.5 Å (4%).
* **NuG2's island at IC2 ≈ 4 is a one-way event at the end of the
  trajectory.**
  * Its right half is 13.5 µs at a median RMSD of 3.1 Å, a near-native
    state distinct from the folded basin. It appears only in frames
    356k–370k (the last 14 µs) and never returns.
  * None of its 23 microstates is in the 200 ns connected set (177 of 200
    states), so the MSM ignores it.
  * It is the "~300 µs process" that higher-dimensional TICA finds.
  * The left half (3.3 µs, 10.9 Å) is unfolded and partly connected.
* **The model stays inside MD's landscape.**
  * Chignolin and NuG2: both step sizes stay within MD's 7 kT contour and
    fill both basins.
  * NuG2 island: *corrected 2026-12-14.* This line used to say no start was
    in the island. Two of the 16 starts (frames 1803045 and 1844250) are.
    Both specialist sets leave it, while MD stays for the whole window. Of
    those two starts' frames, 28% stay at IC2 > 3 at 5 ns steps and 6% at
    1 ns steps. See the zero-shot TICA section below.
  * BBA: the 1 ns set sits more in the folded arm (low IC1) than the 5 ns
    set does, as its over-folding (8.8% vs 3.0%) says.

## Model rollouts on these states: pre-registration

Written before projecting any model frame.

**Test.** `examples/msm_model.py` places the existing 1 µs rollouts on the MD
microstates:

| | rollouts | checkpoint |
|---|---|---|
| Chignolin | `runs/cln025_1us/`, 8 starts × 3 seeds | flow_full, 160k steps |
| BBA | `runs/bba_1us/`, 8 × 3 | `flowab_40000/flow_full_s0` |
| NuG2 | `runs/nug2_1us/`, 16 × 3 | `nug2_long`, EDM |

Each checkpoint is one training seed.

Each rollout is a 5 ns trajectory preceded by its real MD start. The paired
MD is the microsecond after the same starts at the same 5 ns spacing. Model
and paired MD are estimated identically at 50 and 200 ns lags: sliding
counts, reversible MLE, the MD's folded PCCA+ set. Intervals are 95%
bootstraps over starts. The model's seeds for one start travel together.
**Primary lag: 200 ns.** Reference: the full-MD MSM above.

These rollouts were made for equilibrium checks, not for an MSM. They start
from 8–16 held-out frames and last 1 µs, against folding times of 0.5, 14
and 33 µs. Only Chignolin should be resolved. For BBA and NuG2 the
predictions are that the estimate is not resolved.

**Chignolin** (full MD: π_F 0.79, t2 0.42 µs, τ_fold 0.54 µs,
τ_unfold 1.99 µs). Earlier result: the model over-folds, 93% vs 82% below
2.5 Å, by refolding fast while unfolding at MD's rate.

1. Model π_F is above the full MD's, at 0.85–0.95.
2. Model τ_fold is at least 1.5× shorter than the full MD's (≤ 0.36 µs).
3. Model τ_unfold is within a factor of 2 of the full MD's (1.0–4.0 µs).
4. Model t2 is below the full MD's 0.42 µs.

**BBA and NuG2.**

5. Unresolved: the bootstrap interval on the model's τ_fold spans more than
   a factor of 3, or fails in more than 10% of resamples. The same holds for
   the paired MD.
6. BBA: model MSM folded fraction (RMSD < 2.5 Å) within 3 points of the full
   MD's 4.1%.
7. Point estimate of t2: model ≥ paired MD, on both systems. This follows
   from the slower RMSD decorrelation measured in the 1 µs rollouts
   (lag-1 autocorrelation +0.10 and +0.15). It is weak evidence at best,
   since prediction 5 says the intervals are uninformative.

**What a real test needs.** If 5 holds, the rollouts can't constrain BBA or
NuG2 kinetics. That needs a swarm: many short rollouts started evenly over
the MD microstates (e.g. 3 per state × 200 states × 300 ns), estimated at
the same lag. It is not part of this pre-registration.

## Model results (2026-12-10)

![MD implied timescales; folding and unfolding times, MD vs model](figures/msm_fast_folders.png)

`examples/msm_model.py`, outputs `runs/msm/<system>/model_<system>_1us.json`;
figure `examples/plot_msm.py`. Lag 200 ns. MD: the full-trajectory MSM with
block intervals. Model and paired MD: bootstrap over starts.

| | Chignolin MD | Chignolin model | BBA MD | BBA model | NuG2 MD | NuG2 model |
|---|---|---|---|---|---|---|
| π_F | 0.79 [0.72, 0.84] | **0.94** [0.91, 0.97] | 0.26 [0.13, 0.38] | 0.19 [0.07, 0.39] | 0.56 [0.25, 0.80] | **0.93** [0.81, 0.99] |
| τ_fold | 0.54 [0.44, 0.71] µs | **0.17** [0.18, 0.34] µs | 14 [9.9, 30] µs | **4.1** [2.5, 14.8] µs | 32 [19, 118] µs | **3.0** [2.0, 14.1] µs |
| τ_unfold | 1.99 [1.46, 2.60] µs | 2.6 [2.3, 8.7] µs | 5.1 [3.5, 7.6] µs | **0.98** [0.42, 3.1] µs | 40 [18, 114] µs | 38 [20, 362] µs |
| t2 | 0.42 [0.36, 0.53] µs | **0.16** [0.17, 0.32] µs | 3.7 [2.9, 5.2] µs | **0.79** [0.37, 2.3] µs | 18 [12, 39] µs | **2.8** [2.0, 13.3] µs |
| folded, RMSD < 2.5 Å | 0.79 | 0.94 | 0.042 | 0.027 [0.003, 0.078] | 0.46 | 0.71 [0.55, 0.80] |

Bold: the model's interval excludes the MD point estimate.

On Chignolin the model's point estimates of τ_fold and t2 sit just below
their own bootstrap intervals. Resamples with repeated starts are biased
upward, so the interval's lower end is conservative.

The paired MD (the same starts, the same microsecond after each) can't
estimate these quantities, which is what prediction 5 said:
* **BBA:** τ_fold 118 µs [0.8, 909].
* **NuG2:** the 16 MD microseconds never cross between folded and unfolded,
  so the largest connected set holds one basin. Only 18 of 500 resamples
  gave any estimate.

So the comparison is model against the full-MD MSM, with the model's own
interval.

### Verdicts

| # | prediction | result | verdict |
|---|---|---|---|
| 1 | Chignolin π_F 0.85–0.95 | 0.94 [0.91, 0.97] | **held** |
| 2 | Chignolin τ_fold ≤ 0.36 µs | 0.17 µs, 3.2× shorter than MD | **held** |
| 3 | Chignolin τ_unfold 1.0–4.0 µs | 2.6 [2.3, 8.7] µs | **held** on the point estimate; interval reaches 8.7 |
| 4 | Chignolin t2 < 0.42 µs | 0.16 µs | **held** |
| 5 | BBA, NuG2 unresolved (τ_fold interval > 3× wide) | model: BBA 5.9× wide, NuG2 7× wide; paired MD gives no estimate | **held** on its own terms, but too pessimistic. The model's intervals still exclude MD (see below). |
| 6 | BBA folded fraction within 3 points of 4.1% | 2.7% [0.3, 7.8] | **held** |
| 7 | t2 model ≥ paired MD | BBA 0.79 vs 6.9 µs; NuG2 paired has no estimate | **missed** on BBA (the opposite direction); not testable on NuG2 |

### Reading

**The model's barrier crossings are too fast on all three systems.**
1/t2 is the sum of the folding and unfolding rates. Against MD it is:
* Chignolin: 2.7× higher;
* BBA: 4.7× higher;
* NuG2: 6.4× higher.

Which direction is too fast depends on the system:
* **Chignolin and NuG2: folding is too fast; unfolding is right.**
  Chignolin τ_fold is 3.2× shorter; NuG2 is 11× shorter, with the upper
  bound at 14 µs against MD's 32 µs. τ_unfold matches MD on both (2.6 vs
  2.0 µs; 38 vs 40 µs).
* **BBA: both directions are too fast, unfolding the most.** τ_unfold is 5×
  shorter, with the upper bound at 3.1 µs against MD's 5.1. τ_fold is 3.4×
  shorter.

That fits the earlier hint ([`bba_1us.md`](bba_1us.md)) that the model
leaves BBA's folded region sooner than MD does.

**Direct counts agree.** Counting switches between the folded and unfolded
PCCA+ sets that last ≥ 50 ns, model against the paired MD:

| | model | paired MD |
|---|---|---|
| Chignolin, folding per unfolded µs | 8.4 | 3.0 |
| Chignolin, unfolding per folded µs | 0.45 | 0.60 |
| BBA, unfolding per folded µs | 3.75 | 0.87 |
| BBA, folding per unfolded µs | 0.67 | 0.44 |
| NuG2, folding | 16 in 18 unfolded µs | 0 in 8 µs |

**The folding is real, not a projection artifact.** Model frames on the
folded states have the same RMSD to native as MD's on those states (medians
0.93 vs 0.93 Å, 3.98 vs 3.90, 1.79 vs 1.76). Per frame, model RMSD minus
the MD median of the same microstate has a median of −0.10 to 0.00 Å.

**Fast crossings, slow decorrelation within a basin.** The RMSD trace's
lag-1 autocorrelation at 5 ns is higher than MD's (+0.10 BBA, +0.15 NuG2),
and that was read as "slower dynamics". It isn't. Within a basin, the
model's 5 ns steps are too small (lag response ~75–79%). Between basins it
crosses far too often. Prediction 7 rested on the first reading and failed.

**NuG2's matched folded fraction was a short-window coincidence.** Over
1 µs the model sat at 50% folded against MD's 47%. Its MSM puts the
equilibrium at π_F 0.93 (MD 0.56) and RMSD < 2.5 Å at 71% (MD 46%). The
1 µs windows were too short to relax that far: the model's t2 is ~3 µs.
This predicts that NuG2 rollouts much longer than 3 µs will over-fold, as
Chignolin's do.

**Limits.**
* Each system has one checkpoint, with one training seed.
* Each model MSM comes from 24–48 nonequilibrium microseconds, starting
  from 8–16 frames.
* The MD MSMs on BBA and NuG2 still drift up ~4% from 200 to 300 ns lag.
  That would widen the gap slightly, not close it.

The stratified swarm described above would replace the start-limited
intervals with state-resolved ones. It would also test whether the fast
crossings come from particular microstates.

## 1 ns rollouts: pre-registration (2026-12-10)

Written while the rollouts ran, before reading any of their output.

**Run.** `examples/long_rollout.py --lag 5 --steps 1000`: 1 µs of 1 ns
steps, against 200 × 5 ns before. The checkpoints, starts (the span is
5,000 frames either way) and seeds 0–2 are the same as the 5 ns set. The
history is spaced at the step, here 1 ns. All three checkpoints trained on
lags of 0.2–500 ns, so 1 ns is in range. Outputs: `runs/<system>_1us_1ns/`.

**Scoring.**
* **MSM.** `examples/msm_model.py`, which now reads the step from
  `summary.json`. It uses the same MD microstates and 200 ns lag; the paired
  MD is taken at 1 ns spacing.
* **RMSF.** `examples/rmsf_fast_folders.py` (new):
  * Cα RMSF is computed separately for each 1 µs trajectory, about its own
    superposed mean, and averaged per start. So 3 model seeds against 1 MD
    run do not inflate it.
  * The 5 ns and 1 ns sets and the paired MD are all scored on the same 5 ns
    frames.
  * Scale is the median over residues of model/MD; Pearson r is over
    residues.
  * The 1 ns − 5 ns difference is paired over starts, with a 95% bootstrap.

5 ns baselines with this script:

| | scale | Pearson r |
|---|---|---|
| Chignolin | 0.79 [0.46, 1.56] | 0.99 |
| BBA | 1.14 [1.02, 1.34] | 0.99 |
| NuG2 | 0.85 [0.72, 1.13] | 0.97 |

**Predictions.** The basis is the ATLAS finding: error compounds per
autoregressive step. There, the 1 ns RMSF scale was 1.22 against 1.11 at
5 ns, and bonds drifted more.

1. **RMSF grows.** RMSF scale at 1 ns minus at 5 ns is above 0 on all three
   systems, and its interval excludes 0 on at least one.
2. **RMSF shape holds.** Pearson r changes by less than 0.05 on every system.
   The profile is set by the fold, not the step.
3. **Bonds drift more.** Final bond RMS is higher at 1 ns on all three
   systems.
4. **Crossings stay at least as fast.** Model t2 at 1 ns ≤ model t2 at 5 ns
   (point estimates) on every system. On all three it stays below the
   full-MD t2.
5. **Chignolin still over-folds.** π_F > 0.85, against MD's 0.79.

Prediction 4 is the uncertain one. It would fail if 5 ns steps cause the
fast crossings, for example by jumping barriers that 1 ns steps would have
to climb. If so, 1 ns rollouts would put t2 closer to MD's.

## 1 ns rollouts: results (2026-12-10)

**Deviation from the pre-registration: the starts are not identical.**
`long_rollout.py` puts the first start at range start + lag. So the 1 ns
set's starts sit 0–20 frames (0–4 ns) before the 5 ns set's. The sets are
paired by start order, and each is scored against the MD after its own
starts. A 4 ns shift inside a 1 µs window is far below the timescales
compared here.

Paired 1 ns − 5 ns differences come from one bootstrap resample of starts
applied to both sets (`examples/compare_msm_sets.py`, new, MSM lag 200 ns).
RMSF comes from `examples/rmsf_fast_folders.py`, scored on 5 ns frames.

### RMSF (model / paired MD, median over residues)

| | 5 ns scale | 1 ns scale | 1 ns − 5 ns | Pearson r, 5 / 1 ns | Δr |
|---|---|---|---|---|---|
| Chignolin | 0.79 [0.46, 1.56] | 1.01 [0.62, 2.04] | **+0.22** [+0.01, +0.58] | 0.992 / 0.998 | +0.005 [−0.04, +0.05] |
| BBA | 1.14 [1.02, 1.34] | 1.01 [0.92, 1.16] | **−0.13** [−0.26, −0.02] | 0.990 / 0.983 | −0.007 [−0.03, +0.01] |
| NuG2 | 0.85 [0.72, 1.13] | 1.05 [0.83, 1.40] | +0.20 [+0.00, +0.41] | 0.965 / 0.956 | −0.009 [−0.08, +0.05] |

At 1 ns the RMSF scale is 1.0 on all three systems: it rose on Chignolin
and NuG2 and fell on BBA. The profile shape doesn't change.

### MSM kinetics (200 ns lag; model point estimate, then the 1 ns − 5 ns paired difference)

![MD implied timescales; folding and unfolding times, MD vs model at 5 ns and 1 ns steps](figures/msm_fast_folders_steps.png)

Both step sizes on one axis (`examples/plot_msm.py --step both`): 5 ns open circles, 1 ns filled diamonds; intervals resample starts within each set (unpaired). The paired differences are in the table below. 1 ns alone: `figures/msm_fast_folders_1ns.png` (`--step 1`).

| | MD (full) | 5 ns model | 1 ns model | 1 ns − 5 ns |
|---|---|---|---|---|
| **Chignolin** t2 | 0.42 µs | 0.16 | 0.18 | +0.03 [−0.15, +0.09] |
| π_F | 0.79 | 0.94 | 0.88 | **−0.06** [−0.11, −0.01] |
| τ_fold | 0.54 µs | 0.17 | 0.21 | +0.04 [−0.15, +0.11] |
| τ_unfold | 1.99 µs | 2.6 | 1.5 | **−1.1** [−6.3, −0.5] |
| **BBA** t2 | 3.7 µs | 0.80 | 0.81 | +0.01 [−1.16, +0.46] |
| π_F | 0.26 | 0.20 | 0.61 | **+0.41** [+0.14, +0.71] |
| τ_fold | 14 µs | 4.1 | 1.3 | **−2.7** [−13.4, −1.2] |
| τ_unfold | 5.1 µs | 0.99 | 2.1 | +1.1 [−0.1, +8.6] |
| **NuG2** t2 | 17.9 µs | 2.8 | 5.6 | +2.8 [−5.0, +20.0] |
| π_F | 0.56 | 0.93 | 0.55 | −0.37 [−0.69, +0.08] |
| τ_fold | 32 µs | 3.0 | 10.1 | +7.1 [−3.5, +79.8] |
| τ_unfold | 40 µs | 38 | 12.5 | −25 [−327, +504] |

The raw fraction of rollout frames below 2.5 Å, paired 1 ns − 5 ns:

| | 5 ns | 1 ns | paired MD | 1 ns − 5 ns |
|---|---|---|---|---|
| Chignolin | 0.93 | 0.88 | 0.83 | −0.05 [−0.10, +0.01] |
| BBA | 0.030 | 0.088 | 0.034 | **+0.06** [+0.02, +0.10] |
| NuG2 | 0.50 | 0.45 | 0.43 | **−0.05** [−0.11, −0.00] |

Final-frame bond RMS over all trajectories, 5 ns → 1 ns, recomputed from
the saved XTCs (`runs/msm/bond_recompute.json`; XTC rounding to 0.01 Å adds
a few thousandths of an Å):

| | 5 ns | 1 ns | 1 ns − 5 ns |
|---|---|---|---|
| Chignolin | 0.082 Å | 0.084 Å | +0.002 [−0.004, +0.008] |
| BBA | 0.173 Å | 0.168 Å | **−0.005** [−0.010, −0.001] |
| NuG2 | 0.177 Å | 0.178 Å | +0.001 [−0.007, +0.008] |

**Correction.** `long_rollout.py` wrote `final_bond_rms_A` as
`bond_drift[-1].mean()`. `bond_drift` is laid out [trajectory, step], so
that was the *last start's* bond RMS averaged over steps, not the final step
over all starts. It is now fixed, as is the same line in `eval_atlas.py`.
The ATLAS comparisons used `model_bond_rms_A` from `bonded_geometry`, so they
are unaffected.

The figures quoted from that field were close to the corrected ones:
* `bba_1us.md`: 0.175 Å (corrected 0.173 Å);
* `long_rollout_systems.md`: 0.15–0.19 Å for NuG2 (corrected 0.177 Å).

A first draft of this section gave per-seed values from that field.

### Verdicts

| # | prediction | result | verdict |
|---|---|---|---|
| 1 | RMSF scale higher at 1 ns on all three, resolved on ≥ 1 | +0.22 (resolved), −0.13 (resolved, wrong sign), +0.20 (borderline) | **missed**: BBA went down |
| 2 | Pearson r changes by < 0.05 | +0.005, −0.007, −0.009 | **held** |
| 3 | bond RMS higher at 1 ns on all three | +0.002 (null), −0.005 (resolved, lower), +0.001 (null) | **missed**: no system is resolved higher |
| 4 | t2 at 1 ns ≤ at 5 ns, and below MD on all three | all three point estimates slightly higher at 1 ns, all differences unresolved; below MD on all (NuG2's interval reaches 25 µs, above MD's 17.9) | **missed** on the first part, **held** on the second |
| 5 | Chignolin π_F > 0.85 | 0.88 | **held** |

### Reading

**The 5 ns step does not cause the fast barrier crossings.** At 1 ns, t2
is unchanged within error on all three systems. 1/t2 is still 2.3×
(Chignolin), 4.6× (BBA) and 3.2× (NuG2) MD's. The fault is in the model's
kinetics at every step size tried. It is not an artifact of large steps
jumping barriers.

**The step size moves the equilibrium, in system-specific directions.** With
t2 fixed, the balance between folding and unfolding shifts:
* **BBA** folds 3× faster at 1 ns (τ_fold 1.3 vs 4.1 µs; MD 14). It
  over-folds: 8.8% of frames below 2.5 Å against 3.0% at 5 ns and 3.4% for
  the paired MD; π_F 0.61 against MD's 0.26.
* **Chignolin** unfolds faster at 1 ns (τ_unfold 1.5 vs 2.6 µs; MD 2.0),
  so it over-folds a little less (0.88 vs 0.93; MD 0.83).
* **NuG2** has an MSM equilibrium of π_F 0.55 at 1 ns, MD's value
  (0.56); at 5 ns it was 0.93. The difference is not resolved
  (−0.37 [−0.69, +0.08]), but the raw folded fraction moves toward MD's
  (0.45 vs 0.50; MD 0.43, resolved).

Neither step size is uniformly better. 1 ns is closer to MD on NuG2, and
slightly closer on Chignolin's equilibrium. 5 ns is closer on BBA's
equilibrium.

**RMSF over a microsecond tracks how many folding events the rollout
contains, not error compounding.** BBA's RMSF fell at 1 ns even though it
took 5× as many steps. That contradicts the ATLAS mechanism the prediction
was built on. These proteins fold and unfold within the window, so RMSF
mostly measures time spent unfolded. On BBA the 1 ns set sits folded
longer, so its RMSF drops. The ATLAS compounding result (stable folded
chains) does not transfer to fast folders.

**Limits.** One checkpoint per system; 8–16 starts; a single 1 µs per start
and seed. Only paired differences with intervals are claimed.

## Stratified swarm: pre-registration (2026-12-10)

Written before any swarm rollout was run. The smoke test (1 start per state,
4 steps, in the scratchpad) was used only to check the code.

**Why.** The 1 µs sets start from only 8–16 frames, so their intervals are
limited by how few starts there are, and the paired MD can't estimate
anything. A swarm started evenly over the states measures transition
statistics everywhere, and gives MD a matched control.

**Design.** `examples/msm_swarm.py`:
* **Starts.** 3 MD frames drawn at random (seed 0) from each of the 200
  microstates of `runs/msm/<system>/`, among frames with one step of history
  and 500 ns of MD after them. That is about 600 starts per system.
* **Model swarm.** From each start, 100 × 5 ns = 500 ns from the real
  two-frame history. Same checkpoints as above; seed 0 (+ shard index).
* **MD swarm (control).** The real 500 ns after the same starts, at 5 ns.
* **Estimation.** Lags 50 and 200 ns, **primary 200 ns**: sliding counts,
  reversible MLE, the MD's folded PCCA+ set, two-state reading.
* **Intervals.** 95% bootstrap over start microstates; one resample is
  applied to both swarms. Times are compared as the ratio model/MD-swarm,
  populations as the difference.
* **Per state.** The probability of being in the other PCCA+ set one lag
  later, for each start microstate.

**Predictions** (primary lag 200 ns):

0. **Control.** The MD swarm's t2 interval contains the full-MD t2 on all
   three systems (0.42, 3.7, 17.9 µs). If this fails, the design is biased,
   and model results are read only against the MD swarm.
1. **Crossings too fast, now resolved.** Model/MD-swarm t2 ratio interval
   below 1 on all three.
2. **Chignolin.** τ_fold ratio interval below 1; τ_unfold ratio interval
   contains 1.
3. **BBA.** τ_unfold ratio interval below 1.
4. **NuG2.** τ_fold ratio interval below 1.
5. **Where the crossings are.** Per start state, the excess one-lag crossing
   probability (model − MD swarm), averaged over states:
   * Chignolin and NuG2: larger from unfolded states than from folded states;
   * BBA: larger from folded states.
   Over states, the model's crossing probabilities correlate with the MD
   swarm's at r > 0.5: the barrier is in the right place, it is just too
   low.

## Stratified swarm: results (2026-12-10)

![Swarm: per-state crossing, excess crossing on the TICA map, kinetics ratios](figures/msm_swarm.png)

`examples/msm_swarm.py`, outputs `runs/msm_swarm/<system>/summary.json`;
figure `examples/plot_swarm.py`.
* Each system: 600 starts (3 in each of 200 microstates), 500 ns at 5 ns
  steps.
* Wall time on two GPUs: 11 min (Chignolin), 15 min (BBA), 27 min (NuG2).
* Final bond RMS: 0.086, 0.174 and 0.200 Å.
* Lag 200 ns. Intervals: 95%, 300 bootstraps over start states, one resample
  applied to both swarms.

| | Chignolin | BBA | NuG2 |
|---|---|---|---|
| t2, full MD | 0.42 µs | 3.7 µs | 17.9 µs |
| t2, MD swarm | 0.43 [0.38, 0.49] | 2.2 [1.7, 3.6] | 15.5 [8.4, 35.7] |
| t2, model swarm | 0.13 [0.11, 0.15] | 0.44 [0.37, 0.57] | 5.1 [3.8, 7.4] |
| **t2 ratio model / MD swarm** | **0.30** [0.26, 0.37] | **0.20** [0.12, 0.28] | **0.33** [0.15, 0.61] |
| **τ_fold ratio** | **0.26** [0.22, 0.32] | **0.25** [0.11, 0.39] | **0.075** [0.024, 0.15] |
| τ_unfold ratio | 0.76 [0.54, 1.06] | **0.19** [0.11, 0.28] | 3.2 [0.83, 11.1] |
| π_F: full MD / MD swarm / model | 0.79 / 0.77 / 0.91 | 0.27 / 0.13 / 0.10 | 0.56 / 0.21 / 0.92 |
| P(cross in 200 ns), folded-set starts: MD swarm → model | 0.15 → 0.08 | 0.15 → 0.41 | 0.05 → 0.07 |
| P(cross in 200 ns), unfolded-set starts: MD swarm → model | 0.32 → 0.73 | 0.03 → 0.05 | 0.010 → 0.070 |
| per-state crossing, r model vs MD swarm | 0.59 | 0.71 | 0.50 |

Bold: interval excludes 1.

### Verdicts

| # | prediction | result | verdict |
|---|---|---|---|
| 0 | MD-swarm t2 interval contains full-MD t2 | Chignolin 0.43 [0.38, 0.49] vs 0.42; NuG2 15.5 [8.4, 35.7] vs 17.9; BBA 2.2 [1.7, 3.6] vs 3.7 | **held** on Chignolin and NuG2, **missed** on BBA (just outside). Also, populations are biased: see below |
| 1 | t2 ratio interval below 1 on all three | 0.30, 0.20, 0.33, all excluding 1 | **held** |
| 2 | Chignolin τ_fold ratio < 1; τ_unfold ratio contains 1 | 0.26 [0.22, 0.32]; 0.76 [0.54, 1.06] | **held** |
| 3 | BBA τ_unfold ratio < 1 | 0.19 [0.11, 0.28] | **held** |
| 4 | NuG2 τ_fold ratio < 1 | 0.075 [0.024, 0.15] | **held** |
| 5 | excess crossing larger from unfolded states (Chignolin, NuG2) / folded (BBA); per-state r > 0.5 | excess from unfolded vs folded starts: Chignolin +0.41 vs −0.06, NuG2 +0.06 vs +0.02, BBA +0.02 vs +0.27; r 0.59, 0.71, 0.50 | **held**; NuG2's r = 0.502 only just |

### Reading

**The 1 µs results hold with state-resolved intervals.** The model's slowest
relaxation is 3–5× too fast on all three systems:
* **Chignolin** folds 4× too fast and unfolds at about MD's rate.
* **BBA** folds 4× and unfolds 5× too fast.
* **NuG2** folds 13× too fast.

**The barrier is in the right place but too low, on the side that matters
for each system.** Per start state, the model's crossing probabilities track
MD's (r 0.50–0.71). The excess is concentrated in one set:
* **Chignolin:** unfolded states commit to the folded set within 200 ns
  73% of the time, against 32% in MD. Folded states cross *less* than in
  MD (0.08 vs 0.15); the intermediates at IC1 ≈ 0–1 stay folded.
* **BBA:** folded-arm states leave 41% of the time against 15%.
* **NuG2:** unfolded states cross 7× as often (0.070 vs 0.010).

**NuG2's folded state is over-stabilized from both sides.** Part of NuG2's
excess comes from the end-of-trajectory island (36 states, 108 starts).
There the model relaxes to the folded basin, which MD never does in its
last 14 µs. Re-estimated without those starts:
* τ_fold ratio 0.069 [0.017, 0.16], unchanged;
* τ_unfold ratio 6.8 [1.8, 36], now resolved: the model unfolds NuG2 too
  *slowly*;
* π_F 0.96 against 0.20 for the MD swarm.

The 1 µs result (τ_unfold ≈ MD) came from only 16 starts.

**The swarm's populations are biased; its kinetics mostly are not.** The MD
swarm reproduces the full-MD t2 on Chignolin and NuG2 and comes close on BBA.
Its populations, though, are far below the full MD's:
* BBA π_F 0.13 against 0.27;
* NuG2 0.21 against 0.56.

This is the known bias of reversible MLE on short, non-equilibrium
trajectories when the discretization is coarse: the 500 ns swarm
trajectories are much shorter than BBA's and NuG2's folding times. The
model and MD swarms share this bias, because they have the same starts,
length and estimator. So the model/MD-swarm ratios are the comparison; the
swarm's absolute populations are not equilibrium estimates.

**Limits.**
* One checkpoint per system; 5 ns steps only.
* The swarm starts include training frames: the MSM spans the whole
  trajectory, and the models trained on most of it.
* The bias above keeps the swarm's π_F from being read as an equilibrium.

## Stratified swarm at 1 ns steps: pre-registration (2026-12-11)

Written before any 1 ns swarm rollout was run. The smoke test (144 NuG2
starts, 10 steps, in the scratchpad) was used only to check the code and
timing.

**Why.** The 1 ns − 5 ns MSM differences above come from 8–16 starts.
Most are unresolved, and the two sets' starts differ by up to 4 ns. Rerunning
the swarm at 1 ns from the *identical* 600 starts per system gives a paired,
state-resolved comparison of the step size.

**Design.** `examples/msm_swarm.py run --step-ns 1 --steps 500 --starts
runs/msm_swarm/<system>/starts.npy --out runs/msm_swarm_1ns`:
* the same starts, checkpoints, ODE steps (32) and seed as the 5 ns swarm;
  history is one step (1 ns) back;
* the MD swarm is the same 500 ns of MD, now at 1 ns spacing;
* `analyze` as before (lags 50 and 200 ns, **primary 200 ns**), and the new
  `compare` mode: one bootstrap resample of start states (300) applied to
  both swarms. Times are compared as the ratio 1 ns / 5 ns, populations as
  the difference.

5 ns swarm baselines (lag 200 ns, model): t2 0.13 / 0.44 / 5.1 µs;
τ_fold 0.14 / 4.3 / 5.5 µs; τ_unfold 1.4 / 0.49 / 62 µs (Chignolin / BBA /
NuG2).

**Predictions** (primary lag 200 ns):

0. **Spacing control.** The MD swarm at 1 ns spacing against itself at 5 ns
   (same trajectories): the t2 ratio interval contains 1 on all three
   systems. If not, the estimator depends on frame spacing, and step-size
   effects are read only from model/MD-swarm ratios at matched spacing.
1. **Crossings stay too fast.** The 1 ns model/MD-swarm t2 ratio interval is
   below 1 on all three.
2. **The step doesn't set t2.** The paired 1 ns / 5 ns model t2 ratio
   interval contains 1 on all three (the 1 µs result, now with paired starts).
3. **BBA folds faster at 1 ns.** τ_fold ratio 1 ns / 5 ns interval below 1,
   and the fraction of frames below 2.5 Å higher at 1 ns (interval
   excludes 0). This is the 1 µs result: 1.3 vs 4.1 µs, 8.8% vs 3.0%.
4. **Chignolin unfolds faster at 1 ns.** τ_unfold ratio interval below 1
   (1 µs: 1.5 vs 2.6 µs). This is the least certain prediction.
5. **NuG2 folds more slowly at 1 ns.** τ_fold ratio point estimate above 1
   (1 µs: 10.1 vs 3.0 µs, unresolved). Its interval is not predicted to
   exclude 1.
6. **Barrier location unchanged.** Per-state crossing probabilities at 1 ns
   correlate with the MD swarm's at r > 0.5 on all three.
7. **No step effect on bonds.** The final bond RMS differs from 5 ns by
   less than 0.01 Å on every system.

**Cost.** 5× the 5 ns swarm's steps, about 4.5 h on two shared GPUs
(Chignolin, then BBA, then NuG2).

## Zero-shot MSR_cath2 model on these states: pre-registration (2026-12-14)

Written before any MSM of these rollouts was estimated. The rollouts are the
zero-shot set in `docs/msr_cath2_protocol.md`: `runs/zs_msr/<system>/`, the
MSR_cath2 model, 1 µs at 10 ns steps, 3 seeds × 8, 8 and 16 starts. Their RMSD
summaries and traces have already been read:
* no NuG2 start folds or unfolds;
* the one unfolded Chignolin start does not refold;
* folded Chignolin starts loosen to 1.5–3 Å and cross 2.5 Å 5.6 times per µs.

One MD-only fact was checked first. Of the Chignolin microstates with median
RMSD 2.5–3.5 Å, 18 of 22 are in the unfolded PCCA+ set, as are 5 of the 13 at
1.5–2.5 Å.

**Run.**
* `examples/msm_model.py --system <s> runs/zs_msr/<s> --name zs_msr`: the same
  MD microstates and lags (50 and 200 ns), the paired MD at 10 ns spacing, and
  500 bootstraps over starts.
* `examples/compare_msm_sets.py --system <s> runs/<s>_1us runs/zs_msr/<s>`:
  zero-shot − specialist (5 ns), paired by start order (starts up to 5 ns
  apart), one resample applied to both.
* Read at 200 ns, as before.

**Predictions** (200 ns lag):
1. **NuG2 has no folding process.** The pooled zero-shot data give no two-state
   estimate, or fewer than 10% of resamples succeed: no trajectory connects
   the basins.
2. **Chignolin's loosening reads as fast unfolding.** The zero-shot τ_unfold is
   below MD's 1.99 µs and below the specialist's 2.6 µs (point estimates), and
   the paired zero-shot − specialist τ_unfold interval excludes 0.
3. **Chignolin π_F is below MD's 0.79.** The raw folded fraction, 0.72, is
   already known.
4. **BBA is slower than the specialist.** Zero-shot t2 is above the
   specialist's 0.79 µs (point estimate). This is the uncertain one: on the
   specialists, a high RMSD autocorrelation went with too-fast crossings, not
   slow ones (see Verdicts above, prediction 7).

## Zero-shot MSR_cath2 model on these states: results (2026-12-14)

![MD implied timescales; folding and unfolding times, MD vs specialist vs zero-shot](figures/msm_fast_folders_zero_shot.png)

`examples/plot_msm.py --step zs`. Outputs: `runs/msm/<system>/model_zs_msr.json`,
`compare_<system>_1us_<system>.json`, and `runs/msm/zs_msr_vs_paired_md.json`
(zero-shot against its paired MD, with one resample applied to both; computed
by a scratch script that reuses `msm_model.estimate`). Lag 200 ns, bootstrap
over starts, 3 sampling seeds of one model.

| | MD (full) | paired MD (1 µs windows) | specialist | zero-shot | zero-shot − specialist (paired) |
|---|---|---|---|---|---|
| **Chignolin** π_F | 0.79 | 0.78 [0.47, 0.97] | 0.94 | 0.46 [0.11, 0.74] | **−0.48** [−0.83, −0.21] |
| τ_fold | 0.54 µs | 1.0 [0.51, 4.7] | 0.17 | 2.6 [1.1, 21] | **+2.5** [+0.8, +21] |
| τ_unfold | 1.99 µs | 3.6 [2.2, 16] | 2.6 | 2.2 [1.6, 4.2] | −0.39 [−6.4, +0.88] |
| t2 | 0.42 µs | 0.78 [0.48, 2.5] | 0.16 | 1.19 [0.76, 2.6] | **+1.05** [+0.50, +2.4] |
| **BBA** π_F | 0.27 | 0.055 [0.001, 1.0] | 0.20 | 0.015 [0.0001, 0.05] | **−0.18** [−0.37, −0.06] |
| τ_fold | 14 µs | 170 [0.9, 6600] | 4.1 | 205 [74, 29500] | **+205** [+72, +28900] |
| τ_unfold | 5.1 µs | 9.9 [0.5, 311] | 0.99 | 3.1 [1.8, 13.8] | +2.1 [−0.3, +13.3] |
| t2 | 3.7 µs | 9.3 [0.5, 40] | 0.80 | 3.1 [1.8, 13.2] | **+2.3** [+0.2, +12.8] |
| **NuG2** | π_F 0.56, t2 18 µs | no estimate (29/500 resamples) | t2 2.8 µs | **no estimate** (3/500 resamples) | not defined |

Bold: the paired interval excludes 0.

### Verdicts

| # | prediction | result | verdict |
|---|---|---|---|
| 1 | NuG2: no two-state estimate, or < 10% of resamples succeed | none on the pooled data; 3 of 500 resamples | **held** |
| 2 | Chignolin τ_unfold below MD's 1.99 µs and the specialist's 2.6 µs; paired interval excludes 0 | 2.2 µs; paired −0.39 [−6.4, +0.88] | **missed**: above MD, and the paired difference is unresolved |
| 3 | Chignolin π_F below MD's 0.79 | 0.46 [0.11, 0.74] | **held** against the full MD. Against the paired MD, −0.33 [−0.76, +0.23] is unresolved |
| 4 | BBA t2 above the specialist's 0.79 µs | 3.1 µs; paired +2.3 [+0.2, +12.8] | **held** |

### Reading

**The zero-shot model crosses barriers more slowly than the specialists,
resolved on both systems where crossings occur.**
* **Chignolin:** t2 is 7.6× the specialist's and τ_fold 15×.
* **BBA:** t2 is 3.9× the specialist's, and folding is all but gone (τ_fold
  205 µs; the MSM's folded population is 1.5%).
* **NuG2:** no trajectory crosses at all.

This is the "cold" picture from the RMSD and RMSF results
(`docs/msr_cath2_protocol.md`), now at the level of basin-to-basin kinetics.
On the specialists, a high RMSD autocorrelation went with *fast* crossings
(prediction 7 above). On the zero-shot model, slow decorrelation and slow
crossings go together.

**Chignolin's loosening reads as slow folding, not fast unfolding.**
Prediction 2 expected the 1.5–3 Å loosened state, which falls mostly in
unfolded microstates, to show up as frequent unfolding. Instead τ_unfold is
about MD's: 2.2 µs, against 1.99 µs for MD and 2.6 µs for the specialist. The
time to get *back* is 2.6 µs, 4.8× MD's τ_fold. Once a zero-shot trajectory
loosens it lingers: start 5 sits at 2–3 Å for about 600 ns in the RMSD
figure. This also explains the RMSD flicker of 5.6 crossings per µs. The
trajectory hovers near the 2.5 Å RMSD cutoff without changing microstate
basin.

**Whether the zero-shot model is slower than MD itself is not resolved.**
Against the full-MD MSM it looks 2.8× too slow on Chignolin t2. But the
paired MD, the same 1 µs windows estimated the same way, also gives a slower
t2: 0.78 µs against 0.42 µs. This is the short-trajectory bias the swarm
section found. With one resample shared by both, the zero-shot/paired-MD
ratios are:
* Chignolin: t2 1.5 [0.48, 2.9], τ_fold 2.6 [0.42, 15.6];
* BBA: unresolved even for the MD, whose τ_fold is 170 µs [0.9, 6600].

What is resolved is the comparison with the specialist, which had the same
data volume and estimator. The specialists' 3–5× too-fast crossings are not
what the zero-shot model does. Whether it lands near MD or overshoots to too
slow needs the stratified swarm used for the specialists: 600 starts × 500 ns,
about 30 min on 2 GPUs at 10 ns steps.

`compare_msm_sets.py` now reports "no paired MSM difference" when a set has
no two-state estimate, instead of crashing (NuG2 here).

## Zero-shot rollouts on the TICA map (2026-12-14)

![TICA: MD free energy, specialist and zero-shot rollouts on MD's contours](figures/tica_fast_folders_zero_shot.png)

`examples/plot_tica.py project_zs` / `plot_zs`. Rows:
1. MD free energy, the same as the first figure;
2. the specialist 1 µs rollouts, subsampled from 5 ns to 10 ns;
3. the zero-shot MSR_cath2 rollouts, which use 10 ns steps;
4. the zero-shot ATLAS rollouts, also at 10 ns steps (added the same day; see
   below and [`atlas_protocol.md`](atlas_protocol.md)).

The starts are the same frames to within 25 (5 ns), and there are 3 seeds per
start. This was a descriptive plot, not pre-registered.

The panels quote one number: the fraction of frames in bins MD puts above
7 kT or never visits. It has a 95% bootstrap over starts, with seeds pooled
per start. The reference is MD's own 1 µs window after each start at 10 ns
spacing. That reference is biased low, because those frames are part of the
landscape. Differences are paired by start (`runs/zs_msr/tica_coverage.json`).

The histogram grid spans every set drawn. Adding the ATLAS row widened it
and moved the MSR_cath2 numbers by up to 0.7 points from the first version
of this section (Chignolin 30.1% → 29.4%). The table gives the current grid.

| | MD windows | specialist | zero-shot MSR_cath2 | MSR_cath2 − specialist | MSR_cath2 − MD |
|---|---|---|---|---|---|
| Chignolin | 0.6% | 1.0% | 29.4% [23.8, 36.0] | +28.4 [+22.6, +35.0] | +28.7 [+23.2, +35.0] |
| BBA | 0.4% | 3.7% | 2.2% [0.2, 5.6] | −1.5 [−3.8, +1.8] | +1.8 [−0.0, +4.8] |
| NuG2 | 3.6% | 9.6% | 19.0% [9.0, 31.3] | +9.3 [+1.1, +18.6] | +15.4 [+8.1, +24.3] |

**Chignolin's loosening is off MD's landscape.** The RMSD analysis put
almost no zero-shot frames above MD's p99, but in contact space 29% of them
fall where MD has at most 7 kT of support.
* All 8 starts contribute, at 18–50% each.
* The zero-shot folded basin is shifted up from MD's, to IC2 ≈ +0.3 against
  −0.2.
* It smears towards IC2 1–2 between the folded basin and the folded-set
  path, and past MD's low-IC1 edge.
* The loosened states are therefore not the 1.5–3 Å states MD visits on its
  way out. They are a different near-native ensemble with a similar RMSD.
  This fits the size-extrapolation reading: a 10-residue peptide is far below
  the MSR_cath2 training domains.

**BBA stays inside, but does not reach either end.** The zero-shot model's
out-of-landscape fraction is about the specialist's. It fills the unfolded
basin and the middle of the folded arm. It never reaches the deep folded tip
(IC1 < −1.8) or the second unfolded direction along IC2. This matches its
near-zero folded fraction and its 205 µs τ_fold.

**NuG2: the zero-shot model holds the island; the specialist leaves it.**
Starts 14 and 15 begin in the end-of-trajectory island (IC2 ≈ 4), and MD
stays there for the whole 1 µs.
* Fraction of frames at IC2 > 3: zero-shot 95% and 81%; specialist 41% and
  8%.
* Zero-shot frames in the island spread wider than MD's 14 µs of sampling
  there, so 71% and 85% of them count as outside.
  * MD's 7 kT region is thin there, so part of this is the reference, not
    the model.
* The other 14 starts are 1–19% outside. Unfolded starts stay unfolded, with
  no crossing, as the MSM section found.

**Reading.** On this map the zero-shot model is MD-like on BBA's unfolded
side and on NuG2's island. On Chignolin it is not: the loosened state is
the zero-shot model's largest failure here, and RMSD alone hid it.

Single trained model; 8, 8 and 16 starts.

### The ATLAS model on the same map

Row 4. The fraction outside MD's 7 kT, with paired differences:

| | zero-shot ATLAS | ATLAS − MD | ATLAS − MSR_cath2 |
|---|---|---|---|
| Chignolin | 15.0% [13.0, 17.0] | +14.4 [+12.4, +16.4] | −14.4 [−19.5, −10.1] |
| BBA | 0.6% [0.2, 1.0] | +0.2 [−0.2, +0.5] | −1.6 [−4.8, +0.3] |
| NuG2 | 18.5% [10.5, 27.3] | +14.9 [+9.2, +20.6] | −0.5 [−5.3, +4.3] |

* **Chignolin: the ATLAS model unfolds it into MD's unfolded basin.**
  * 82% of its frames are at IC1 > 1, against 21% for the whole MD.
  * The folded basin is nearly empty.
  * It is half as far off the landscape as the MSR_cath2 model. Its outside
    frames (11–19% per start) are the transition region it crosses on the
    way out, not a new near-native state.
* **BBA: as on-landscape as MD's own windows.** It fills the unfolded basin
  and the middle of the folded arm. Like the MSR_cath2 model, it never
  reaches the folded tip or the IC2 arm.
* **NuG2: the ATLAS model leaves the island and slides to the folded basin.**
  * The two island starts keep only 9% and 11% of frames at IC2 > 3. The
    rest fall along IC1 ≈ 0.6–0.8 into the folded basin, a path MD never
    takes in its data.
  * That path accounts for most of the outside fraction (54% and 61% for
    these two starts).
  * The other starts are 0–35% outside. Unfolded starts stay unfolded.

