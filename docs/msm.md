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
