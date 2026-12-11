# 1 µs rollouts on Chignolin and NuG2, against DESRES

Written before the run (2026-12-04). The BBA version of this test is
[`bba_1us.md`](bba_1us.md); this repeats it on the two other systems that have
trained models. Trp-cage (2JOF) has a prepared trajectory but no trained model,
and training is blocked (see the reproducibility note in
[`scope_and_limits.md`](scope_and_limits.md) §3.4), so it is not included.

**Setup.** `examples/long_rollout.py --system {cln025,nug2}`, the BBA protocol
unchanged: from each start, 200 × 5 ns = 1 µs from the real two-frame history,
seeds 0, 1 and 2. References: the real MD microsecond after each start, sampled
at the model's times, and all held-out MD every 1 ns. CA-RMSD to the native;
folded < 2.5 Å. Intervals are 95% bootstraps over trajectories (model) or
starts (paired MD).

| | Chignolin (CLN025) | NuG2 (Protein G) |
|---|---|---|
| checkpoint | `runs/cln025_flowfull_long/final.pt` (flow_full, 160k steps, seed 0) | `runs/nug2_long/final.pt` (EDM, 40k steps) |
| why | flow_full, like the BBA checkpoint; the 3 seeds and EDM all over-fold alike (~90% vs MD 78%) | the only NuG2 model with converged bond geometry (0.18 Å) |
| held-out MD | tail from frame 481,000 (10.7 µs, 340 K) | the 8 interleaved held-out blocks (8 × 9.2 µs, 350 K) |
| starts | 8, evenly over the tail | 16, two per block |
| native | `data/natives/CLN025_native.pdb` | `NuG2-0.pdb` (a folded structure) |
| trajectories | 24 × 1 µs | 48 × 1 µs |

Chignolin folds and unfolds on a sub-µs timescale, so each microsecond is a
test of the equilibrium. NuG2 folds on ~40 µs, so a microsecond only tests
whether the model stays in the basin it was started in.

## Predictions

**Chignolin.**

* The model over-folds. Its folded fraction is above the held-out MD's (about
  82%), at roughly 88–95%, as at every earlier Chignolin checkpoint
  (`flow-weighting` results: 91.4% [85.4, 97.4] for flow_full).
* So its mean CA-RMSD is below the MD tail's.
* Its RMSD trace is at least as correlated at 5 ns as MD's (lag-1
  autocorrelation model ≥ MD). This is the corrected form of the BBA
  prediction: too-small steps leave the trace *more* correlated.

**NuG2.**

* Pooled folded fraction within 15 points of the held-out MD's (about 47%).
  An earlier 1 µs coverage run gave 54% against 48%, with no valid interval.
* Per start, the model's mean RMSD tracks the paired MD microsecond's:
  Pearson r ≥ 0.8 over the 16 starts.
* No start that is unfolded (mean MD RMSD > 6 Å) folds in the model, and no
  start that is folded throughout in MD (< 2.5 Å for > 90% of it) unfolds
  for longer than 10% of the model microsecond. A 1 µs window is short against
  a 40 µs folding time.
* Lag-1 autocorrelation at 5 ns, model ≥ MD, for the same reason as above
  (NuG2's lag response is 67%).

## Results (2026-12-04)

Intervals: 95% bootstrap over trajectories (model), starts (paired MD), or
starts with seeds averaged (paired differences). "Paired MD folded" uses the
MD microsecond every 0.2 ns.

### Chignolin

![Chignolin CA-RMSD traces and distributions](figures/cln025_1us_rmsd.png)

| | model, 24 × 1 µs | MD, paired 8 × 1 µs | MD, held-out tail | prediction | verdict |
|---|---|---|---|---|---|
| folded (< 2.5 Å) | 92.6% [88.6, 96.3] | 83.5% [65.8, 97.8] | 81.6% | above MD, 88–95% | **held** |
| mean CA-RMSD | 1.23 Å [1.08, 1.39] | 1.65 Å [1.02, 2.44] | 1.73 Å | below the tail's | **held** |
| paired model − MD mean RMSD | −0.43 Å [−1.26, 0.24] | — | — | — | — |
| RMSD lag-1 autocorrelation at 5 ns | 0.46 [0.33, 0.60] | 0.42 [0.13, 0.70] | — | model ≥ MD | held on the point estimate; paired +0.04 [−0.21, 0.30], **not resolved** |
| frames inside MD's 1st–99th percentile band | 98.7% | — | — | — | — |

Quantiles (5/25/50/75/95%): MD tail 0.65/0.85/0.98/1.19/6.06 Å, model
0.63/0.83/0.95/1.09/4.02 Å. The folded basin itself is right, with the same
peak at 0.95 Å. The excess is all in the time spent outside it: 7.4%
[3.7, 11.4] of model frames are above 2.5 Å against 18.4% for MD.

**The over-folding is fast refolding, not rare unfolding.** At the same 5 ns
sampling, the model leaves the folded basin about as often as MD (1.21 [0.75,
1.71] against 1.50 [0.50, 2.62] events per µs). Its excursions are shorter:
mean 56 ns (n = 32) against 100 ns (n = 13), medians 40 against 65 ns. Starts
6 and 7 show it best. MD spends about half of those microseconds unfolded, and
the model stays folded in 5 of 6 trajectories. This needs more MD excursions
than 13 before it counts as a result. It matches the ~90% folded fraction found
at every Chignolin checkpoint and with both training recipes.

### NuG2

![NuG2 CA-RMSD traces and distributions](figures/nug2_1us_rmsd.png)

| | model, 48 × 1 µs | MD, paired 16 × 1 µs | MD, 8 held-out blocks | prediction | verdict |
|---|---|---|---|---|---|
| folded (< 2.5 Å) | 50.3% [38.4, 62.0] | 43.0% [21.9, 64.3] | 47.1% | within 15 pts of MD | **held** |
| mean CA-RMSD | 4.70 Å [3.70, 5.75] | 5.39 Å [3.37, 7.55] | 4.73 Å | — | — |
| per-start mean RMSD, model vs paired MD | Pearson r = 0.989 | — | — | r ≥ 0.8 | **held** |
| unfolded starts (MD > 6 Å) that fold | 1 of 18 trajectories | — | — | none | **missed** (one) |
| folded-throughout starts that spend > 10% above 2.5 Å | 5 of 12 trajectories | — | — | none | **missed** as written; see below |
| RMSD lag-1 autocorrelation at 5 ns | 0.74 [0.67, 0.81] | 0.59 [0.50, 0.67] | — | model ≥ MD | **held**; paired +0.15 [0.07, 0.23] |
| frames inside MD's 1st–99th percentile band | 98.8% | — | — | — | — |

Quantiles (5/25/50/75/95%): MD blocks 1.18/1.70/2.69/8.60/11.96 Å, model
1.19/1.66/2.48/8.20/11.13 Å. Bond RMS at the end 0.15–0.19 Å, as before (corrected 2026-12-10: per seed
that was the last start's step-averaged value; the final step over all 48
trajectories is 0.177 Å, see [`msm.md`](msm.md)). No
drift: 4.84 Å over the first 50 ns, 4.70 Å after.

**The model stays in the basin it starts in, with two exceptions.**

* *Unfolded starts.* In 17 of 18 trajectories from the six unfolded starts,
  the model stays unfolded. The exception is start 10, seed 2, which reaches
  1.5 Å at 335 ns. MD never folds from any of those starts in its microsecond.
* *Folded starts.* The 12 trajectories from the four starts that stay folded in
  MD never leave the folded basin: at most 3% of frames are above 4 Å, and
  the maximum is 4.7 Å against MD's 5.0. But 5 of the 12 spend more than 10% of
  frames between 2.5 and 4 Å, against at most 7% for MD. That is wider
  near-native breathing, not unfolding. The threshold in the prediction was set
  too tight to tell the two apart, and it is recorded as missed.

**Unfolded states are too compact.** From the six unfolded starts the model's
mean RMSD is 9.1 Å against MD's 10.8, a paired difference of −1.7
[−2.5, −0.9]. Its fluctuation within a trajectory is about the same (SD 1.7
against 1.8 Å). From all other starts the paired difference is −0.08
[−0.27, 0.09]. The histogram shows the same thing: the model's unfolded peak
sits at about 8 Å, against MD's at about 10. So the pooled −0.69
[−1.24, −0.23] comes entirely from unfolded states.

**Partly-native starts fold.** Starts 14 and 15 come from the block where MD is
near native (3.1–3.4 Å) but never below 2.5 Å. There the model is 10–84%
folded. This is the "block 8" over-folding seen in the earlier coverage run,
now on 6 trajectories.

### Across the three systems

| | BBA | Chignolin | NuG2 |
|---|---|---|---|
| folded, model vs held-out MD | 3.0% vs 3.8% | 92.6% vs 81.6% | 50.3% vs 47.1% |
| mean CA-RMSD, model vs held-out MD | 7.36 vs 7.17 Å | 1.23 vs 1.73 Å | 4.70 vs 4.73 Å |
| lag-1 autocorrelation, paired model − MD | +0.10 [0.02, 0.19] | +0.04 [−0.21, 0.30] | +0.15 [0.07, 0.23] |

The equilibrium RMSD distribution matches on BBA and NuG2. Chignolin
over-folds, as every Chignolin checkpoint has. The RMSD trace changes more
slowly than MD's on all three; that is resolved on BBA and NuG2. This is what a
lag response below 100% predicts.

Files: `runs/{cln025,nug2}_1us/seed{0,1,2}/` (`rmsd.npz`, `summary.json`, and
each rollout as `model_start<k>.xtc` with `topology_heavy.pdb`).
