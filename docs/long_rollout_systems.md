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

## Results

(to be filled in after the run)
