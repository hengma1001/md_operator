# BBA (1FME): 1 µs model rollouts against the DESRES trajectory

Written before the run (2026-12-02).

**Setup.** `examples/bba_long_rollout.py` (since renamed `examples/long_rollout.py`), checkpoint
`runs/flowab_40000/flow_full_s0/final.pt` (flow_full, 40k steps; chosen
because its 1 µs coverage was the closest to MD of the BBA checkpoints: mean
CA-RMSD 7.07 vs 7.24 Å, folded 3.3% vs 3.5%; EDM and the 5-epoch run
over-fold at 18% and 27%). 8 starts evenly spaced in the held-out tail
(frame 1,003,000 on, 22.3 µs), each rolled out 200 × 5 ns = 1 µs from the real
history, seeds 0, 1 and 2 (24 model microseconds). References: the real MD
microsecond after each start, sampled at the model's times, and the whole
held-out tail. CA-RMSD to experimental 1FME; folded < 2.5 Å.

**Predictions.**

* Mean CA-RMSD within 0.5 Å of the held-out tail's (~7.2 Å).
* Folded fraction 1–10% (MD tail ~3.8%); intervals over starts are wide,
  because a 1 µs window is short against BBA's ~µs-scale folding.
* Paired by start, the model − MD mean RMSD interval includes 0.
* The RMSD trace decorrelates at least as fast as MD's at 5 ns (lag-1
  autocorrelation no higher than MD's), since flow_full's lag response is
  ~75% of MD's: steps that are too small would *raise* it, so a model value
  well above MD's would contradict that.

## Results (2026-12-02)

![CA-RMSD traces and distributions](figures/bba_1us_rmsd.png)

24 model microseconds (8 starts × 3 seeds), 8 paired MD microseconds, and the
held-out MD tail (22.3 µs, every 1 ns). Intervals: 95% bootstrap over
trajectories (model) or starts (paired MD).

| | model, 24 × 1 µs | MD, paired 8 × 1 µs | MD, held-out tail | prediction | verdict |
|---|---|---|---|---|---|
| mean CA-RMSD to 1FME | 7.36 Å [6.69, 7.95] | 6.96 Å [5.63, 8.09] | 7.17 Å | within 0.5 Å of the tail | held (+0.19) |
| folded (< 2.5 Å) | 3.0% [0.8, 5.8] | 3.1% [0.0, 7.6] | 3.8% | 1–10% | held |
| paired model − MD mean RMSD, per start | +0.41 Å [−0.17, 0.96] | — | — | interval includes 0 | held |
| RMSD lag-1 autocorrelation at 5 ns | 0.76 [0.72, 0.80] | 0.67 [0.56, 0.77] | — | model ≤ MD | **missed**; paired +0.10 [0.02, 0.19] |
| frames inside MD's 1st–99th percentile band | 98.2% | — | — | — | — |
| trajectories that ever reach < 2.5 Å | 9 of 24 | 3 of 8 (every 0.2 ns) | — | — | — |

Quantiles (5/25/50/75/95%) of CA-RMSD: MD tail 2.70/5.62/7.59/8.80/10.54 Å,
model 2.79/5.88/7.77/9.02/10.83 Å. Bond RMS at the end of the rollouts
0.175 Å, the same as this checkpoint's earlier figure. (Corrected 2026-12-10:
that field was the last start's step-averaged value; the final step over all
24 trajectories is 0.173 Å. See [`msm.md`](msm.md).) No drift: mean RMSD
over the first 50 ns 7.27 Å, after it 7.37 Å.

**The equilibrium matches.** Over a microsecond the model lands in the same
place as the DESRES trajectory: the whole CA-RMSD distribution, not only its
mean, is within about 0.2–0.3 Å at every quantile, and the folded fraction is
3.0% against 3.8%.

**The dynamics are slower, and the prediction about them had its reasoning
backwards.** The RMSD trace decorrelates more slowly than MD's at 5 ns (0.76
vs 0.67, paired +0.10 [0.02, 0.19]). That is what this checkpoint's lag
response (about 75% of MD's) predicts: steps that are too small leave the
trace more correlated. The pre-registered reasoning stated that link and then
drew the inequality the wrong way round. The prediction is recorded as
missed; the result agrees with the known lag deficit.

**One thing to check, from two starts only.** Starts 1 and 2 begin near the
folded state. There MD stays below 6 Å for 105 and 720 ns, and the model
leaves after 5–600 ns depending on the seed (start 2: 90–295 ns against MD's
720 ns). Yet across all frames the near-native population (< 4 Å) matches:
model 13.2%, MD 12.5%. Two starts cannot separate "the model's near-native
dwell times are too short" from chance. Dwell-time statistics from many
near-native starts would.

Files: `runs/bba_1us/seed{0,1,2}/` (`rmsd.npz`, `summary.json`, and each
rollout as `model_start<k>.xtc` with `topology_heavy.pdb`).
