# BBA (1FME): 1 µs model rollouts against the DESRES trajectory

Written before the run (2026-12-02).

**Setup.** `examples/bba_long_rollout.py`, checkpoint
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
