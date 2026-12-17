# Sampling efficiency against pure MD

What a learned MD accelerator is *for* is producing statistically independent
configurations more cheaply than running the simulation. This measures that, on
BBA (1FME), with both sides on the same H100 and the same shared load.

**Summary: raw throughput is a 2,700-22,000x win, independent-sample throughput
a 2,300-19,000x win, and neither number should be quoted without the caveats in
section 4 -- the samples may not be valid, most chains stop being physical
before 22 us, and this system can never repay what it cost to train.**

An earlier version of this document reported 2.7-22x and 74-605x. Both were
wrong, for two independent reasons that happened to push in opposite
directions: the emulator throughput column was in us/day but labelled ns/day
while the MD rows were genuinely ns/day, and the decorrelation times were
compared at different series lengths. Sections 1 and 2 give the corrected
measurements.

---

## 1. Throughput

Emulator, measured end to end including the canonicalization and the ODE:

| configuration | s / frame | us / day |
| --- | --- | --- |
| 1 replica, 32 ODE steps | 0.918 | 471 |
| 8 replicas, 32 ODE steps | 0.129 | 3,336 |
| 32 replicas, 32 ODE steps | 0.053 | 8,076 |
| 32 replicas, 16 ODE steps | 0.028 | 15,706 |
| 32 replicas, + steric guidance | 0.057 | 7,593 |

Each frame is one 5 ns step, so throughput is `5 ns / (s per frame)`, which for
0.129 s/frame is 3,349,000 ns/day -- **microseconds** per day, not nanoseconds.
The column was previously labelled ns/day and compared directly against MD rows
that really are ns/day, which understated the emulator by a factor of 1,000.
An independent timing of the 8-replica configuration gives 0.136 s/frame
(3,176 us/day), confirming the column.

Batching across replicas is where the speed is: a single chain wastes the GPU.
Steric guidance costs 6%.

Real MD, same GPU, 4 fs timestep with H-bond constraints and hydrogen mass
repartitioning:

| | atoms | ns / day | us / day |
| --- | --- | --- | --- |
| implicit solvent (OBC2) | 504 | 2,942 | 2.94 |
| explicit solvent (TIP3P, PME) | 13,039 | 359 | 0.36 |

The reference trajectory is explicit solvent, so that is the like-for-like
baseline; the implicit figure is the harder target and is kept as the
conservative one. In the same units as the table above, the emulator at 32
replicas wins on raw simulated time by **2,700x** against implicit MD and
**22,000x** against explicit. That is the expected shape of the method -- one
network call advances 5 ns, against a 4 fs MD timestep -- and the previous
2.7x/22x was the unit error, not a measurement.

That is far below the headline numbers this class of method usually reports,
for a mundane reason: BBA has 504 atoms, and MD is extremely fast on 504 atoms.
A 132M-parameter forward pass costs what it costs regardless. The comparison
becomes more favourable as the system grows, and explicit solvent is where MD's
cost actually lives.

## 2. Decorrelation

Simulated nanoseconds are not the currency; independent configurations are.
Integrated autocorrelation time of the C-alpha RMSD to native, both series
sampled at 5 ns, both through
[`md_operator.kinetics`](../src/md_operator/kinetics.py):

| | series length | tau_int |
| --- | --- | --- |
| MD (held-out) | 22.3 us | **796 ns** |
| emulator (4 surviving chains) | 22.3 us | **953 ns** (range 249-1,544) |

**The emulator does not decorrelate faster.** If anything it is slightly
slower, at 0.84x MD's rate.

An earlier version of this section reported a **27x** speed-up, from an
emulator tau of 66 ns on 1.5 us chains against an MD tau of 1,775 ns on
22.3 us. A windowed estimator cannot report a tau larger than a modest
fraction of the series it is given, so 1.5 us chains could not have produced a
number near 1,775 ns whatever the model did. Re-estimating MD on 1.5 us slices
of its *own* trajectory settles it:

| window | MD | emulator | ratio |
| --- | --- | --- | --- |
| 1.5 us | 46 ns | 56 ns | 0.83x |
| 3.0 us | 112 ns | 106 ns | 1.06x |
| 5.0 us | 155 ns | 190 ns | 0.81x |
| 9.4 us | 548 ns | 347 ns | 1.58x |
| 22.3 us | 796 ns | 953 ns | 0.84x |

At every matched length the ratio is between 0.8x and 1.6x. The 27x was the
length mismatch and nothing else. (The old 1,775 ns does not reproduce under
either Sokal convention; this estimator gives 796 ns, and a 2x stricter window
gives 579 ns.)

Two things follow. The claim that the model has a flatter landscape that
crosses barriers faster is **not supported** by this measurement -- whatever
the compressed drift in [`specialist_runs.md`](specialist_runs.md) reflects, it does not show up as faster
decorrelation. And neither side's tau is solidly resolved: at 22.3 us, tau is
3.6% of the MD series and 4.3% of the emulator's, both above the ~2% point
where a windowed estimate stops being trustworthy. Treat the 0.84x as "no
detectable difference", not as a measured ratio.

## 3. Independent samples per day

Now with both corrections applied -- throughput in consistent units, tau
measured at matched length:

| method | us/day | tau (ns) | independent / day |
| --- | --- | --- | --- |
| MD, explicit solvent | 0.36 | 796 | 0.45 |
| MD, implicit solvent | 2.94 | 796 | 3.7 |
| emulator, 8 replicas | 3,336 | 953 | 3,500 |
| emulator, 32 replicas | 8,076 | 953 | 8,474 |
| emulator, 32 rep / 16 ODE steps | 15,706 | 953 | 16,480 |

| | vs explicit MD | vs implicit MD |
| --- | --- | --- |
| emulator, 8 replicas | 7,800x | 950x |
| emulator, 32 replicas | **18,800x** | **2,300x** |
| emulator, 32 rep / 16 ODE | 36,500x | 4,500x |

The previous version of this table read 605x against explicit MD. The two
errors moved it in opposite directions -- the unit error understated by
1,000x, the tau error overstated by about 14x -- so the corrected figure is
larger, not smaller. It is still not a number to quote on its own; see
section 4, and in particular the chains that stop being physical.

## 4. Three reasons not to quote those numbers on their own

**The samples are not verified to be from the right distribution.** Faster
decorrelation is a feature of an enhanced-sampling method *only if* the
stationary distribution is preserved. Here it is not established: the folded
population sits 1.8 sigma from MD's (not significant, but not verified either),
the lag response reaches 79% of what the data shows (95% CI 65-94%), and
nothing in a flow-matching
objective constrains the stationary measure at all. An "independent sample"
from a subtly wrong distribution is not worth 1/18,800th of an MD sample; it
may be worth nothing.

**Most chains stop being physical well before 22 us.** Of 8 chains run to
22.3 us at a 5 ns lag, 4 left the physical range (C-alpha RMSD to native above
20 A), the earliest at 9.4 us; 2 of those reached mean RMSDs of 102 and 132 A,
which is not a conformation but a disintegrated chain. The decorrelation
numbers in section 2 use only the 4 survivors, which biases them toward the
well-behaved chains. Earlier rollout testing went to 50 steps (250 ns) and saw
none of this. Sustained sampling at this horizon needs restarts, a stability
criterion, or both, and the per-day figures above assume a chain that keeps
running.

Note that the kinetics claim has changed. This document previously said the
kinetics were wrong by the 27x decorrelation factor; that factor was an
artifact, so no such statement is supported. Nothing here establishes that the
kinetics are *right* either -- the lag response is 79% of MD's and the
emulator's tau is not resolved to better than a factor of ~2.

**This system can never repay its training cost.** The 222.9 us of MD behind the
model would take about **621 GPU-days** to generate at explicit-solvent rates,
and contains roughly **280** independent configurations (222.9 us at a tau of
796 ns). The emulator produces ~8,500 per day -- but they are draws from a
model fitted to those 280, and no
amount of sampling extracts more independent information than the training data
contained. For a system whose MD you already have, the emulator cannot tell you
anything new -- and the throughput correction in section 1, which makes the
emulator look far faster, does not change this at all.

The efficiency argument therefore only closes if the model **transfers** to
systems it was not trained on, so that one training investment amortizes across
many targets. That is exactly the capability
[`scope_and_limits.md`](scope_and_limits.md) section 3.3 identifies as beyond
current published results, which are for 2-4 residue peptides.

## 5. What would make this a real measurement

* Establish that the sampled ensemble is correct, against an observable with
  better statistics than a folded-population fraction on a marginally stable
  miniprotein.
* Repeat on a larger system in explicit solvent, where MD's cost is real and the
  network's is amortized over more atoms.
* Measure on a held-out *system*, not a held-out slice of the same trajectory.

## Reproducing

Decorrelation: `md_operator.kinetics.integrated_autocorrelation_time` and
`matched_length_tau` on the C-alpha RMSD-to-native series at 5 ns, saved in
`runs/lagresp/`. Always compare at matched series length -- `matched_length_tau`
exists so that is the easy thing to do.

MD baselines: `LangevinMiddleIntegrator`, 4 fs with `HBonds` and heavy
hydrogens, 325 K, after a 2,000-step warmup. The figures in the tables are from
the original CUDA runs. They could not be re-measured here -- this environment's
OpenMM exposes only `Reference`, `CPU` and `OpenCL`, no CUDA platform -- so they
were checked on OpenCL instead: 2,319 ns/day implicit and 586 ns/day explicit
(a smaller 9,670-atom box). Same order, consistent with OpenCL being slower
than CUDA, which is enough to confirm the MD rows are ns/day and the emulator
rows are not.

Both sides ran on the same shared GPU, so absolute numbers are conservative and
the ratios are the meaningful part.
