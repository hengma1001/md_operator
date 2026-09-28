# Sampling efficiency against pure MD

What a learned MD accelerator is *for* is producing statistically independent
configurations more cheaply than running the simulation. This measures that, on
BBA (1FME), with both sides on the same H100 and the same shared load.

**Summary: raw throughput is a 2.7-22x win, independent-sample throughput looks
like a 74-605x win, and neither number should be quoted without the two caveats
in section 4 -- one of which says the samples may not be valid, and the other
that this system can never repay what it cost to train.**

---

## 1. Throughput

Emulator, measured end to end including the canonicalization and the ODE:

| configuration | s / frame | ns / day |
| --- | --- | --- |
| 1 replica, 32 ODE steps | 0.918 | 471 |
| 8 replicas, 32 ODE steps | 0.129 | 3,336 |
| 32 replicas, 32 ODE steps | 0.053 | 8,076 |
| 32 replicas, 16 ODE steps | 0.028 | 15,706 |
| 32 replicas, + steric guidance | 0.057 | 7,593 |

Each frame is one 5 ns step, so throughput is `5 ns / (s per frame)`. Batching
across replicas is where the speed is: a single chain wastes the GPU. Steric
guidance costs 6%.

Real MD, same GPU, 4 fs timestep with H-bond constraints and hydrogen mass
repartitioning:

| | atoms | ns / day |
| --- | --- | --- |
| implicit solvent (OBC2) | 504 | 2,942 |
| explicit solvent (TIP3P, PME) | 13,039 | 359 |

The reference trajectory is explicit solvent, so that is the like-for-like
baseline; the implicit figure is the harder target and is kept as the
conservative one. On raw simulated time the emulator wins by **2.7x** against
implicit MD and **22x** against explicit.

That is far below the headline numbers this class of method usually reports,
for a mundane reason: BBA has 504 atoms, and MD is extremely fast on 504 atoms.
A 132M-parameter forward pass costs what it costs regardless. The comparison
becomes more favourable as the system grows, and explicit solvent is where MD's
cost actually lives.

## 2. Decorrelation

Simulated nanoseconds are not the currency; independent configurations are.
Integrated autocorrelation time of the C-alpha RMSD to native, both series
sampled at 5 ns:

| | tau_int |
| --- | --- |
| MD (held-out 22.3 us) | **1,775 ns** |
| emulator (8 chains x 1.5 us) | **66 ns** |

The emulator decorrelates **27x faster per unit simulated time**. Per-replica
values run 30-260 ns, so the effect is large compared to its spread.

This is the same finding as the compressed drift reported in the README, seen
from another angle: the model's restoring force toward the population mode is
about half of MD's, which is a flatter free-energy landscape, which crosses
barriers faster.

## 3. Independent samples per day

| method | ns/day | tau (ns) | independent / day |
| --- | --- | --- | --- |
| MD, explicit solvent | 359 | 1,775 | 0.20 |
| MD, implicit solvent | 2,942 | 1,775 | 1.66 |
| emulator, 8 replicas | 3,336 | 66 | 50.6 |
| emulator, 32 replicas | 8,076 | 66 | 122.4 |
| emulator, 32 rep / 16 ODE steps | 15,706 | 66 | 238.0 |

| | vs explicit MD | vs implicit MD |
| --- | --- | --- |
| emulator, 8 replicas | 250x | 30x |
| emulator, 32 replicas | **605x** | **74x** |
| emulator, 32 rep / 16 ODE | 1,176x | 144x |

## 4. Two reasons not to quote those numbers on their own

**The samples are not verified to be from the right distribution.** Faster
decorrelation is a feature of an enhanced-sampling method *only if* the
stationary distribution is preserved. Here it is not established: the folded
population sits 1.8 sigma from MD's (not significant, but not verified either),
the lag response reaches 79% of what the data shows (95% CI 65-94%), and
nothing in a flow-matching
objective constrains the stationary measure at all. An "independent sample" from
a subtly wrong distribution is not worth 1/605th of an MD sample; it may be
worth nothing.

The same 27x also means **the kinetics are wrong**. Any rate, barrier or
timescale read off these trajectories would be out by roughly that factor. The
speedup, if real, is thermodynamic only.

**This system can never repay its training cost.** The 222.9 us of MD behind the
model would take about **621 GPU-days** to generate at explicit-solvent rates,
and contains roughly **126** independent configurations. The emulator produces
~122 per day -- but they are draws from a model fitted to those 126, and no
amount of sampling extracts more independent information than the training data
contained. For a system whose MD you already have, the emulator cannot tell you
anything new.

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

Throughput and decorrelation come from the scripts in this repository's history;
the MD baselines are OpenMM 8.4 on CUDA, `LangevinMiddleIntegrator`, 4 fs with
`HBonds` + 1.5 amu hydrogen mass, 325 K, 20,000 steps after a 2,000-step warmup.
Both sides ran on the same shared GPU, so absolute numbers are conservative and
the ratios are the meaningful part.
