# The single-system runs: BBA (1FME) and Chignolin (CLN025)

The first models this project trained: one system each, scored on held-out
*time* of that system. They are what the transferable runs
([`atlas_protocol.md`](atlas_protocol.md),
[`msr_cath2_protocol.md`](msr_cath2_protocol.md)) were built on, and what the
microsecond evaluations rescore.

Moved here from the README on 2026-12-17, unchanged. Two things in it have
since been measured better, and the newer measurement wins where they disagree:

* **Rollout length.** The rollouts below are 50 steps (250 ns). One-microsecond
  rollouts of these same systems, against the DESRES trajectories, are in
  [`bba_1us.md`](bba_1us.md) and
  [`long_rollout_systems.md`](long_rollout_systems.md).
* **Kinetics.** "The sampled ensemble is not measurably off" survives at
  microsecond length for BBA and NuG2, but it is a statement about the
  equilibrium distribution only. The Markov state models in [`msm.md`](msm.md)
  resolve the rates, and those are 3-5x too fast on all three systems.

The autocast bug that invalidated the four runs before these is written up in
[`training_scheme.md`](training_scheme.md) section 8.

---

## A worked run: BBA (DESRES 1FME)

`examples/train_bba_1fme.yaml` trains on 222.9 us of reversible BBA folding
(1.114M frames at 200 ps, 251 heavy atoms), holding out the last 10% as a
contiguous block of time. 20000 steps at batch 32 takes **38 minutes on one
H100**. Prepare the data with `examples/prepare_folding_traj.py`, score with
`examples/eval_bba.py`.

Why this dataset: it removes two of the three structural limits in
[`scope_and_limits.md`](scope_and_limits.md) -- one system, so no
demand for cross-fold transferability, and enough sampling that the displacement
curve actually saturates (2.80 A at 0.2 ns -> 7.58 A at 25 ns -> 9.53 A at
2 us), where mdCATH was still climbing at its longest lag.

Scored on the held-out 22.3 us, at lags from 0.2 to 125 ns:

| metric | model | MD | note |
| --- | --- | --- | --- |
| lag response, 0.2 -> 125 ns | x2.49 [2.28, 2.71] | x2.91 [2.56, 3.30] | 78% of the required response, 95% CI 61-100% |
| bond RMS | 0.131 A | 0.046 A | isotropic control: 6.60 A |
| closest non-bonded pair | 1.29 A | 2.58 A | 48 starts; the fraction below 2.6 A saturates for both |
| per-atom mobility, pearson | 0.963 [0.955, 0.969] | 1.0 | 48 starts, CI over atoms; still rising with sampling |
| rollout bond RMS, 50 x 5 ns | 0.123 -> 0.128 A | 0.046 A | flat across the rollout |
| rollout RMSD, 50 x 5 ns | 3.44 -> 7.54 A | 7.44 A | |
| coverage inside MD's p1-p99 band | 94% [92, 95] | 100% | CA-RMSD to native, 50-step burn-in |

The mobility figure is sample-size limited rather than converged -- it reads
0.815 at 6 start points and 0.992 at 192 -- because both profiles it correlates
are RMS estimates over those starts. Always quote it with its start count.

The rollout is **stable** in the sense that matters for an autoregressive
emulator: bond geometry does not degrade across 50 steps, and the trajectory
lands within a few Angstrom of where MD lands over the same 250 ns.

But **the structures are not physically valid**, and bond RMS is too narrow a
metric to have shown it. Scored against an independent criterion the model
never saw -- an amber14/OBC2 single-point energy with hydrogens rebuilt
identically for both sets -- model frames sit at a median **+97,800 kJ/mol**
against MD's **-5,600**. Decomposed by force term (medians, kJ/mol):

| | nonbonded | bonds | angles | torsions |
| --- | --- | --- | --- | --- |
| MD | -4265 | 443 | 484 | 1336 |
| model | 88967 | 6585 | 3252 | 1944 |
| gap | **+93232** | +6143 | +2768 | +608 |

**93% of the gap is steric clashes.** The closest non-bonded heavy-atom pair is
1.40 A in a typical model frame against 2.63 A in MD -- shorter than a covalent
bond, i.e. atoms sitting inside one another. Bond RMS cannot see this, because
bonded *neighbours* are fine; it is the non-bonded pairs that collide. Use
`steric_clashes` alongside `bonded_geometry`, never `bonded_geometry` alone.

A `clash_weight` term aimed at this **did not work**, for a reason worth
knowing: it acts on the `x0` prediction, which is a posterior *mean* and so is
smooth, while the clashes live in the *sample*. Measured on a trained model, the
penalty reads 0.0096 on the `x0` prediction at the training median noise level
and 0.0332 on the ODE sample. Training drove it down 11x and changed nothing
that matters. See [`training_scheme.md`](training_scheme.md) section 8.

### The same term as sampling-time guidance does work

Applying that identical penalty as a gradient correction *during the ODE*
([`md_operator.guidance`](../src/md_operator/guidance.py)) fixes what training
could not, without retraining anything:

| | no guidance | **+ guidance** | MD |
| --- | --- | --- | --- |
| closest non-bonded pair | 1.26 A | **2.26 A** | 2.63 A |
| amber14 energy, median | +97,813 | **+6,008** | -5,610 |
| frames outside a possible energy range | 21/40 | **0/40** | 0/40 |
| nonbonded term | +88,966 | **-1,950** | -4,288 |

A 16x energy reduction, and no frame is physically impossible any more. It is
also **free**: every dynamics metric is unchanged within noise -- lag response
x1.774 to x1.777, mobility r 0.805 to 0.805, rollout RMSD 8.15 to 8.27 A,
coverage 93.6% to 93.3%. (Those lag-response figures use the 8-start estimator
that the absolute numbers above correct; the comparison here is paired over the
same starts and seeds, so the difference is meaningful even though the level is
not.)

Turn it on with `--guidance-strength 0.05` in `examples/eval_bba.py`, or pass
`guidance_spec=` to `propagate`/`rollout`.

What remained after guidance was no longer sterics: bonds +6,123 and angles
+2,696 against nonbonded +2,338. Those are stiff, local degrees of freedom, so
rather than hand-build bond and angle terms
[`md_operator.forcefield`](../src/md_operator/forcefield.py) hands the job to the
force field itself -- hydrogens rebuilt per structure, heavy atoms harmonically
restrained to where the model put them, a short minimization:

| frames | before | after | moved | unrecoverable |
| --- | --- | --- | --- | --- |
| MD | -5,674 | -6,834 | 0.20 A | 0/12 |
| model, unguided | +16,111 | -6,633 | 0.40 A | **2/12** |
| model, guided | +5,981 | **-6,648** | 0.43 A | **0/12** |

Refined model structures land within ~190 kJ/mol of refined MD, having moved
less than half an Angstrom, and every force term matches (bonds ~90, angles
~180, torsions ~1,220). So the generated conformations are sound; what they
carried was local strain, and it is removable.

The control matters for reading this. Refinement is the workhorse -- it rescues
unguided frames nearly as well. Guidance's contribution is **robustness**: one
unguided frame in six is too broken for the minimizer to recover, against none
when guided. Use both.

Refinement costs seconds per frame, so it is a post-generation step
(`refine_frames`), not something to run inside the sampling loop. It needs
`pip install 'md-operator[forcefield]'`.

This is guidance, not a Metropolis correction: it biases sampling toward low
energy with no claim to target Boltzmann exactly. That remains out of reach for
a flow-matching model, which has no tractable proposal density.

Two things are still wrong, and they are different in kind.

**The lag response is 79% of what it should be** (95% CI 65-94%). It does not
saturate -- an earlier version of this section said it did, on an
under-sampled measurement -- it under-responds by a widening margin:

| lag | model | MD | model / MD |
| --- | --- | --- | --- |
| 0.2 ns | 2.81 A | 2.84 A | 0.99 |
| 1 ns | 3.76 A | 3.81 A | 0.99 |
| 5 ns | 5.06 A | 5.31 A | 0.95 |
| 25 ns | 6.16 A | 7.18 A | 0.86 |
| 125 ns | 7.21 A | 8.00 A | 0.90 |

It has learned that longer means further, and tracks MD almost exactly to 1 ns;
past that it moves too little, though it is still growing at the longest lag
measured. 48 start points per lag, 16 samples each.

**The sampled ensemble is not measurably off**, once the comparison is done
with error bars. A rollout begun from an MD frame is not in the model's
stationary distribution -- it collapses from 5.5 A to 3.8 A over ~10 steps, then
relaxes back outward over hundreds -- so a burn-in is mandatory. Discarding 150
steps and comparing each of 16 replicas against MD's own variation over
matched 1.75 us blocks:

| | folded fraction (CA-RMSD < 2.5 A) | range across samples |
| --- | --- | --- |
| model | 10.0% +- 2.4% (16 replicas) | 0.0-25.4% |
| MD | 3.9% +- 2.5% (12 blocks) | 0.0-26.9% |

A difference of +6.1% +- 3.5%, which is **1.8 sigma** -- not significant. BBA's
folded population is simply very poorly determined on this timescale; MD itself
ranges from 0% to 27% between blocks. Earlier claims here of "five-fold" and
then "three-fold" over-folding were an artifact of averaging across the startup
transient and of quoting a ratio with no error bar.

The mean CA-RMSD does differ (5.95 A against 7.08 A) and is a better-determined
statistic than a tail fraction, but it is not error-barred here and the chain
was still drifting outward when the run ended.

## Chignolin: where the ensemble can be checked

BBA cannot settle whether the sampled ensemble is right -- its folding free
energy carries +-2.29 kJ/mol over 223 us. Chignolin determines the same quantity
to +-0.76 kJ/mol on a third of the trajectory, so `examples/train_cln025.yaml`
is the run to judge thermodynamics by. 20k steps, 39 minutes on one H100.

| | MD | emulator |
| --- | --- | --- |
| folding free energy | -3.72 +- 0.76 kJ/mol | -3.61 +- 0.66 kJ/mol |
| P(folded) | 0.789 | 0.782 |
| Rg / Q distributions | | 0.1x / 0.0x the MD-self noise floor |
| per-atom mobility | | pearson 0.946 |
| coverage inside MD's band | | 98% |

**The folding free energy agrees to +0.11 +- 1.01 kJ/mol -- 0.1 sigma.** The
same experiment would have caught BBA's apparent +3.1 kJ/mol at about 4 sigma,
so this is a bound rather than an absence of evidence: the ensemble is correct
to within roughly 1 kT.

Two failures persist unchanged, and are worth noting precisely because the
thermodynamics came out right:

* **the lag response is still incomplete**: 65% of what the data shows, but with
  a 95% CI of 39-107% it is not resolved on this system at all (model x1.60
  [1.40, 1.82] against MD's x1.93 [1.62, 2.26]). Being right about the
  equilibrium distribution says nothing about being right about the rate of
  approach to it.
* **structures still clash** -- closest non-bonded pair 1.76 A against MD's
  2.62 -- so sampling-time guidance is still needed for physical validity.

