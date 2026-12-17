# Scope and limits: can this scheme capture protein dynamics?

An honest assessment of what `md_operator` can and cannot be expected to do, so
the claim boundary lives next to the code. Written against the measurements in
[`training_scheme.md`](training_scheme.md) and the BBA run reported in
[`specialist_runs.md`](specialist_runs.md).

**Short answer: the formulation can, a trained model gets partway there, and
one gap is not a tuning problem.**

*Revised 2026-09-21.* An earlier version of this document concluded that the
model could not capture dynamics at all. Every run behind that conclusion was
affected by an autocast bug that left 100% of the weights frozen (see
[`training_scheme.md`](training_scheme.md) section 8). On a correctly trained run the picture is
considerably better, and the remaining limits are narrower and sharper than what
was claimed here before.

---

## 1. What the formulation gets right

Learning `p(x_{t+τ} | x_t, τ, T)` as a conditional generative model is the right
object. It is the transition kernel, and *sampling* it is the correct way to
handle a stochastic process — the conditional mean is not a physical
configuration, and an L2-regressed emulator converges to that blur and then
rolls out into it.

Making the lag a continuous input rather than a training constant is the
strongest part of the design, and not for elegance: it lets you take **one**
100 ns step instead of a hundred 1 ns steps. Since the dominant failure mode of
an autoregressive emulator is compounding error (§3.1), reducing the number of
applications is the main defense available.

This framing is not speculative. [Timewarp][timewarp] learns the same kernel for
peptides and takes steps of 10⁵–10⁶ fs; [ITO][ito] conditions a diffusion model
on lag time specifically to get multiple time resolutions from one model, and
emphasizes self-consistency across time scales — the same property this package
calls the semigroup penalty. The SE(3) handling and the window superposition are
likewise standard and worth keeping.

So the disagreement with reality is not in the formulation.

---

## 2. What a correctly trained model does

On 222.9 us of BBA folding, scored on a held-out 22.3 us
([`specialist_runs.md`](specialist_runs.md) has the full table):

| | model | MD |
| --- | --- | --- |
| bond RMS | 0.131 A | 0.046 A |
| rollout bond RMS over 50 steps | 0.123 -> 0.128 A | 0.046 A |
| rollout RMSD over 250 ns | 7.54 A | 7.44 A |
| coverage inside MD's p1-p99 band | 94% [92, 95] | 100% |
| closest non-bonded pair | 1.29 A | 2.58 A |
| per-atom mobility, pearson (48 starts) | 0.963 [0.955, 0.969] | 1.0 |
| lag response 0.2 -> 125 ns | x2.49 [2.28, 2.71] | x2.91 [2.56, 3.30] |

> The mobility row is a floor, not a value. The correlation is between two RMS
> profiles that are each estimated from the same finite number of start points,
> so noise in the *MD reference* attenuates it, and it climbs with sampling
> without having converged: 0.815 at 6 starts, 0.899 at 12, 0.966 at 24, 0.963
> at 48, 0.986 at 96, 0.992 at 192. Earlier versions of this table reported
> **0.805**, which was the 6-start value and a measurement of the sample size.
> Read the row as "the model's mobility profile matches MD's to within what the
> reference itself resolves", and quote the start count with the number.

A rollout that stays stable across 50 autoregressive steps and lands where MD
lands, and a real if incomplete dependence on lag. But the bond-RMS row above is
misleading on its own: scored by an amber14/OBC2 energy the model's frames sit
at +97,800 kJ/mol against MD's -5,600, and **93% of that gap is steric
clashes** -- the closest non-bonded pair is 1.29 A, against 2.58 A in MD. Bonded
neighbours are fine; non-bonded atoms are inside each other.

A caveat on how that gap used to be stated. "100% of model frames clash against
40% of MD frames" overstated it: the 40% came from five MD frames, and at 48 it
is 69% [56, 81]. Both populations are near the ceiling of a 2.6 A convention, so
the fraction is the wrong statistic here and the separation between the closest
approaches -- 1.29 A against 2.58 A -- is the one that carries the finding.

The remaining shortfalls are a partial lag response (79% of what the data
shows, 95% CI 65-94%) and, more importantly, section 3.1 below.

---

## 3. Limits that are structural

### 3.1 The learned kernel has no guaranteed invariant distribution

Iterating an approximate kernel converges to *its* fixed point, not to the
Boltzmann distribution. Nothing in a flow-matching objective constrains the
stationary measure, so there is no reason for the sampled ensemble to be right.

Measured on **Chignolin**, chosen because it is the system where the question
can actually be answered -- its folding free energy is determined to
+-0.76 kJ/mol over 107 us, three times tighter than BBA on a third of the
trajectory:

| | MD | emulator |
| --- | --- | --- |
| P(folded), Q > 0.5 | 0.7885 | 0.7818 |
| folding free energy | -3.72 +- 0.76 kJ/mol | -3.61 +- 0.66 kJ/mol |
| radius of gyration | | JS 0.1x the MD-self noise floor |
| native contacts Q | | JS 0.0x the floor |

**A difference of +0.11 +- 1.01 kJ/mol: 0.1 sigma, 0.04 kT.** This is a
measurement rather than a shrug -- the same experiment would have resolved
BBA's apparent +3.1 kJ/mol at roughly 4 sigma. The 2 sigma bound is that the
emulator's folding free energy is correct to within about 2 kJ/mol, under
1 kT.

So for this system the learned kernel's fixed point does coincide with the
Boltzmann distribution, to the resolution available. That is an empirical
result on one small two-state folder, not a guarantee: nothing in the objective
constrains the stationary measure, and Chignolin is the easiest case -- 10
residues, one dominant folded basin, 79% folded.

Earlier measurements on BBA are superseded. Its folded population swung between
10.0% and 0.8% across rollouts of the same model, against MD's 4.4%, because the
per-replica spread runs 0-25%; both the "over-folded" and "under-folded"
readings in this project's history were noise. The two folding criteria there
were at least mutually consistent -- among frames below 2.5 A RMSD the median
native-contact fraction was 1.000 for the model exactly as for MD -- so the
disagreement was statistical, never structural.

That is an absence of evidence rather than evidence of absence: nothing in the
objective pins the stationary measure, and better statistics could still expose
a gap.

Per-step diagnostics locate the mechanism: the conditional spread is correct
(1.07x MD's), so this is not a too-narrow kernel and sampling-time churn will
not fix it; the conditional drift is compressed about two-fold, which predicts a
*broader* ensemble and matches the slightly larger spread seen.

That is worth stating precisely, because it is the opposite of the failure one
expects. The emulator does not melt, it over-condenses. Either way the invariant
measure is wrong, and more training does not fix it, because it is not a fitting
error.

The known remedy is to stop treating the model as an integrator and use it as
an **MCMC proposal with a Metropolis-Hastings correction**, as
[Timewarp][timewarp] does. Two things block that here, and the second is the
one that matters:

1. **No tractable proposal density.** MH needs `q(x|x')/q(x'|x)`, and a
   flow-matching model has none -- which is exactly why Timewarp used a
   normalizing flow. Estimating `log q` by integrating the ODE divergence gives
   an unbiased *log*, not an unbiased ratio.
2. **The proposals would all be rejected anyway.** With unguided model frames
   ~1e5 kJ/mol above MD frames, an acceptance probability of `exp(-dE/kT)` is
   indistinguishable from zero.

Point 2 is now largely addressed by sampling-time guidance
(:mod:`md_operator.guidance`), which brings the energy to +6,000 kJ/mol and
removes every physically impossible frame, at no cost to the dynamics metrics.
Point 1 stands, and is a property of the model class rather than of this
implementation.

The realistic path is therefore guidance and refinement rather than
accept/reject. Both halves now exist: a steric term during sampling
(:mod:`md_operator.guidance`) and a restrained force-field minimization
afterwards (:mod:`md_operator.forcefield`). Together they take a generated BBA
structure from +97,800 kJ/mol to -6,648, against -6,834 for a real MD frame put
through the same refinement -- a residual of ~190 kJ/mol, with the conformation
moved less than half an Angstrom.

That fixes the *structures*. It does not make the sampled *ensemble* correct:
biasing toward low energy is not the same as targeting Boltzmann, and the
exactness that would require is still blocked by point 1 above. The honest
summary is that local physical validity is solved and thermodynamic correctness
is not.

A weaker alternative is force guidance during generation, which biases samples
toward low energy without an accept/reject step; there is active work in this
direction for peptides.

### 3.2 mdCATH does not contain the statistics being asked for

Each replica is ~450 ns at 1 frame/ns. To learn a kernel at lag τ, the data must
have *sampled* transitions at that lag. Two observations from the runs:

- The trajectories have **not decorrelated** by the longest lag trained on. MD
  heavy-atom step size at 320 K is still climbing — 2.05 A (1 ns) → 2.95 A
  (10 ns) → 3.92 A (100 ns). The 100 ns kernel is therefore being estimated from
  a handful of effectively independent samples per replica.
- At 450 K these small domains partially unfold, so much of the "dynamics" at
  the high-temperature end is not native-state dynamics at all.

Slow conformational transitions are simultaneously the thing one most wants from
a propagator and the thing least present in this dataset. No architecture
recovers statistics the data does not contain.

### 3.3 Transferability across folds is beyond the current state of the art

The model is trained on 90 domains and asked to propagate 10 unseen ones.
Published transferability for learned all-atom kernels is for **2–4 residue
peptides** ([Timewarp][timewarp]); ITO's transferable results are likewise on
small systems, with its all-atom-quality result coming from a coarse-grained
model. Asking for a transferable kernel over 40–100 residue CATH domains is a
large step past that, and should be treated as a research question rather than a
tuning target.

### 3.4 Quality falls off with chain length, and bond geometry falls off hardest

Every result above this point is from two peptides: BBA (28 residues, 251 heavy
atoms) and Chignolin (10 residues, 93). NuG2 / Protein G is the first system
here large enough to say anything about scaling -- 56 residues, 435 heavy
atoms, 370 us at 200 ps, reversible folding at 350 K -- trained and scored
under the same recipe and the same budget as BBA.

| | BBA, 28 res | NuG2, 56 res |
| --- | --- | --- |
| lag response, 0.2 -> 125 ns | 78% [61, 100] | 65% [50, 85] |
| bond RMS at 5 ns | 0.1309 A [0.1292, 0.1326] | **0.2659 A** [0.2596, 0.2723] |
| MD's own bond RMS | 0.046 A | 0.046 A |

At equal budget the bond geometry is twice as bad. **Most of that is
under-training, not chain length.** Doubling the budget to 40,000 steps and
changing nothing else:

| NuG2 | 20,000 steps | 40,000 steps |
| --- | --- | --- |
| bond RMS at 5 ns | 0.2659 A [0.2596, 0.2723] | **0.1786 A** [0.1739, 0.1833] |
| lag response | 65% [50, 85] | 67% [52, 88] |
| validation `loss_bond` | 0.0515 | 0.0344 |

Bond RMS falls 33% with separated intervals, and the training bond term falls
by the same 33% -- one of the few times on this project that a training-loss
improvement has carried through to a sampled metric at all. The lag response
does not move.

So the honest split is: **the bond-geometry gap was mostly budget, and the lag
response is neither resolved nor budget-limited.** 65% and 67% against BBA's
78% [61, 100] all overlap.

What remains unresolved is whether NuG2 at 40,000 steps is still worse than
BBA, because BBA has only ever been trained at 20,000 and may not be converged
there either. The control -- BBA at the same 40,000 -- is the obvious next run
and is currently blocked; see the note below. Until it exists, the residual
0.1786 A against 0.1309 A should not be read as a size effect.

One caveat points the other way regardless. NuG2 is the *easier* dynamics
problem in one respect: it is a stable folder whose MD moves less than BBA's in
absolute terms (4.56 A against 8.02 A at 125 ns), because BBA is unfolded 96%
of the time.

**The semigroup violation does not grow with chain length.** `G_2a = G_a . G_a`
is the property that makes this an operator rather than a collection of
unrelated conditional models, and it fails by a similar margin at every size
tried. One step of 10 ns against two of 5 ns, pooled over start points and --
for NuG2 -- over all eight held-out blocks:

| system | residues | composed / direct | 95% CI |
| --- | --- | --- | --- |
| Chignolin | 10 | 1.100 | [1.014, 1.192] |
| BBA | 28 | 1.081 | [1.026, 1.139] |
| NuG2 | 56 | 1.056 | [1.002, 1.113] |

Every interval excludes 1, so two short steps really do move further than one
long one on all three. The point estimates fall as the chain grows, which is
the opposite of what a compounding error would do, but the intervals overlap
almost entirely and that ordering is not resolved. The safe reading is a
persistent 5-10% violation that is a property of the method rather than of any
one system, and that nothing so far -- including a training penalty that was
debugged twice and finally made to work (see
[`training_scheme.md`](training_scheme.md)) -- has moved.

**Structure and mobility at 56 residues.** The metrics that were only ever run
on BBA, pooled over all eight held-out blocks (`examples/eval_nug2.py`):

| | BBA, 28 res | NuG2, 56 res |
| --- | --- | --- |
| per-atom mobility, pearson | 0.986 [0.981, 0.990] | 0.969 [0.961, 0.976] |
| closest non-bonded pair, model | 1.29 A | 1.45 A |
| closest non-bonded pair, MD | 2.58 A | 2.53 A |
| coverage inside MD's p1-p99 band | 94% [92, 95] | 99.1% |

Both mobility figures are at 96 start points, which is the only way to compare
them (see the note in section 2). **Mobility does not degrade with chain
length** -- 0.969 against 0.986, on twice the chain. Neither does the steric
defect get worse: 1.45 A against 1.29 A, both against an MD floor near 2.5 A.
Whatever falls off with size, it is not these.

NuG2 also settles what the clashing *fraction* is worth. At the 2.6 A
convention MD itself clashes in 95.8% [91.7, 99.0] of frames here, against
69% on BBA -- a bigger protein has more non-bonded pairs and so more chances to
have a close one. The statistic saturates, and only the distances carry
information.

**Coverage pools well and hides the interesting part.** 99.1% of rollout frames
land inside MD's 1st-99th percentile band, which sounds like a solved problem.
Per block, where each 1 us rollout starts in its own block and -- against a
~40 us folding time -- is only being asked to stay put:

| block | MD folded | model folded | MD mean | model mean |
| --- | --- | --- | --- | --- |
| 1 | 90% | 61% | 1.79 A | 3.30 A |
| 2 | 56% | 76% | 4.03 A | 2.07 A |
| 3 | 84% | 73% | 1.91 A | 2.09 A |
| 4 | 62% | 82% | 4.04 A | 1.92 A |
| 5 | 87% | 83% | 1.88 A | 1.89 A |
| 6 | 0% | 0% | 9.22 A | 9.41 A |
| 7 | 0% | 9% | 11.43 A | 8.85 A |
| 8 | 2% | 48% | 3.30 A | 2.56 A |

The rollouts track their block (r = 0.92 on the mean RMSD) and the two fully
unfolded blocks stay unfolded, which is the harder half of the test. But the
fitted slope is 0.81 on mean RMSD and 0.67 on folded fraction, both below 1,
and the model's spread across blocks is 0.88 and 0.81 of MD's -- the signature
of an emulator relaxing toward one ensemble regardless of where it was started.
Block 8 is the clearest case: MD is 2% folded there and the rollout is 48%.

**That compression is not established.** Eight blocks give a slope interval of
[-0.28, 1.09], which does not exclude 1, so the point estimates are a
suggestion and not a result. The pooled folded fractions -- model 54.0% against
MD 47.7% -- look decisive only because that interval is bootstrapped over
rollout *frames*, and 12,800 frames come from 64 independent rollouts of a
correlated process. Taking it at face value would be the same error as the
8-start lag response. Resolving it needs more blocks or more replicas, not a
tighter bootstrap on the ones already here.

> **Reproducibility note.** Every config here warm-starts from
> `mol_ensemble_gen/runs/finetune_v5_flow/checkpoint.pt`, which is no longer on
> disk -- the sibling package's `runs/` was reorganized in late October 2026 and
> no `finetune_v5*` path survives anywhere under `Research/`. All 16 training
> configs reference it, so **no new training run can be made comparable to the
> results in this document until it is restored.** Existing checkpoints and
> every evaluation still work; only training is blocked. Substituting a
> different pretrained checkpoint would silently break comparability with
> everything above.

Scoring NuG2 took its own fix. A held-out tail is the wrong split here: the
protein folds and unfolds on a ~40 us timescale and leaves the folded basin
late, so the last 20% of the trajectory is 0.9% folded against 61% for the
first 80%. A model trained on one ensemble and scored on the other produces
numbers that measure the shift. The trajectory is now cut into 40 blocks of
9.2 us with every fifth held out, giving 46.6% folded in validation against
49.9% in training, and `examples/eval_nug2.py` pools over all eight rather
than trusting any one -- individual blocks run from 0% to 90% folded.

---

## 4. What this can realistically deliver

Ranked by how close it already is:

1. **Stable time-coarsened rollouts on a single system** -- demonstrated: 50
   steps of 5 ns with intact chemistry, landing where MD lands.
2. **Local fluctuation structure**, i.e. which atoms are mobile. Working, and
   better than this document claimed for a long time: the per-atom mobility
   correlation is 0.963 [0.955, 0.969] at 48 start points and still rising with
   sampling, against the 0.805 that six start points reported.
3. **Lag-dependent step size** -- partly: 79% of the required response
   (95% CI 65-94%).
4. **Correct equilibrium ensembles** -- undetermined. No discrepancy is
   demonstrated at current sampling (1.8 sigma), but nothing guarantees one
   would not appear with more, and the usual remedy (an MH correction) is
   blocked twice over -- see section 3.1.

What it will not deliver as designed: kinetics and rates, folding or unfolding
pathways, or any observable that depends on the correct invariant measure
without a correction step.

---

## 5. Choosing by goal

These goals pull in different directions, so it is worth being explicit about
which one is wanted.

| goal | verdict | what to do |
| --- | --- | --- |
| **Thermodynamics / conformational ensembles** | the propagator is the hard road | the sibling `mol_ensemble_gen` targets this directly; BioEmu-style approaches sidestep dynamics entirely |
| **Kinetics, rates, pathways** | not reachable from here | add a Metropolis correction, and use a dataset with real transition statistics — long trajectories on few systems, not short ones on many |
| **A learned MD accelerator** | most tractable | drop transferability, train per-system or per-family, and lean on large-τ single steps |

---

## 6. Summary

The scheme is a sound instance of a published idea, implemented on a strong
all-atom backbone, with an evaluation sharp enough to localize its own failures
-- including, eventually, a bug that had frozen the model entirely.

Given a single system with enough sampling, it produces rollouts that stay
stable for 50 autoregressive steps and land where MD lands, with a real if
partial dependence on lag.

What it does not produce is a physically valid *structure*. Model frames sit
~1e5 kJ/mol above MD frames under an independent force field, 93% of it steric
clashes, with non-bonded atoms at 1.4 A. That is the gap to close first, and it
is ordinary supervised work -- a clash penalty on non-bonded pairs -- rather
than a change of inference procedure. Until it is closed, the thermodynamic
question cannot even be posed: an energy-based correction would reject every
proposal, and the ensemble comparison that *can* be made today shows no
significant discrepancy (1.8 sigma) mostly because BBA's folded population is
poorly determined on the accessible timescale.

The broader lesson is about the metrics rather than the model. Bond RMS looked
healthy at 0.133 A while the structures were energetically impossible; only a
criterion the model had never been trained against revealed it.

---

## References

[timewarp]: https://arxiv.org/abs/2302.01170
[ito]: https://arxiv.org/abs/2305.18046

- **Timewarp: Transferable Acceleration of Molecular Dynamics by Learning
  Time-Coarsened Dynamics** — Klein et al., NeurIPS 2023.
  [arXiv:2302.01170](https://arxiv.org/abs/2302.01170). A normalizing flow over
  `p(x_{t+τ}|x_t)` used as an MCMC proposal targeting Boltzmann; steps of
  10⁵–10⁶ fs; transferable to unseen 2–4 residue peptides at all-atom
  resolution.
- **Implicit Transfer Operator Learning: Multiple Time-Resolution Surrogates for
  Molecular Dynamics** — Schreiner, Winther, Olsson, NeurIPS 2023.
  [arXiv:2305.18046](https://arxiv.org/abs/2305.18046),
  [code](https://github.com/olsson-group/ito). Lag-conditioned diffusion models
  with an SE(3)-equivariant architecture, generating self-consistent dynamics
  across time scales.
- Further reading, not consulted in detail here: *Force-Guided Bridge Matching
  for Full-Atom Time-Coarsened Dynamics of Peptides*
  ([arXiv:2408.15126](https://arxiv.org/abs/2408.15126)) on force guidance as an
  alternative to accept/reject, and *Beyond Ensembles: Simulating All-Atom
  Protein Dynamics in a Learned Latent Space*
  ([arXiv:2509.02196](https://arxiv.org/abs/2509.02196)).
