# md_operator

A **neural operator that emulates molecular dynamics**, built on ESMFold2's
all-atom diffusion denoiser.

The object it learns is not a trajectory and not a force field, but the *family
of Markov propagators* of an MD system:

```
G_tau : p(x_t) -> p(x_{t+tau})
```

represented by its transition kernel `p(x_{t+tau} | x_{t-(K-1)tau..t}, tau, T)`
and trained as a conditional flow-matching model. One network covers every lag,
because the lag `tau` is an input rather than a training constant; one set of
weights covers any atom count, because every layer is either pointwise over
atoms or a learned kernel integral over them.

The backbone is reimplemented name-for-name from ESMFold2's diffusion module, so
a pretrained checkpoint loads into it unchanged — all **345 tensors /
131,501,446 parameters** — and the dynamics heads are learned as a
zero-initialized departure from it. The slowest thing to learn in all-atom
generative modelling is stereochemistry, and those weights already have it.

---

## Why a distribution and not a regression

MD at any finite lag is stochastic: thermostatted, chaotic, and observed through
a projection onto positions. The conditional mean `E[x_{t+tau} | x_t]` is not a
physical configuration — it is a blurred average over every basin reachable in
`tau` — so an emulator trained with an L2 objective converges to that blur and
then rolls out into it. Every step here is therefore **sampled** from a learned
transition density, via a probability-flow ODE over the step target.

## What makes it an *operator*

Three properties, all testable and two of them tested:

| property | what it means here | where |
| --- | --- | --- |
| discretization invariance | no fixed grid; attention is a kernel integral over the atom set, so the same weights act on any atom count | `tests/test_model.py::test_padding_atoms_does_not_change_the_real_atoms` |
| a continuous parameter family | `tau` is an input, so one model is the whole semigroup and can be queried at unseen lags | `tests/test_learned_dynamics.py` |
| composition | `G_{a+b}` should equal `G_b . G_a`; the loss can penalize the gap | `md_operator.training.loss.SemigroupPenalty` |

## Install

```bash
pip install -e .              # torch >= 2.4, numpy
pip install -e '.[traj,cli]'  # + mdtraj (PDB/XTC/DCD) and the YAML CLI
pip install -e '.[all]'       # + the lint and test toolchain
```

With uv:

```bash
uv venv --python 3.12 .venv
uv pip install -e '.[all]'
# then re-pin torch to a CUDA build your driver can actually run:
uv pip install --reinstall-package torch \
    --index-url https://download.pytorch.org/whl/cu126 torch
```

**The CUDA build is not optional on most machines.** PyPI's default torch wheel
now targets CUDA 13 and will not initialize on an older driver — it falls back
to CPU with only a warning, so a training run looks healthy and is orders of
magnitude too slow. Check what the driver supports in the `nvidia-smi` header
and pick the matching index: `cu126` works on any 12.x driver, `cu128` on 12.8+,
`cu130` needs 13.x, `cpu` for no GPU.

Two traps in that second command, both of which silently give you the wrong
wheel rather than an error:

- **Do not add `--extra-index-url https://pypi.org/simple`.** uv searches extra
  indexes *before* the primary one, so PyPI's CUDA 13 wheel wins and the pin
  does nothing. The command above needs no extra index: torch's remaining
  dependencies are already installed by that point.
- **`--reinstall-package torch` is required.** Without it uv sees the
  requirement `torch` already satisfied by whatever is installed and does
  nothing at all, reporting only "Audited 1 package".

Confirm it took:

```bash
.venv/bin/python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
# 2.14.0+cu126 True
```

`pyproject.toml` records the same pin under `[tool.uv]`, which covers
`uv sync` / `uv lock`; `uv pip install` does not read it.

## Quickstart

```bash
python examples/quickstart.py      # builds, trains and rolls out, on CPU
```

```python
from md_operator import MDOperatorConfig, MDPropagator
from md_operator.data import TrajectorySource, WindowDataset, from_pdb, load_coordinates
from md_operator.model import FlowOperator, load_pretrained_denoiser
from md_operator.rollout import rollout, seed_history
from md_operator.training import TrainConfig, Trainer

system, _ = from_pdb("protein.pdb")                      # topology + starting structure
coords = load_coordinates("traj.xtc", topology="protein.pdb")   # [T, A, 3] in Angstrom
source = TrajectorySource(coords, system, frame_interval_ps=10.0, temperature_k=320.0)

config = MDOperatorConfig(target="displacement", sigma_data=1.0, history_len=2)
model = MDPropagator(config)
load_pretrained_denoiser(model, "esmfold2_denoiser.pt")  # optional but recommended

dataset = WindowDataset([source], history_len=2, lag_frames_min=1, lag_frames_max=100)
Trainer(model, dataset, TrainConfig(steps=200_000, out_dir="runs/exp1")).train()

flow = FlowOperator(model)
replicas = system.expand(16)
traj = rollout(flow, replicas, seed_history(replicas.reference_xyz, 2),
               n_steps=500, lag_ps=100.0, steps=32)
print(traj.frames.shape)          # [16, 500, n_atoms, 3]
print(traj.bond_drift[:, -1])     # divergence is reported, not left to be inferred
```

CLI:

```bash
md-operator train examples/train_mdcath.yaml
md-operator rollout runs/exp1/final.pt --topology protein.pdb \
    --steps 1000 --lag-ps 100 --replicas 8 --out traj.npy
md-operator info runs/exp1/final.pt
```

## How it works

```
lab coordinates
      |
      |  canonical frame: Kabsch onto the reference structure       [frames.py]
      v
 state = [x_t, x_t - x_{t-tau}, ...]        target y = x_{t+tau} - x_t
      |                                            |
      |                                    + noise at level sigma
      v                                            v
 +--------------------------------------------------------------+
 |  atom encoder    389 atom features + coords + state -> c_atom |   [propagator.py]
 |  token transformer   pair-biased attention = kernel integral  |
 |  atom decoder    tokens -> per-atom coordinate update         |
 +--------------------------------------------------------------+
      ^                                            |
      |  conditioning s, z: sequence, sigma, tau, T |            [conditioning.py]
      |                                            v
      |                          EDM preconditioning -> y0_hat
      |                                            |
      |                     probability-flow ODE over sigma      [flow.py]
      v                                            v
 inverse canonical frame  <-------------------  sampled y
      |
      v
 next lab-frame structure
```

## Design notes

The training scheme and loss function are written up in full in
[`docs/training_scheme.md`](docs/training_scheme.md) -- window construction, the
flow/EDM equivalence, every term in the objective, and the one place the scheme
is currently known to be wrong.
[`docs/scope_and_limits.md`](docs/scope_and_limits.md) answers the prior
question of what this approach can and cannot capture in principle, and which
of its gaps are engineering rather than structural.
[`docs/sampling_efficiency.md`](docs/sampling_efficiency.md) measures the thing
an accelerator exists for -- independent configurations per unit compute --
against real MD on the same GPU, and explains why the favourable ratio there
should not be quoted on its own.
[`docs/architecture.md`](docs/architecture.md) is the forward pass: the
canonical-frame round trip, the atom/token/atom backbone, how the lag enters
`s`, the EDM preconditioning, and which 0.2M of the 131.9M parameters carry the
operator semantics.

**SE(3) equivariance by canonicalization, not by architecture.** The backbone is
an ordinary coordinate transformer. Rather than rebuild it as an equivariant
network, the propagator sandwiches it between a Kabsch superposition onto the
reference structure and its inverse. Because that transform is itself
equivariant, the composite is *exactly* equivariant no matter what the network
does — verified to float32 precision in `tests/test_equivariance.py`, including
through a multi-step rollout. Random-rotation augmentation, the usual choice in
AF3-style models, only buys approximate equivariance and costs training signal.

**The history is spaced by the lag.** A window is
`x(t-(K-1)tau), ..., x(t) -> x(t+tau)`, not a fixed stride. During rollout the
only frames available are the model's own, which are `tau` apart; a fixed-stride
history would feed the velocity channel at the wrong time scale from the first
generated step onward. Two frames are enough to recover most of the momentum
information that positions alone do not carry.

**The target is a displacement.** `x(t+tau) - x(t)` in the canonical frame, so
the short-lag limit is a near-zero target and the generative problem sits at the
scale of the motion rather than the scale of the molecule. `target="absolute"`
is available for lags long enough that the target has decorrelated anyway.

**Warm start, zero-initialized.** `state_linear` and the lag/temperature/flow-time
embeddings are the only tensors a pretrained ESMFold2 checkpoint cannot supply,
and they are all zero-initialized, so a warm-started model *starts* by
reproducing the pretrained denoiser exactly and learns dynamics as a departure
from it. They also get a 10x learning-rate multiplier, since the backbone is
near a good solution while they start at zero.

**The noise band follows the target.** `sigma_data` is ~1 Å for a displacement,
not the 16 Å of a whole structure, and `sample_flow_time` shifts the log-normal
band by `ln sigma_data` accordingly. Dropping that shift trains at `1/sigma_data`
of the intended noise level — a silent factor-of-16 bug in absolute mode.

**No per-step realignment in the sampler.** ESMFold2's sampler re-superposes the
state on the running prediction at every ODE step because structure prediction
generates a molecule with an arbitrary global pose. Here the pose is pinned by
the conditioning frame, so realigning would inject exactly the noise the
canonicalization removes.

## Relationship to the neighbouring packages

`mol_ensemble_gen` finetunes the same denoiser to reproduce *equilibrium
ensembles*, temperature-conditioned. This package is the *time* axis of the same
programme: it learns how the system moves between configurations rather than how
the configurations are distributed. The two share the backbone, and
`SystemConditioning.from_esmfold2_cache()` reads the conditioning that
`mol-ensemble-gen featurize-cache` already writes, so a cached domain needs no
refeaturization. When no cache exists, `learned_topology_conditioning` builds
weaker token conditioning from residue identity in-package.

## Tests

```bash
pytest -m unit        # fast, offline, CPU (~11 s, 99 tests)
pytest                # + the slow behavioural and full-size weight-compat tests (~70 s)
```

The suite checks contracts rather than model quality: exact SE(3) equivariance,
the pretrained-weight load, window geometry, the encode/decode round trip,
padding invariance, sampler reproducibility. The one exception is
`test_learned_dynamics.py`, which trains a small model on an Ornstein-Uhlenbeck
process — whose transition density is known in closed form — and checks that the
*sampled* step grows with lag the way the exact propagator does.

The weight-compatibility tests need a sibling `mol_ensemble_gen` checkout and
skip cleanly without one.

## A worked run: BBA (DESRES 1FME)

`examples/train_bba_1fme.yaml` trains on 222.9 us of reversible BBA folding
(1.114M frames at 200 ps, 251 heavy atoms), holding out the last 10% as a
contiguous block of time. 20000 steps at batch 32 takes **38 minutes on one
H100**. Prepare the data with `examples/prepare_folding_traj.py`, score with
`examples/eval_bba.py`.

Why this dataset: it removes two of the three structural limits in
[`docs/scope_and_limits.md`](docs/scope_and_limits.md) -- one system, so no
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
that matters. See `docs/training_scheme.md` section 8.

### The same term as sampling-time guidance does work

Applying that identical penalty as a gradient correction *during the ODE*
([`md_operator.guidance`](src/md_operator/guidance.py)) fixes what training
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
[`md_operator.forcefield`](src/md_operator/forcefield.py) hands the job to the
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

## A bug worth recording

The four runs before this one -- two on mdCATH, two on BBA -- were **invalid**,
and their published numbers have been removed rather than corrected, because
nothing about them is salvageable.

`OperatorFlowLoss` runs its self-conditioning pass under `no_grad` *inside* the
trainer's autocast region. Autocast caches the low-precision copy it makes of
each `nn.Linear` weight; that `no_grad` pass filled the cache with copies
carrying no autograd history, the real forward reused them, and **100% of the
weights (132.1M of 132.2M) never entered the autograd graph**. Only LayerNorm
and adaLN scales trained, because autocast keeps those in fp32 and so never
caches them.

It hid for four runs because the loss fell convincingly each time -- renormalizing
a warm-started network goes a long way -- and validation tracked training
throughout. What exposed it was a batch-size dependence: the self-conditioning
pass is skipped when no sample is drawn for it, with probability
`(1 - p) ** batch_size`. At batch 8 that is 1 step in 256, so the mdCATH runs'
heads crawled to partially-trained values; at batch 32 it never happens, so the
BBA runs' heads sat at *exactly* zero. Exact zeros in a checkpoint mean "never
updated", not "trained badly", and that is what gave it away.

The fix is `cache_enabled=False` on the trainer's autocast. Two things now guard
it: a unit test asserting no parameter has `grad is None`, and a runtime check
in `Trainer` that fails at step 0 if any trainable parameter got no gradient.
A loss curve cannot distinguish learning from renormalizing a frozen network,
so it should never have been the only thing being watched.

## Limitations

- **Raw samples are not force-field-valid** -- ~1e5 kJ/mol above MD, 93% of it
  steric clashes. Sampling-time guidance plus force-field refinement closes
  that to ~190 kJ/mol, but both are post-hoc: the model itself still emits
  locally strained structures, and `steric_clashes` rather than
  `bonded_geometry` is what reveals it.
- **Nothing pins the stationary distribution.** No discrepancy is *demonstrated*
  at current sampling (1.8 sigma on the folded fraction), but nothing in the
  objective guarantees one would not appear with better statistics. Check this with
  `examples/eval_bba.py` before reading anything thermodynamic off a rollout.
- **The lag response is partial** (79% on BBA, 95% CI 65-94%).
- **Long rollouts compound their own error, and half of them fail.** Of 8
  chains run to 22.3 us at a 5 ns lag, 4 left the physical range (CA-RMSD to
  native above 20 A), the earliest at 9.4 us, and 2 disintegrated entirely
  (mean RMSD 102 and 132 A). Shorter testing does not see this: the routine
  50-step rollouts cover 250 ns. There is no energy function pulling a
  generated frame back onto the physical manifold. `rollout` reports bond
  drift and per-step displacement so divergence is visible; the bonded
  auxiliary loss slows it but does not prevent it.
- **Only positions are modelled.** Velocities, solvent and box are not, so the
  process being emulated is the position marginal of the real dynamics — which
  is non-Markovian, and is approximated here by conditioning on a short history.
- **The reference-frame canonicalization assumes a well-defined shape.** For a
  structure whose inertia tensor is degenerate the Kabsch rotation can flip.
  Not a practical concern for proteins.
- **The in-package topology encoder is a fallback, not a trunk.** It encodes
  residue type, chain layout and sequence separation; it is not a pairformer
  over an evolutionary profile. Use the ESMFold2 cache when it exists.
