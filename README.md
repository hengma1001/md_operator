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
generative modelling is stereochemistry, and those weights already have it. That
contract is still pinned by `tests/test_weight_compat.py`, but every transferable
run below trains **from scratch**: the warm-start checkpoint is no longer on this
machine, and at ATLAS and mdCATH scale there is enough data to learn
stereochemistry directly.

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

Optional extras: `traj` (mdtraj, h5py), `cli` (YAML configs), `wandb` (training
logs, never imported unless a project is named), `forcefield` (OpenMM, for
energies and structure refinement).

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
load_pretrained_denoiser(model, "esmfold2_denoiser.pt")  # optional; omit to train from scratch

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

Multi-GPU training is DDP under `torchrun`; see [`docs/parallel.md`](docs/parallel.md).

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

## Where the project stands

Every run is pre-registered: the design, endpoints and predictions are committed
before the run, and the results section records which held and which missed. The
tables below are a map — the error bars, the misses and the protocols are in the
linked documents.

**Specialist models**, one system each, scored on held-out time of that system,
with 1 us rollouts against the DESRES trajectories:

| | BBA (1FME) | Chignolin (CLN025) | NuG2 |
| --- | --- | --- | --- |
| folded fraction, model vs MD | 3.0% vs 3.8% | 92.6% vs 81.6% | 50.3% vs 47.1% |
| mean CA-RMSD, model vs MD | 7.36 vs 7.17 A | 1.23 vs 1.73 A | 4.70 vs 4.73 A |
| lag response | 79% | 65% | 67% |
| slowest MSM relaxation, model / MD | 0.20 | 0.30 | 0.33 |

The equilibrium RMSD distribution matches MD's on BBA and NuG2 at microsecond
length — within 0.2-0.3 A at every quantile — and Chignolin's folding free
energy comes out at -3.61 +- 0.66 kJ/mol against MD's -3.72 +- 0.76, the
tightest thermodynamic check the project has. Chignolin's *rollouts* still
over-fold (92.6% against 81.6%), by refolding too fast rather than by unfolding
too rarely. What is wrong across the board is the **rate**: state-resolved swarm
MSMs put the model's slowest relaxation 3-5x too fast on all three systems, with
the barrier too low on one side of each.
[`specialist_runs.md`](docs/specialist_runs.md) ·
[`bba_1us.md`](docs/bba_1us.md) ·
[`long_rollout_systems.md`](docs/long_rollout_systems.md) ·
[`msm.md`](docs/msm.md)

**Transferable models**, trained on ~1,000 proteins and scored on proteins the
model has never seen:

| | ATLAS (0.2-20 ns lags) | MSR_cath2 (10-250 ns lags) |
| --- | --- | --- |
| training set | 934 chains, 2,802 runs | 990 CATH domains, 38,968 runs |
| held-out RMSF Pearson r | 0.91 | 0.90 |
| the same, MD against itself | 0.90 | 0.93 |
| RMSF amplitude vs MD | 1.22x | 1.19x |
| lag response | 60% | 60% |
| bond RMS (MD ~0.04 A) | 0.12 A | 0.17 A |
| replicas drifting > 10 A | 5.6% | 0 / 450 |

The flexibility *profile* on held-out proteins is about as good as a second
independent MD run of the same length. The *amplitude* is not: both models add a
floor of motion in rigid regions — on MSR_cath2 the ratio is 1.55x MD in the
most rigid third of domains and 0.99x in the most flexible. About 0.05 of the
ATLAS excess is a pooling artifact and the rest is per-step error compounding,
so rolling out at a 5 ns lag instead of 1 ns brings it to 1.11x and cuts the
drift from 5.8% of replicas to 1.4%. [`atlas_protocol.md`](docs/atlas_protocol.md) ·
[`msr_cath2_protocol.md`](docs/msr_cath2_protocol.md)

**Zero-shot on the fast folders.** All twelve of the Lindorff-Larsen set are
held out of every training split, so neither transferable model has seen one.
Run on them, both are **cold rather than broken**: chemistry and stability carry
over (bond RMS matches the specialists', no rollout leaves the range MD covers),
the RMSF profile carries over in shape (r 0.82-0.98), but the dynamics are too
slow — the 10 ns RMSD autocorrelation sits about 0.25 above MD's, and basin
crossings are 4-8x slower than the specialists'. The MSR_cath2 model reaches
about half MD's RMSF amplitude; the ATLAS model reaches it on BBA (scale 1.01)
and remembers just as much, so amplitude and timescale are separate defects.
Chignolin, at 10 residues, is below both training size ranges and fails
differently in each: MSR_cath2 loosens it off MD's landscape, ATLAS unfolds it.

**Out of reach today.** Protein-protein association: the two-chain encoding
collapses the complex into itself, a one-chain encoding holds its separation but
erodes the interface (fnat falls from 0.87 to 0.35 over 200 ns where MD holds
0.89), and 0 of 716 unbound starts associate where MD gets 7.
[`barnase_barstar.md`](docs/barnase_barstar.md)

**In flight.** The production run trains on all six corpora at once — 19,208
systems, 171,507 runs, 60.2 M frames, ~110 ms of simulated time, four force
fields — with **temperature as an input**, which is the one thing both cold
models lacked. Prepared and smoke-tested; waiting on four free GPUs.
[`prod_protocol.md`](docs/prod_protocol.md)

## Limitations

- **Raw samples are not force-field-valid** — ~1e5 kJ/mol above MD, 93% of it
  steric clashes. Sampling-time guidance plus force-field refinement closes that
  to ~190 kJ/mol, but both are post-hoc: the model itself still emits locally
  strained structures, and `steric_clashes` rather than `bonded_geometry` is
  what reveals it.
- **The kinetics are too fast where they are resolved.** Barrier crossings run
  3-5x faster than MD for the specialist models, and the equilibrium populations
  that follow are off on some systems even where the RMSD distribution matches.
  Nothing in the objective pins either one.
- **The lag response is partial**: 60% on both transferable corpora, 79% on BBA.
  The model knows that longer means further and tracks MD closely out to ~1 ns,
  then under-responds by a widening margin.
- **Transfer is cold.** On unseen proteins the amplitude of motion is roughly
  half MD's (MSR_cath2) or right but too slow (ATLAS). Both models were trained
  at a single temperature with no temperature input and on data containing no
  folding transitions; the production run exists to test whether that explains it.
- **Long rollouts compound their own error.** At 1 us (200 steps at 5 ns) this
  is not visible: bond RMS stays flat, the mean RMSD over the first 50 ns
  matches the rest, and 98% of frames fall inside MD's p1-p99 band. At 22.3 us
  it is: of 8 chains run that far, 4 left the physical range and 2
  disintegrated. There is no energy function pulling a generated frame back
  onto the physical manifold. `rollout` reports bond drift and per-step
  displacement so divergence is visible.
- **Only positions are modelled.** Velocities, solvent and box are not, so the
  process being emulated is the position marginal of the real dynamics — which
  is non-Markovian, and is approximated here by conditioning on a short history.
- **One chain at a time.** Multi-chain encoding collapses; complexes have to be
  passed as a single chain, and association is not modelled at all.
- **The reference-frame canonicalization assumes a well-defined shape.** For a
  structure whose inertia tensor is degenerate the Kabsch rotation can flip. Not
  a practical concern for proteins.
- **The in-package topology encoder is a fallback, not a trunk.** It encodes
  residue type, chain layout and sequence separation; it is not a pairformer
  over an evolutionary profile. Every transferable run so far used this
  fallback, because no ESMFold2 cache exists for those chains. Use the cache
  when it exists.

## Design notes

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

**The noise band follows the target.** `sigma_data` is ~1 A for a displacement,
not the 16 A of a whole structure, and `sample_flow_time` shifts the log-normal
band by `ln sigma_data` accordingly. Dropping that shift trains at `1/sigma_data`
of the intended noise level — a silent factor-of-16 bug in absolute mode.

**Geometry penalties belong at sampling time, not in the loss.** `bond_weight`
and `clash_weight` act on the `x0` prediction, which is a posterior *mean* and
so is smooth, while the clashes live in the *sample*. Training drove the clash
penalty down 11x and changed nothing that matters. The identical term applied as
a gradient correction during the ODE ([`md_operator.guidance`](src/md_operator/guidance.py))
cuts the energy of a generated frame 16-fold, costs nothing on any dynamics
metric, and needs no retraining.

**No per-step realignment in the sampler.** ESMFold2's sampler re-superposes the
state on the running prediction at every ODE step because structure prediction
generates a molecule with an arbitrary global pose. Here the pose is pinned by
the conditioning frame, so realigning would inject exactly the noise the
canonicalization removes.

**Warm start, zero-initialized.** When a pretrained checkpoint is used,
`state_linear` and the lag/temperature/flow-time embeddings are the only tensors
it cannot supply, and they are all zero-initialized, so a warm-started model
*starts* by reproducing the pretrained denoiser exactly and learns dynamics as a
departure from it. They also get a 10x learning-rate multiplier, since the
backbone is near a good solution while they start at zero.

## Tests

```bash
pytest -m unit        # fast, offline, CPU (~55 s, 234 tests)
pytest                # + the slow behavioural and full-size tests (~110 s, 265 tests)
```

The suite checks contracts rather than model quality: exact SE(3) equivariance,
the pretrained-weight load, window geometry, the encode/decode round trip,
padding invariance, sampler reproducibility, and that every trainable parameter
receives a gradient. The one exception is `test_learned_dynamics.py`, which
trains a small model on an Ornstein-Uhlenbeck process — whose transition density
is known in closed form — and checks that the *sampled* step grows with lag the
way the exact propagator does.

The five weight-compatibility tests need a sibling `mol_ensemble_gen` checkout
and skip cleanly without one.

## Documentation

| document | what is in it |
| --- | --- |
| [`architecture.md`](docs/architecture.md) | the forward pass: the canonical-frame round trip, the atom/token/atom backbone, how the lag enters `s`, the EDM preconditioning, and which 0.2M of the 131.9M parameters carry the operator semantics |
| [`training_scheme.md`](docs/training_scheme.md) | window construction, the flow/EDM equivalence, every term in the objective, and (section 8) the autocast bug that silently froze 100% of the weights for four runs |
| [`scope_and_limits.md`](docs/scope_and_limits.md) | what this approach can and cannot capture in principle, and which gaps are engineering rather than structural |
| [`sampling_efficiency.md`](docs/sampling_efficiency.md) | independent configurations per unit compute against real MD on the same GPU, and why the favourable ratio should not be quoted on its own |
| [`parallel.md`](docs/parallel.md) | DDP training, sharded inference, and the large-batch pilot that settled the batch/lr rule |
| [`flow_ab_protocol.md`](docs/flow_ab_protocol.md) | flow-matching vs EDM weighting, A/B tested over three seeds |
| [`specialist_runs.md`](docs/specialist_runs.md) | the BBA and Chignolin single-system runs, with the guidance and refinement results |
| [`atlas_protocol.md`](docs/atlas_protocol.md) · [`msr_cath2_protocol.md`](docs/msr_cath2_protocol.md) | the two transferable runs, and zero-shot transfer to the fast folders |
| [`msm.md`](docs/msm.md) | Markov state models of the fast folders: where the kinetics break |
| [`bba_1us.md`](docs/bba_1us.md) · [`long_rollout_systems.md`](docs/long_rollout_systems.md) | microsecond rollouts against DESRES |
| [`barnase_barstar.md`](docs/barnase_barstar.md) · [`atlas_fno.md`](docs/atlas_fno.md) | two negative results: protein association, and Fourier operator slots |
| [`prod_protocol.md`](docs/prod_protocol.md) | the production mixture: six corpora, temperature as an input |

## Relationship to the neighbouring packages

`mol_ensemble_gen` finetunes the same denoiser to reproduce *equilibrium
ensembles*, temperature-conditioned. This package is the *time* axis of the same
programme: it learns how the system moves between configurations rather than how
the configurations are distributed. The two share the backbone, and
`SystemConditioning.from_esmfold2_cache()` reads the conditioning that
`mol-ensemble-gen featurize-cache` already writes, so a cached domain needs no
refeaturization. When no cache exists, `learned_topology_conditioning` builds
weaker token conditioning from residue identity in-package.
