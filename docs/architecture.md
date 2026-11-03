# Model architecture

What the network is, what each piece is for, and which parts are inherited
rather than designed. Companion to
[`training_scheme.md`](training_scheme.md), which covers the objective and the
optimizer; this document stops at the forward pass.

---

## 1. What is being learned

Not a trajectory, and not a force field, but a family of Markov transition
kernels

```
G_tau : p(x_t) -> p(x_{t+tau})      represented as    p(x_{t+tau} | x_{t-(K-1)h..t}, tau, T)
```

One network covers the whole family because the lag `tau` is a continuous
*input*, the same way a diffusion model's noise level is. Three consequences
make this an operator rather than just a network:

- **Discretization invariance in space.** Every layer is pointwise over atoms or
  a kernel integral over them (attention with a learned pair bias). No layer has
  a fixed atom count, so the same weights act on any system size. The optional
  Fourier layer in section 3.1 is the only place this is *explicit* rather than
  incidental: a fixed count of retained modes is resolution independence by
  construction, not as a side effect of the layers happening to be pointwise.
- **A continuous parameter family.** `tau` can be queried at values never
  trained, so one model is the whole semigroup.
- **Composition.** `G_{t1+t2}` should equal `G_{t2} . G_{t1}`;
  `training.loss.SemigroupPenalty` can penalize the gap, and does not by default.

The step is **sampled, not regressed**. MD at finite lag is stochastic, and the
conditional mean `E[x_{t+tau} | x_t]` is not a physical structure — it is a blur
over every basin reachable in `tau`. An L2-regressed emulator converges to that
blur and then rolls out into it. So the model is generative: a conditional
flow-matching model whose velocity field is the propagator.

---

## 2. End-to-end data flow

Lab coordinates in, lab coordinates out. Everything between happens in a
canonical frame.

![Data flow from lab coordinates through the canonical frame and back](figures/dataflow.svg)

The same path in text, for a terminal:

```
history --> encode_window --> state --> [ MDPropagator <-> FlowOperator ODE ] --> y --> decode_target --> x[t+tau]
          (superpose + Kabsch)                     32 Heun steps                    (invert the transform)
```

`frames.py` owns both ends of that round trip deliberately. Inlining the
arithmetic in the trainer and again in the rollout is how the two silently
disagree; a sign error there would not crash, it would train an emulator that
rolls out into nonsense.

### The canonical frame, and what it costs

`encode_window` does two superpositions:

1. **Window superposition** — every history frame and the target are
   Kabsch-superposed onto the *last* history frame. This removes global
   tumbling, so the model learns conformational change rather than the solute
   rotating in its box. Without it the 1 ns target RMS was 8.5 A instead of
   1.95 A, almost all of it rotation.
2. **Canonicalization** — the result is rigidly moved onto a reference
   structure, giving a frame the network always sees the molecule in.

The price is stated plainly in the module docstring: the generated trajectory
lives in the frame of the structure it started from, with global rotation and
translation projected out, so `decode_target` inverts `encode_window` only up to
a rigid motion. That is the standard convention for an MD emulator.

### Why this gives exact SE(3) equivariance

The network is an ordinary coordinate transformer with no equivariant
machinery. Equivariance comes from the sandwich: a Kabsch superposition onto the
reference, the network, then the inverse transform. Because the superposition is
itself equivariant, the composite is *exactly* equivariant whatever the network
computes — not approximately, and not dependent on training. Verified to float32
precision in `tests/test_equivariance.py`, including through a multi-step
rollout.

The usual alternative, random-rotation augmentation, buys approximate
equivariance at the cost of spending model capacity on it. This buys exact
equivariance for the cost of two Kabsch solves.

---

## 3. The backbone

Three stages, atom -> token -> atom, which is the ESMFold2 all-atom diffusion
denoiser's shape, preserved name-for-name so its pretrained weights load.

![Atom-token-atom backbone with conditioning, both optional Fourier slots, and EDM preconditioning](figures/model_backbone.svg)

**AtomEncoder.** Concatenates reference position, formal charge, mask, element
one-hot and atom-name characters into `ATOM_FEATURE_DIM`, embeds to `c_atom`,
then adds two coordinate contributions:

- `coords_linear` is the pretrained 6-channel slot: the noisy target plus a
  self-conditioning estimate.
- `state_linear` is **new**, and carries the entire dependence on where the
  system currently *is*. Its weight is `[128, 6]` for `history_len=2`, and it is
  zero-initialized.

Three sliding-window-attention blocks follow, with a window of 128 atoms, then
atoms are mean-aggregated into tokens, one per residue, with masked atoms
routed to a scratch row that is dropped, so padding never enters a token's
mean.

**Token transformer.** 12 blocks of attention with pair bias plus adaLN
conditioning on `s`, over `c_token=768` with a `c_z=256` pair representation.
This is 91% of the parameters.

**Optional Fourier layers.** Two slots, both residual on `a_tok`, both a stack
of `N` blocks, both off by default: `fno_pre_layers` between the atom encoder
and the token transformer, `fno_post_layers` between the transformer and the
decoder. See section 3.1.

**AtomDecoder.** Broadcasts token features back to atoms, adds the encoder's
skip connections, runs three more SWA blocks and reads out a `[B, A, 3]` update.

### 3.1 The Fourier layer

Attention mixes tokens pairwise at `O(L^2)`. A Fourier neural operator layer
mixes them globally at `O(L log L)` by multiplying in the frequency domain
along the residue axis, and it is the one place in this model where
discretization invariance is *explicit* rather than a property of the layers
happening to be pointwise: a fixed count of retained low modes means the same
learned kernel acts on a 40-residue domain and a 100-residue one.

```
a_tok -> LayerNorm -> lift to 128 -> zero-pad to 2L -> rFFT
                                        |
                        keep 16 low modes, mix channels per mode
                                        |
         <- project to 768 <- + local <- irFFT, crop to L
```

Two slots are available, and the difference between them is *when* the global
mixing happens relative to attention:

| slot | config | position |
| --- | --- | --- |
| pre | `fno_pre_layers: N` | after the encoder's scatter to tokens and the `s` injection, before the token transformer |
| post | `fno_post_layers: N` | after the token transformer, before the decoder |

`fno_layer: true` is the old spelling of `fno_post_layers: 1` and still works;
it is normalized away at config construction, and setting it alongside a
different `fno_post_layers` is an error rather than a silent precedence rule.
Checkpoints written before the post slot took a count name their parameters
`spectral.*` rather than `spectral.0.*`;
`model.propagator.rekey_legacy_spectral` renames them on load, so
`runs/bba_1fme_fno` still opens.

The pre stack is placed after `s` is added rather than before, so those blocks
see the noise level and the lag -- the conditioning the operator is defined by
-- instead of mixing raw token geometry. Both use the same `SpectralMixing`
block and the same `fno_modes` / `fno_width`, so they cost 0.739M each.

Four details are load-bearing, and three of them are about not breaking
something that already works.

* **Lift before mixing.** The complex weight is `[modes, width, width]`. At the
  token width of 768 that is 18.9M parameters for one layer, 14% of the model;
  lifting to 128 first costs **0.739M**, which is 0.6%.
* **Zero-init projection.** The output projection starts at zero, so the block
  contributes exactly nothing at initialization and a warm-started model still
  reproduces the pretrained denoiser bit for bit. `spectral.` is in
  `NEW_HEAD_PREFIXES`, so the warm-start loader expects these tensors to be
  missing and the trainer gives them the 10x learning-rate multiplier.
* **Zero-padding to 2L.** A protein chain is not periodic, but the DFT assumes
  it is, which would make the N- and C-termini neighbours. Padding to twice the
  length and cropping back suppresses that; measured, a perturbation at the
  C-terminus moves the N-terminus *less* than it moves the middle.
* **Autocast off for the transform.** Under bf16, cuFFT dispatches to
  ComplexHalf, which PyTorch flags as experimental. Same reasoning as `kabsch`.

Padding tokens are masked before the transform, which matters more here than
elsewhere: an FFT smears any padded tail across every mode rather than leaving
it in its own row.

Off by default. Turning it on adds parameters the pretrained denoiser cannot
supply, so a checkpoint trained without it will not load into a model built
with it.

#### Measured on BBA, and it does nothing

`examples/train_bba_1fme_fno.yaml` is the baseline config plus the three FNO
flags and a different output directory, nothing else, so the comparison is
attributable. 20,000 steps from the same warm start, scored with the same
`eval_bba.py` invocation.

| | baseline | `post x1` | `pre x2` | `pre2+post2` | MD |
| --- | --- | --- | --- | --- | --- |
| lag response | 78% [61,100] | 79% [62,101] | 80% [63,103] | 79% [62,102] | -- |
| semigroup `composed/direct` | 1.081 | 1.073 | 1.043 | 1.060 | 1 |
| **bond RMS** | **0.1309 A** | **0.1266 A** | **0.1222 A** | **0.1202 A** | 0.046 A |
| per-atom mobility, pearson | 0.815 | 0.810 | 0.819 | 0.817 | 1.0 |
| coverage inside MD's band | 93% | 93% | 92% | 94% | 100% |
| training time | 38 min | 60 min | 43 min | 42 min | -- |

**Everything dynamical is flat.** The lag-response intervals overlap almost
completely. The semigroup ratio looked like it was drifting toward 1 across the
first three (1.081, 1.073, 1.043), which is why the four-block run was worth
making: it came back at 1.060, so the drift was the +-0.055 interval and not a
trend.

**Bond geometry is not flat, and the default sampling hid it.**
`bonded_geometry` uses four start points, which on this project is the
configuration that has produced wrong numbers before. Re-measured at 48 starts
with a bootstrap over them:

| | bond RMS | 95% CI | vs baseline |
| --- | --- | --- | --- |
| baseline | 0.1309 A | [0.1292, 0.1326] | -- |
| `post x1` | 0.1266 A | [0.1253, 0.1280] | -0.0043 [-0.0065, -0.0021] |
| `pre x2` | 0.1222 A | [0.1206, 0.1239] | -0.0087 [-0.0110, -0.0064] |
| `pre2+post2` | 0.1202 A | [0.1188, 0.1216] | -0.0107 [-0.0129, -0.0085] |

Monotone in the number of blocks, every difference significant, no interval
overlapping another. Four blocks remove 8% of the bond RMS, or about 13% of
the model's excess over MD's 0.046 A floor.

#### The control says it was capacity, not Fourier

The bond-RMS effect was suspicious in a specific way: the blocks added global
mixing *and* 2.96M parameters of depth, and the improvement landed on *local*
geometry, which is the last thing a global mixer should improve. So
`fno_block: pointwise` fills the same slots with the same block minus the
mixing -- the FFT and its per-mode channel weight become a two-layer MLP
applied at each token independently. The parameter count is matched exactly,
134,851,206 either way, so the two runs differ in one thing.

| | bond RMS | 95% CI | vs baseline |
| --- | --- | --- | --- |
| baseline | 0.1309 A | [0.1292, 0.1326] | -- |
| `pre2+post2`, spectral | 0.1202 A | [0.1188, 0.1216] | -0.0107 [-0.0129, -0.0085] |
| `pre2+post2`, **pointwise control** | **0.1197 A** | [0.1183, 0.1212] | -0.0112 [-0.0134, -0.0089] |

Bootstrapped against each other over the same start points, spectral minus
control is **+0.00047 [-0.00149, +0.00241] -- not separated**. The control is
if anything marginally better. Every other metric agrees: lag response 81%
[64, 104] against 79% [62, 102], semigroup 1.055 against 1.060, mobility 0.812
against 0.817, coverage 96% against 94%.

**So the Fourier structure is not the active ingredient.** What improved bond
geometry was 2.96M extra parameters in those positions; the spectral mixing
contributed nothing measurable on top. On this system the FFT, the mode
truncation, the zero-padding and the autocast-disabled float32 region are
complexity that buys nothing, and a plain MLP of the same size does the same
job.

That verdict is scoped to BBA. 28 residues means the token transformer's
attention is already global over every token, so the one thing the Fourier
block offers -- global mixing at `O(L log L)` instead of `O(L^2)` -- is
worthless against an `O(L^2)` of 784. The experiment that would actually test
the layer needs a protein long enough for attention to be the bottleneck. Until
then the honest summary is: correctly implemented, nearly free, harmless, and
indistinguishable from spending the same parameters on depth.

Every dynamics metric is unchanged within noise, and the layer buys nothing
measurable downstream.

**The training times in that table are not a cost measurement, and an earlier
version of this section wrongly quoted them as one** ("55% more wall-clock").
The machine is shared and the runs were launched days apart under different
load. The later `fno_pre_layers: 2` run -- *two* blocks -- finished in 43
minutes against the baseline's 38, which cannot be reconciled with one block
costing 55%. Benchmarked directly instead, four interleaved passes of 60
steps each at batch 32:

| config | s / step | within-config spread |
| --- | --- | --- |
| baseline | 0.0713 | 0.0115 |
| post x1 | 0.0718 | 0.0006 |
| post x2 | 0.0721 | 0.0190 |
| pre x1 | 0.0631 | 0.0164 |
| pre x2 | 0.0694 | 0.0109 |

The spread within a config exceeds the differences between configs, the
ordering is not monotonic in block count, and two configurations time *faster*
than the baseline, which is impossible. The honest statement is that the
per-step cost of a Fourier block is **below what this machine can resolve**,
which is consistent with its 0.6% parameter share and rules out anything like
55%.

![Training and validation loss for the baseline against the Fourier-layer run](figures/training_loss_fno.svg)

The objective is the one place it *does* show, and only just. Over the last
10,000 steps the Fourier run's loss is lower by 0.0013 +- 0.0002 -- a 0.9% gap
whose spread is six times smaller than its mean, so it is systematic rather
than noise -- and the final validation loss is 0.1488 against 0.1502. That is a
real improvement in the thing being optimized, and it buys nothing in the lag
response, the semigroup ratio, mobility, bond geometry, clashes or coverage.

Which is the same lesson as the three failed penalties in
[`training_scheme.md`](training_scheme.md), arriving from the other direction:
there, terms that moved the loss a lot left the samples alone; here, a change
that moves the loss slightly leaves them alone as well. On this model the
training objective and the sampled metrics are only loosely coupled, and a
0.9% loss improvement is not evidence of anything a user would notice.
Regenerate the figure with `python examples/plot_training_loss.py`.

One number looks different and is not claimed: the rollout collapses further
toward the folded basin with the layer on (mean CA-RMSD 3.73 A against 4.65 A,
folded fraction 24% against 17%, where MD is 7.24 A and 4%). That statistic has
no error bar here, and it is the same folded-fraction measure that has been
reported wrongly three times on this project -- it swung from 10.0% to 0.8%
between two rollouts of one model. Treat it as unmeasured, not as evidence the
layer hurts.

**Why this result is weak evidence against the layer.** BBA has 28 residues.
The token transformer runs full attention over 28 tokens in 12 blocks, so it is
*already* global, and cheaply. An `O(L log L)` global mixer has nothing to offer
a model whose `O(L^2)` is 784. The argument for an FNO is asymptotic in `L`, and
this test placed it where that argument is weakest. What it does establish is
that the layer is correctly implemented, costs what it costs, and does not
damage anything -- including exact equivariance. Whether it earns its place on a
200-residue system is untested, and is the only version of this question worth
asking next.

### 3D RoPE on the reference conformer

Atom attention is positioned by rotary embeddings built from `ref_pos` — the
*reference conformer's* idealized local geometry — and `ref_space_uid`, one id
per residue. So the rotary channels encode intra-residue spatial layout and
residue separation, not the live simulation frame. This is what the pretrained
weights expect, which is precisely why the live MD frame enters through the
coordinate channels instead of being substituted here. `config.py` validates the
frequency budget (`3 * n_spatial_per_axis + n_uid_pairs <= head_dim / 2`) and
raises rather than silently truncating.

---

## 4. Conditioning: `s` and `z`

Everything that is not a coordinate enters through two tensors.

`z` is `[B, L, L, c_z]`, built from the trunk pair representation and an
AF3-style relative position encoding. It depends on nothing that varies within a
sampling ODE, so it is computed once and cached — it is the only `O(L^2 c_z)`
tensor in the model, and the only superlinear cost.

`s` is `[B, L, c_token]`, and is a **sum**. That is the whole design:

```
s  =  s_proj(norm(s_inputs))                      sequence / trunk identity
   +  noise_proj(norm(fourier(0.25*ln(sigma/sigma_data))))    EDM noise level
   +  scalars["flow_time"](2*t - 1)                flow time, centred
   +  scalars["lag"](ln(tau / tau_ref))            <- the operator parameter
   +  scalars["temperature"]((T - T_ref) / T_scale)
   +  two residual transition blocks
```

Each continuous knob goes through the identical `ScalarConditioner`: fixed
random Fourier features, LayerNorm, linear projection to `c_token`, added to
`s`. Adding a new knob is one line, and all of them inherit the zero-init
behaviour below.

Two feature choices are load-bearing:

- **The lag is logarithmic**, `ln(tau / tau_ref)`. Lags span decades and the
  physics is roughly self-similar in `log tau` — the displacement distribution
  widens smoothly with it in the diffusive regime — so interpolation between
  trained lags is close to linear.
- **The noise feature is `0.25*ln(sigma/sigma_data)` verbatim from upstream.**
  Kept unchanged so warm-started weights see the input distribution they were
  trained on.

---

## 5. EDM preconditioning

The propagator is a denoiser, not a raw network. Input and output are both
scaled so the network sees unit-variance inputs and predicts a residual at every
noise level:

```
in:   r = y_noisy / sqrt(sigma^2 + sigma_data^2)

out:  D(y; sigma) = [sigma_data^2 / (sigma_data^2 + sigma^2)] * y_noisy
                  + [sigma_data * sigma / sqrt(sigma_data^2 + sigma^2)] * update
```

At small `sigma` the skip term dominates and the network only nudges; at large
`sigma` the network supplies the whole answer. The output is masked by
`ref_mask`, so padding atoms are exactly zero.

`sigma_data` is the EDM data scale of the **target**, and it follows
`config.target`: about 1 A for a displacement against the pretrained 16 A for a
whole structure. Getting this wrong shifts the entire effective noise band —
see `training_scheme.md` on the `ln sigma_data` shift.

---

## 6. Flow matching on top of an EDM denoiser

`FlowOperator` wraps the propagator. Flow matching lives on the linear path
`y_s = (1-s) y0 + s*eps` and wants a velocity `v = eps - y0`; the propagator is
an `x0`-predictor. They are the same model under one change of variables:

```
y_s / (1 - s) = y0 + sigma*eps        with      sigma = s / (1 - s)

y0_hat = D(y_s / (1-s); sigma)        v_hat = (y_s - y0_hat) / s
```

That identity is what lets a flow-matching objective train weights pretrained as
an EDM denoiser, and the `1/s` factor is why velocity matching is a
`1/s^2`-weighted `y0` regression.

### 6.1 The parameterization is not the difference

It is tempting to read "switch the core from diffusion to flow matching" as
"make the network predict `v` instead of `x0`". On this path, with each
parameterization given *its own* optimal preconditioning, that change is
nothing at all.

Derive the velocity coefficients the way Karras derives the EDM ones — unit
variance in, unit variance asked for. Writing `v_hat = c_skip*y_t + c_out*F` and
minimizing `Var[F*]` over `c_skip`, with `D = t^2 + sigma_d^2 (1-t)^2`:

```
c_in = 1/sqrt(D)        c_skip = (t - sigma_d^2 (1-t)) / D        c_out = sigma_d/sqrt(D)
```

Substitute `sigma = t/(1-t)` into EDM's coefficients, fold in the `y_t/(1-t)`
rescaling, and compare:

| | EDM `x0` | velocity |
| --- | --- | --- |
| input scale on `y_t` | `1/sqrt(D)` | `1/sqrt(D)` |
| `y0_hat` coefficient on `y_t` | `sigma_d^2 (1-t)/D` | `sigma_d^2 (1-t)/D` |
| `y0_hat` coefficient on `F` | `+sigma_d t/sqrt(D)` | `-sigma_d t/sqrt(D)` |

Identical, to float64, except for a sign the output weights absorb. The two
cannot represent different functions and cannot train to different optima.
`test_velocity_preconditioning_is_edm_with_the_branch_negated` checks this
rather than trusting it.

So anything a flow-matching core buys has to come from somewhere else. There
are three somewheres, and they are separable.

### 6.2 What the velocity view does buy: no division

`MDPropagator.forward(..., return_velocity=True)` reads `v` off the residual
branch directly. The alternative, `(y_t - y0_hat)/t`, divides a quantity that is
itself vanishing, so its relative error grows like `1/t` — and the last steps of
a flow ODE are exactly where `t` is smallest. Measured on one window:

| `t` | relative disagreement |
| --- | --- |
| 0.5 | 2e-7 (float32 roundoff) |
| 1e-2 | 6e-6 |
| 1e-4 | 5e-4 |
| 1e-5 | 4e-3 |

Because the identity above is exact, this works on checkpoints trained as EDM
denoisers. Nothing needs retraining to sample as a flow.

### 6.3 The solver, and where it actually wins

`sample(space=...)` integrates either the EDM probability flow in `sigma`
(default) or `dy/dt = v(y_t, t)` in `t`. These are one ODE under
`sigma = t/(1-t)`, so refining the grid has to close the gap between them —
`test_the_two_solver_spaces_converge_to_each_other` fails if a sign or a
`(1-t)` is wrong, because then the gap survives refinement.

What is left is discretization. On BBA (`runs/bba_1fme_fixed`, 24 starts x 8
samples at a 5 ns lag, paired on the seed, scored as RMSD to a 256-step
reference; `examples/compare_ode_solvers.py`):

| steps | `sigma`/karras | `t`/karras | `t`/linear | `t`/shifted |
| --- | --- | --- | --- | --- |
| 4 | 1.992 A | **0.942 A** | 1.919 A | 1.134 A |
| 8 | 0.392 A | 0.386 A | 1.248 A | 0.501 A |
| 16 | 0.116 A | 0.125 A | 0.640 A | 0.179 A |
| 32 | 0.040 A | 0.041 A | 0.247 A | 0.042 A |

Repeated on NuG2 (`runs/nug2_long`, 56 residues, inside one held-out block so
the non-stationary split cannot contribute), the same shape appears one step
count later:

| steps | `sigma`/karras | `t`/karras | `t`/linear | `t`/shifted |
| --- | --- | --- | --- | --- |
| 4 | 0.949 A | **0.348 A** | 0.484 A | 0.347 A |
| 8 | 0.179 A | **0.131 A** | 0.210 A | 0.144 A |
| 16 | 0.042 A | 0.043 A | 0.069 A | 0.047 A |
| 32 | 0.010 A | 0.014 A | 0.020 A | 0.011 A |

The two systems are not on the same scale — MD moves 5.55 A per 5 ns step on
BBA and 1.97 A in this NuG2 block, which is 86% folded — so read the four-step
row as a fraction of the motion being predicted:

| | `sigma` | `t` |
| --- | --- | --- |
| BBA, 28 res | 36% of the step | 17% |
| NuG2, 56 res | 48% of the step | 18% |

The flow solver lands at the same ~18% on both while the sigma solver degrades
with size, so the advantage **grows** with the chain rather than being a
property of the smaller system: -53% on BBA against -63% on NuG2, and on NuG2 it
still leads at eight steps (-27%) where on BBA it had already drawn level.

and the structures that come out of a four-step solve:

| steps | BBA, `sigma` | BBA, `t` | NuG2, `sigma` | NuG2, `t` |
| --- | --- | --- | --- | --- |
| 4 | 0.999 A | **0.218 A** | 0.536 A | **0.213 A** |
| 8 | 0.188 A | 0.159 A | 0.191 A | 0.172 A |
| 32 | 0.129 A | 0.129 A | 0.150 A | 0.150 A |

**The flow solver is a few-step solver.** At four steps it halves the
discretization error and takes bond RMS from 1.0 A — structures that are simply
broken — to 0.22 A, and to 0.21 A on NuG2 from 0.54 A. By eight to sixteen steps
the advantage is gone, and at the default thirty-two the two agree to within the
error bar, which is what section 6.1 predicts. That matters because a rollout
pays the step count *per frame*: the regime where this helps is the regime where
long rollouts are affordable.

So `space="auto"`, the default of `sample`, `Sampler`, `md-operator rollout`
and the eval scripts, integrates in `t` at 8 steps or fewer and in `sigma`
above that (`AUTO_T_MAX_STEPS`). Above 8 steps it *is* the sigma solver, bit for
bit, so every number recorded at 16 or more steps stands. The cut-off was
re-measured on all four objectives of the flow A/B (`docs/flow_ab_protocol.md`,
Stage 3). On every one, `t` was 47-54% closer at 4 steps, the two were even at
8, and `sigma` was closer at 16 and 32. The gap at 16-32 steps is at most
0.05 A.

**But "closer to the converged draw" is a per-step score, and rollouts disagree
with it.** A paired evaluation was run on the three EDM seeds with the full A/B
endpoints (`runs/flowab_40000/solver_test/comparison_{4,8}.txt`). The
converged model at 32 steps folds 22% of the time; MD folds 3.5%.

| | `sigma` 4 | `t` 4 | `sigma` 8 | `t` 8 |
| --- | --- | --- | --- | --- |
| bond RMS | 0.83 A | **0.30 A** | 0.28 A | **0.25 A** |
| mean closest contact | 0.72 A | **0.97 A** | 0.97 A | 1.00 A |
| semigroup ratio | 1.034 | 1.027 | 1.061 | 1.047 |
| folded fraction, 200-step rollout | 0.8% | **44%** | 15% | 31% |
| inside MD's p1-p99 band | 97% | 85% | 95% | 91% |
| step at 1 ns / 625 ns (MD 2.75 / 8.50 A) | 3.93 / 8.91 | 2.25 / 6.94 | 2.97 / 7.70 | 2.55 / 7.30 |

The few-step `t` solver under-steps every lag, by 15-18% at 4 steps. Over a
rollout that compounds into collapse toward the native fold. The few-step
`sigma` solver over-steps, and that diffuses the chain outward. Each solver is
biased in its own direction around the converged model, and the error does not
average out over a rollout. `t` is better on chemistry, and `sigma` lands closer
to MD's ensemble, but only because its error happens to point that way.

The **lag fraction** also stops meaning conditioning at these budgets. It is a
ratio of two step sizes, and the solver shrinks or stretches the short and long
lags unequally. That is how `t` at 4 steps scores 99% (the converged model
scores 83%) while every absolute step is too short. At fewer than 16 steps,
read the absolute steps, not the ratio.

So `auto` is the right default for single-step draws, and wrong for long
rollouts that are meant to sample an ensemble. For those, use 16 steps or more,
where the two spaces agree.

What it does not do is beat the converged answer. A four-step draw still sits
0.35-0.94 A from where the same model goes with 256 steps, which is 17-18% of
the step being predicted. Whether that is tolerable is a question about the
application, not about the solver.

Note which part of "flow matching" is doing the work. Keeping the integration
variable but taking flow matching's usual uniform-in-`t` grid is worse at nearly
every step count on both systems, and the shift that is supposed to rescue it
only narrows the gap — on NuG2 `shifted` matches Karras on displacement at four
steps but leaves bond RMS at 0.364 A against 0.213 A, so it buys the number and
not the structure. The geometric Karras placement is load-bearing, and
`flow_time_grid`'s
default keeps it precisely so the comparison above isolates the variable rather
than confounding it with the grid.

The `shifted` column is also a worked example of what a broken schedule looks
like in this table. Before its endpoints were fixed it read 0.445 A at 16 steps
and 0.518 A at 32 — *rising* with refinement, because the shift was applied to
the times rather than to a unit interval and the grid stopped at
`3*t_min/(1+2*t_min)` instead of `t_min`, leaving the sample noisy. An error
that does not fall when steps are added is never discretization; it is a bug in
the schedule. `test_every_schedule_actually_reaches_both_ends` is the guard.

### 6.4 The objective

Literal conditional flow matching is `weighting="velocity"` — `1/t^2` on the
`y0` residual, which `test_velocity_weighting_is_literally_the_flow_matching_loss`
checks equals `||v_hat - v||^2`. Scoring each noise level by its weight times
the posterior variance a perfect denoiser is left with, the share of the
gradient above `sigma_data` runs:

| weighting | high-noise share |
| --- | --- |
| `edm` | 50% |
| `min_snr` | 62% |
| `velocity` | 73% |
| `uniform` | 84% |

So flow matching's own weighting sits on the *helpful* side of the axis in
`scope_and_limits.md` section 3.1 — the one where starving high noise starved
lag conditioning — between `min_snr` and `uniform`.
`examples/train_bba_1fme_flow.yaml` is the A/B that changes only this.

Its *time distribution* is the trap. `time_dist="logitnormal_t"` is the flow
convention, logit-normal in path time with no `ln sigma_data` shift. Adopting it
at its usual `p_mean` would move the median sigma from 3.98 to 0.99 and the
high-noise share from 73% to 45%; at the ESMFold2 `p_mean` of -1.2 it reaches
21%, which is the band the mdCATH runs trained in and the reason their lag
response came out at 9% and -2%. `logitnormal_t` with `p_mean = ln sigma_data`
is numerically identical to the band already in use, so adopting the convention
wholesale costs something and buys nothing.

---

### Sampling, otherwise

Heun, 32 steps by default, on a Karras `rho=7` grid scaled by `sigma_data`. Two
deliberate departures from the ESMFold2 sampler it derives from:

- **No per-step rigid alignment and no per-step random augmentation.** Upstream
  needs them because structure prediction generates an arbitrary global pose.
  Here the pose is pinned by the conditioning frame; re-aligning would inject
  exactly the pose noise canonicalization exists to remove.
- **The sigma grid follows the target scale** rather than being hard-coded to a
  whole-structure 16 A.

`sample` takes a `guidance` hook, which is where sampling-time steric correction
attaches. That turned out to matter: the same penalty in the training loss acts
on the `x0` posterior mean, which is smooth, while clashes live in the sample.
In `t` space the hook still corrects `y0`, and a `y0` correction of size `d`
implies a velocity correction of `d/t` — the one place that path divides by `t`,
and it is the correction being amplified, not the prediction.

---

## 7. Warm start, and why the heads are zero-initialized

The backbone is the ESMFold2 denoiser name-for-name, so a released checkpoint
loads into it unchanged: **350 tensors**, including the native flow-time head,
whose upstream names are translated on the way in by `_UPSTREAM_ALIASES`. A
flow-finetuned checkpoint therefore donates a *trained* flow-time embedding
rather than leaving it to be relearned.

This is the single most valuable design decision in the package. The hard,
slow-to-learn part of this problem is all-atom protein stereochemistry, and
those weights already contain it. What is left to learn is dynamics.

Everything dynamical is added as zero-initialized heads:

| fresh tensor group | tensors | what it is |
| --- | --- | --- |
| `conditioning.scalars.lag.*` | 5 | 2 Fourier buffers + LayerNorm + zero-init projection |
| `conditioning.scalars.temperature.*` | 5 | same, when temperature conditioning is on |
| `atom_encoder.state_linear.weight` | 1 | the whole dependence on current position |

Eleven tensors, which is what the trainer reports at startup. Because the
projections start at exactly zero, a warm-started model begins life reproducing
the pretrained denoiser *exactly* and learns dynamics as a departure from that
identity, rather than from a perturbed model. The trainer gives these heads a
10x learning-rate multiplier to compensate for starting from zero.

### Parameter budget

| component | params | share |
| --- | --- | --- |
| token transformer | 120.4M | 91.3% |
| conditioning `s` transitions | 7.1M | 5.4% |
| atom encoder | 0.99M | 0.7% |
| atom decoder | 0.94M | 0.7% |
| conditioning `z` transitions | 0.79M | 0.6% |
| `s_to_token` | 0.59M | 0.4% |
| **scalar conditioners** (`flow_time` + `lag`) | **0.39M** | **0.3%** |
| everything else | 0.68M | 0.5% |
| **total, default config** | **131.9M** | |
| *(optional)* `SpectralMixing`, per block | *0.74M* | *0.6%* |
| *total with `fno_layer=True`* | *132.6M* | |
| *total with `fno_pre_layers=2`* | *133.4M* | |

Both stacks are linear in depth, asserted rather than assumed.

Counts are for the default config, where `lag_conditioning` and
`flow_time_conditioning` are on and `temperature_conditioning` is off; turning
temperature on adds another 0.20M. Of the 0.39M above, only the `lag` half is
genuinely fresh -- `flow_time` arrives trained via the upstream aliases -- so
the truly new weights are about 0.20M plus the 768-parameter `state_linear`.

The dynamics heads are 0.3% of the model. Whether lag conditioning works is
decided by ~0.2M parameters sitting on top of 131.5M pretrained ones, which is
worth keeping in mind when reading the lag-response numbers: a very small part
of the network carries the entire operator semantics, and when a trainer bug
stopped its gradient the loss curve looked perfectly healthy. The Fourier layer
is in the same position -- 0.6% of the model, zero-initialized, carrying a
property the other 99.4% does not express.

---

## 8. Caching inside a sampling ODE

Three things do not depend on the noise level, and a `cache` dict passed through
`forward` memoizes them across the 32 ODE steps:

- `z`, the pair representation — the only `O(L^2)` tensor
- `c_base`, the atom-feature embedding
- the RoPE `(cos, sin)` tables

Nothing in the cache depends on `sigma`, `flow_t` or `tau`, so this is exact
rather than an approximation.

---

## 9. Where this design is weak

Honest limits that follow from the architecture rather than from training:

- **Only positions are modelled.** No velocities, solvent or box. The emulated
  process is the position marginal of the real dynamics, which is *not* Markovian
  — it is approximated here by conditioning on a short history, with
  `history_len=2` giving one finite-difference velocity channel.
- **The canonical frame projects out global motion**, so rotational diffusion is
  not available from a rollout even in principle.
- **No energy function closes the loop.** Nothing pulls a generated frame back
  onto the physical manifold, which is why raw samples clash and why long
  rollouts can leave the physical range entirely.
- **The reference conformer is baked into the positional encoding.** The model
  is told which molecule it is propagating through `ref_pos`, `s_inputs` and
  `z_trunk`; a system with no ESMFold2 cache falls back to `TopologyEncoder`,
  which reconstructs residue identity and chain layout but not an evolutionary
  profile. That is enough to specify *which* molecule, and far short of what a
  fold-from-sequence model needs.

---

## Reading the code

| file | contents |
| --- | --- |
| [`config.py`](../src/md_operator/config.py) | every shape, plus the operator semantics; validates the RoPE budget |
| [`system.py`](../src/md_operator/system.py) | `SystemConditioning`: topology, trunk cache, reference structure |
| [`frames.py`](../src/md_operator/frames.py) | canonicalization, window superposition, state features, decode |
| [`model/propagator.py`](../src/md_operator/model/propagator.py) | `MDPropagator`, the encoder/decoder, warm-start loader |
| [`model/conditioning.py`](../src/md_operator/model/conditioning.py) | `s` and `z`, the scalar conditioners, the topology fallback |
| [`model/blocks.py`](../src/md_operator/model/blocks.py) | attention, 3D RoPE, transitions, `ScalarConditioner`, `SpectralMixing` |
| [`model/flow.py`](../src/md_operator/model/flow.py) | flow matching, the sampling ODE, the guidance hook |
| [`model/geometry.py`](../src/md_operator/model/geometry.py) | Kabsch, rigid transforms, RMSD; autocast-disabled where needed |

The two figures are hand-authored SVG in [`figures/`](figures/) -- the SVG is the
source, there is no generation script to drift out of date. Edit and re-render
with any SVG tool; the numbers in them come from `MDOperatorConfig` defaults and
a parameter count of `MDPropagator()`.
