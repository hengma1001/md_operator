# Training scheme and loss function

How `md_operator` turns MD trajectories into a trained propagator: what one
training example is, how the regression target is built, what is actually
minimized, and where the scheme is currently known to be wrong.

Notation: `x_t` is an all-atom structure in Angstrom, `τ` the lag, `T` the
thermostat temperature, `A` the padded atom count, `K = history_len`.

---

## 1. The object being learned

Not a trajectory and not a force field, but the family of Markov propagators

```
G_τ : p(x_t) → p(x_{t+τ})
```

represented by its transition kernel `p(x_{t+τ} | x_{t−(K−1)τ..t}, τ, T)`. The
lag is an *input*, so one set of weights is the whole semigroup.

The step is **sampled**, never regressed. MD at finite lag is stochastic, and the
conditional mean `E[x_{t+τ} | x_t]` is not a physical configuration — it is an
average over every basin reachable in `τ`. An L2-regressed emulator converges to
that blur and then rolls out into it.

---

## 2. One training example

From [`data/trajectory.py`](../src/md_operator/data/trajectory.py):

1. Draw a lag `τ`, **log-uniform** over `[lag_frames_min, lag_frames_max]`.
   Log-uniform because the interesting physics — bond vibration, rotamer flips,
   loop motion, domain motion — is spread over decades, and a uniform draw
   spends almost all its samples in the slowest decade.
2. Take `K` history frames **spaced `τ` apart**, ending at `x_t`.
3. Take the target `τ` further on: `x_{t+τ}`.

The history spacing follows the lag rather than a fixed stride, and this is
load-bearing rather than cosmetic. During rollout the only frames available are
the ones the model itself produced, which are `τ` apart; a fixed-stride history
would feed the velocity channel at the wrong time scale from the first generated
step onward. `history_spacing: fixed` restores the naive behaviour for ablation.

---

## 3. Building the target

From [`frames.py:encode_window`](../src/md_operator/frames.py). Two
superpositions, with different jobs.

```python
last = history[:, -1]

# (a) superpose every frame of the window onto the conditioning frame
weights = mask.to(history.dtype)
aligned = [apply_rigid(kabsch(history[:, i], last, weights), history[:, i])
           for i in range(history.shape[1] - 1)]
history = torch.stack([*aligned, last], dim=1)
target  = apply_rigid(kabsch(target, last, weights), target)

# (b) canonicalize: Kabsch the conditioning frame onto the reference structure
transform = canonical_transform(last, reference_xyz, mask)
hist_can  = apply_rigid(transform, history)
tgt_can   = apply_rigid(transform, target)

y = tgt_can - hist_can[:, -1]          # target == "displacement"
y = y * mask.unsqueeze(-1)
```

**(a) removes global tumbling and diffusion.** MD is stored in lab coordinates
where the solute tumbles freely. Measured on mdCATH: heavy-atom RMS displacement
over 1 ns is **8.5 A raw and 1.95 A superposed**, for a protein with radius of
gyration 12.9 A. Without this the target is mostly rigid-body noise — isotropic
and unpredictable — and the conformational change is a small perturbation buried
under it. Controlled by `superpose_window` (default on).

**(b) makes the whole propagator exactly SE(3)-equivariant.** The backbone is an
ordinary coordinate transformer with no equivariant structure, so instead of
rebuilding it, the network is sandwiched between a Kabsch superposition onto the
reference and its inverse. Because that transform is itself equivariant, the
composite is exactly equivariant whatever the network does — verified to float32
precision through a multi-step rollout in `tests/test_equivariance.py`. The
reference is centred, so the canonical frame sits at the origin and the
simulation box offset never reaches the network.

The network's state input is positions then backward differences, scaled
separately because they differ by an order of magnitude:

```
state = [ x_t / state_position_scale,
          (x_t − x_{t−τ}) / state_velocity_scale, ... ]        # [B, A, 3K]
```

`decode_target` inverts all of this, so a sampled `y` returns to lab
coordinates — up to the rigid motion (a) deliberately removed.

---

## 4. Flow matching, written as a weighted x₀ regression

The propagator is an EDM `x₀`-predictor `D(y; σ)`. Flow matching lives on the
linear path

```
y_s = (1 − s)·y₀ + s·ε ,    ε ~ N(0, I) ,   s: 0 = data → 1 = noise
```

and wants a velocity `v = dy_s/ds = ε − y₀`. The two are the same model under a
change of variables:

```
y_s / (1 − s) = y₀ + σ·ε        with   σ = s / (1 − s)
```

so `ŷ₀ = D(y_s/(1−s); σ)`, and substituting `ε = (y_s − (1−s)y₀)/s`:

```
v̂ = (y_s − ŷ₀) / s        ⟹        ‖v̂ − v‖² = ‖ŷ₀ − y₀‖² / s²
```

**Velocity matching is exactly x₀ matching at weight `1/s²`.** That identity is
why a flow-matching objective can train weights pretrained as an EDM denoiser,
and why the loss below is written as an `x₀` regression: it keeps the network's
EDM preconditioning intact and makes the weighting an explicit, swappable choice
instead of an accident of parameterization.

Training works directly in EDM space (`y_noisy = y + σ·ε`), which is the variable
the preconditioner expects.

---

## 5. The loss

From [`training/loss.py`](../src/md_operator/training/loss.py):

```python
t, sigma = sample_flow_time(b, time_dist=..., p_mean=..., p_std=...,
                            sigma_data=cfg.sigma_data)
eps      = randn_like(y) * mask
y_noisy  = y + sigma[:, None, None] * eps

y_hat = model(y_noisy, sigma, system=..., state=..., lag_ps=..., 
              temperature_k=..., flow_t=t, self_cond=...)

err  = _masked_mean_sq(y_hat - y, mask)        # per example, over real atoms only
loss = (noise_weight(sigma, t) * err).mean()
```

### 5.1 The noise draw

```
σ = σ_data · exp(p),   p ~ N(p_mean, p_std)     ⟺     t = sigmoid(ln σ_data + p)
```

**The `ln σ_data` shift is load-bearing.** Dropping it trains at `1/σ_data` of
the intended noise level — harmless for a 1 A displacement target, a silent
factor-of-16 bug for a 16 A structure target.

`time_dist: uniform` draws `t ~ U(0,1)` instead: uniform in path time,
deliberately not EDM-matched, and reasonable when training from scratch.

### 5.2 The weighting

| `weighting` | λ | rationale |
| --- | --- | --- |
| `edm` (default) | `(σ² + σ_d²)/(σ·σ_d)²` | Karras: equalizes effective target variance across noise levels |
| `velocity` | `1/t²` | literal flow matching, per §4 |
| `uniform` | `1` | raw Angstrom error; diagnostic only |

### 5.3 Self-conditioning

On a `self_cond_prob` fraction of the batch, a `no_grad` forward supplies its own
`ŷ₀` estimate back through the pretrained second coordinate slot. The cost is one
inference, not one training step, and it measurably sharpens few-step sampling.

### 5.4 Auxiliary terms

**Bonded geometry** (`bond_weight`). RMS bond-length deviation of the decoded
prediction. Flow matching is distributional and perfectly content to place a
little mass on stretched bonds; invisible in one sample, but a rollout visits its
own tail thousands of times. On mdCATH this needs `with_bonds: true`, since the
ESMFold2 conditioning cache carries no connectivity.

**Semigroup** (`semigroup_weight`, off by default). `G_{a+b}` should equal
`G_b ∘ G_a`. Both sides are distributions and the two branches draw independent
noise, so the penalty matches the **second moment** of the displacement rather
than samples. That is a genuine necessary condition and targets the failure mode
that matters — a model whose single long step is less mobile than two short ones,
which is what makes rollouts freeze. It is *not* sufficient: matching second
moments does not match distributions. A regularizer, not a proof.

### 5.5 Reported metrics

`loss_flow`, `target_rmse_A`, `sigma_median`, `target_scale_A`, plus
`loss_bond` / `loss_semigroup` when enabled. `sigma_median` against
`target_scale_A` is the single most informative pair in the log — see §8.

---

## 6. Preconditioning inside the network

From [`model/propagator.py`](../src/md_operator/model/propagator.py):

```python
r_noisy = y_noisy * rsqrt(σ² + σ_d²)                                    # input
out = (σ_d²/(σ_d²+σ²)) · y_noisy + (σ_d·σ/√(σ_d²+σ²)) · update          # output
```

The module is therefore a clean `x₀`-predictor and nothing about the noise
schedule lives inside it. Masked atoms are zeroed on the way out.

---

## 7. The optimization loop

From [`training/trainer.py`](../src/md_operator/training/trainer.py):
AdamW(β = 0.9, 0.95), cosine decay with linear warmup, gradient clipping, EMA,
bf16 autocast (fp16 additionally gets a `GradScaler`; bf16 has fp32's exponent
range and needs none).

One piece that is not boilerplate:

```python
{"params": base_params, "lr": lr},
{"params": new_params,  "lr": lr * new_head_lr_multiplier},   # default 10x
```

A warm-started backbone is already near a good solution while `state_linear` and
the lag/temperature embeddings start at **exactly zero** — they are
zero-initialized so a warm-started model begins by reproducing the pretrained
denoiser and learns dynamics as a departure from it. One learning rate either
creeps on the new heads or wrecks the old ones.

Validation is seeded. Unseeded, two evaluations of the same weights differ by a
few percent — the same order as the effects being compared between checkpoints.

---

## 8. Weighting, and a bug that masqueraded as one

`noise_weight` corrects for the noise level, but `sigma_data` is a single global
constant while the true target scale is a function of the conditioning. Measured
on 100 mdCATH domains, the superposed displacement runs from 2.05 A (320 K, 1 ns)
to 13.79 A (450 K, 100 ns). The residual is squared, so the relative contribution
to the gradient spans roughly 45:1 across those conditions, almost all of it
between temperatures rather than between lags. Normalizing the target by its
expected scale per window -- predicting a direction under a separately handled
magnitude -- is the principled fix. It has now been tested, and it does not
work; see "Scale normalization" below.

It has not been tested because a long detour intervened, and the detour is the
more useful lesson.

Four runs were spent concluding that the weighting was starving the
conditioning: on mdCATH the lag response came out at 8% and 9% of what the data
shows, and on BBA at -2%. Two successive changes were made on that basis --
raising `p_mean` from -1.2 to 0, then capping the weight with min-SNR -- and the
second did nothing at all.

All four runs were invalid. `OperatorFlowLoss` runs its self-conditioning pass
under `no_grad` *inside* the trainer's autocast region; autocast caches the
low-precision copy of each `nn.Linear` weight, that `no_grad` pass filled the
cache with copies carrying no autograd history, and **100% of the weights never
entered the autograd graph**. Only LayerNorm and adaLN scales trained. The loss
fell convincingly throughout, because renormalizing a warm-started network goes
a long way.

What finally exposed it: the self-conditioning pass is skipped when no sample is
drawn for it, with probability `(1 - self_cond_prob) ** batch_size`. At batch 8
that is one step in 256, so the mdCATH runs' conditioning heads crawled to
partially-trained values; at batch 32 it never happens, so the BBA runs' heads
sat at *exactly* zero. Exact zeros mean "never updated", not "trained badly".

On a correctly trained BBA run the lag response is 79% of the required value
rather than -2%, so the conditioning does learn once gradients reach it, and the
weighting question above is still open rather than answered.

Guards now in place, in increasing order of how early they fire:

* `Trainer._autocast` sets `cache_enabled=False`, with the reasoning at the
  call site.
* `Trainer._assert_all_parameters_train` raises at step 0 if any trainable
  parameter has `grad is None`.
* `tests/test_training.py::test_every_weight_receives_gradient` pins the
  invariant offline.

### Auxiliary geometry penalties do not transfer from the mean to the sample

Both `bond_weight` and `clash_weight` act on ``decode_target(y_hat, ...)`` --
the model's ``x0`` prediction at one sampled noise level. That turns out to be
the wrong object, and the effect is large enough to make both terms nearly
useless for their stated purpose.

A direct measurement on a trained BBA model, of the clash penalty evaluated on
the ``x0`` prediction at a range of noise levels, against the same penalty on
the ODE sample the model actually emits:

| evaluated on | clash term |
| --- | --- |
| ``x0`` prediction, sigma 0.05 | 0.0000 |
| ``x0`` prediction, sigma 5.74 (the training median) | 0.0096 |
| ``x0`` prediction, sigma 30 | 0.0241 |
| **the ODE sample** | **0.0332** |

The penalty never sees the object that is broken. An ``x0`` prediction is a
posterior *mean*: averaging over the conditional distribution smooths away the
atomic detail, and with it the clashes. The sample is a *draw*, carrying that
detail, and the clashes are produced during the integration rather than being
present in any single ``x0`` estimate.

Trained with `clash_weight: 0.2`, the term fell 11x during training (0.129 to
0.0119 on validation) and changed **nothing** at the sample level: the closest
non-bonded pair went from 1.40 A to 1.26 A, clashing frames stayed at 100%, and
the amber14 energy went from +97,800 to +118,500 kJ/mol. Every other metric
moved within noise. It optimized exactly what it was pointed at, and what it was
pointed at was not the problem.

The fix has to put the penalty on a sample. Applying more weight at low sigma is
not a substitute: the table above shows the term is *smallest* there, because at
low noise the prediction is nearly the input.

Two ways to do it. A short *differentiable* ODE during training -- a few Euler
steps with gradient, which :class:`SemigroupPenalty` already does -- at roughly
4-5x the cost per step. Or, far cheaper and requiring no retraining at all,
**apply the same term as guidance during sampling**
(:mod:`md_operator.guidance`): after each denoising step, push the ``x0``
estimate a capped distance down the energy gradient. Measured, that takes the
closest non-bonded pair from 1.26 A to 2.26 A and the amber14 energy from
+97,800 to +6,000 kJ/mol, with every dynamics metric unchanged within noise.
The training-loss route was not merely weaker; it was aimed at the wrong
object.

A second, smaller point stands on its own:
---

### Scale normalization does not fix the lag response

The gradient-imbalance argument at the top of section 8 predicts that
equalizing each window's contribution should let the lag conditioning learn.
`LossConfig.scale_normalize` implements this as a pure reweighting --
`weight /= s(tau)**2` with `s(tau) = a * (tau / 1 ns)**b` fitted per system
(BBA `4.10 * tau**0.128`, Chignolin `2.10 * tau**0.066`) -- deliberately *not*
as a lag-dependent `sigma_data`, so that any improvement would be attributable
to gradient balance alone rather than to a changed prediction target.

It was run on both systems against matched baselines. Lag response from 0.2 ns
to 125 ns, 96 start points, 16 samples each, 95% CIs from a bootstrap over
start points:

| | ratio | 95% CI | % of MD's response |
| --- | --- | --- | --- |
| BBA, MD target | x2.93 | [2.66, 3.22] | -- |
| BBA, baseline | x2.51 | [2.35, 2.68] | 79% [65, 94] |
| BBA, scale-normalized | x2.17 | [2.02, 2.31] | 61% [50, 73] |
| Chignolin, MD target | x1.93 | [1.62, 2.26] | -- |
| Chignolin, baseline | x1.60 | [1.40, 1.82] | 65% [39, 107] |
| Chignolin, scale-normalized | x1.62 | [1.42, 1.84] | 67% [40, 110] |

Paired over bootstrap replicates: BBA **-0.343, 95% CI [-0.564, -0.123]** --
significantly *worse*; Chignolin **+0.024, 95% CI [-0.276, +0.324]** -- no
effect. The hypothesis is refuted on the system where it is measurable, and the
cross-system evidence already pointed that way: gradient imbalance does not
track lag-response failure across mdCATH (45:1), BBA (11.6:1) and Chignolin
(3.0:1).

The knob is kept, defaulted off, because it is cheap and tested; it should not
be turned on.

### The estimator, and a claim it broke

The numbers above supersede earlier figures of 44% (BBA) and 8% (Chignolin).
Those came from `step_size_response(..., n_starts=8)`, and the reported
percentage is `(model - 1) / (MD - 1)`, which puts two noisy ratios in a ratio
and divides by a small number. At 8 start points the sampling error on that
quantity is larger than the quantity. The same Chignolin checkpoint, measured
at increasing start counts, gives ratios of x1.06 (8 starts), x1.43 (24),
x1.54 (48) and x1.60 (96); the same BBA checkpoint gives x1.77 (8), x2.56 (48)
and x2.51 (96). The 8-start values are the outliers in both cases.

Nothing about the model changed; the earlier estimate was under-sampled and
reported without an error bar. Use at least 48 start points, and quote the
interval.

The mdCATH figures were re-run the same way, bootstrapping over domains rather
than start points because domains are the unit of independence there:

| mdCATH, 10 held-out domains | MD | model | % of required |
| --- | --- | --- | --- |
| lag 1 -> 100 ns | x1.92 [1.76, 2.08] | x1.07 [1.07, 1.08] | 8% [7, 10] |
| T 320 -> 450 K | x3.62 [2.77, 4.79] | x1.67 [1.63, 1.71] | 25% [18, 37] |

**These numbers do not mean what they appear to mean.** Both mdCATH
checkpoints predate the autocast fix, and the diagnostic above applies to them
directly. The zero-initialized lag projection
`conditioning.scalars.lag.proj.weight` carries a norm of 0.475 in `mdcath100`
and 1.136 in `mdcath100_v2`, against 11.42 in `bba_1fme_fixed` and 11.59 in
`cln025` -- and exactly 0.000000 in the known-broken `bba_1fme`. That is the
batch-8 signature described above: one step in 256 reaches the head, so it
crawls to roughly a tenth of a trained value rather than sitting at zero.

So the 8% is a property of a checkpoint whose lag head barely trained, not a
property of multi-system training. Re-measuring it with 48 starts and a domain
bootstrap made the interval tight, which is worth nothing when the estimand is
the wrong model.

Check `lag.proj` before reading anything off a checkpoint from before
2026-09-21.

### The retrain settles what starved the head

`examples/train_mdcath_100_fixed.yaml` is the identical config -- including
`batch_size: 8`, since changing it would break comparability and the bug that
batch size made subtle is fixed -- re-run on the corrected trainer. 15,000
steps, 40 minutes on one H100, where the original took about 4.75 hours under
the same settings.

| checkpoint | `lag.proj` | `temperature.proj` |
| --- | --- | --- |
| `mdcath100` (pre-fix) | 0.475 | 0.457 |
| `mdcath100_v2` (pre-fix) | 1.136 | 1.106 |
| **`mdcath100_fixed`** | **10.469** | **9.555** |
| `bba_1fme_fixed` | 11.421 | -- |
| `cln025` | 11.593 | -- |

The conditioning heads now land where the single-system runs land. So the
autocast cache was the whole explanation for their being near zero, and the
`(1 - p)**batch_size` argument is confirmed from the other direction: remove
the bug and batch 8 trains the heads perfectly well.

Training also improved end to end -- validation `target_rmse_A` 2.249 A
against a 6.378 A target scale, and the run passed
`Trainer._assert_all_parameters_train` at step 0, so every trainable parameter
is verified to receive a gradient rather than assumed to.

**What this does and does not establish.** It establishes that the heads
train. It does not yet say whether the *response* transfers across 100
systems: that needs the sampled lag and temperature response, which is
measured by `examples/eval_mdcath.py` and is pending a free GPU at the time of
writing. Until that lands, treat cross-system transfer as unmeasured --- the
`lag.proj` norm says the gradient reached the head, not that the model learned
to use it.

---

### The semigroup penalty chases a target made of its own weights

`evaluation.semigroup_consistency` measures the property the penalty exists to
enforce, and on both trained models it reads a real violation: two steps of `a`
move 6-13% further than one step of `2a`, significant in 5 of 6 lag pairs, with
composition always landing *closer* to MD than the direct kernel. So there was
something to fix. Turning the penalty on does not fix it.

Three attempts on Chignolin, each killed:

| attempt | what happened |
| --- | --- |
| A^4 form, weight 0.02, from step 0 | loss 37,855 and gradient norm 324,382 at step 50 against `grad_clip` 1.0 |
| fractional form, weight 2.0, from step 0 | RMSE 2.87 A at step 350 where the baseline reached 1.80 A; gradient norm 51 |
| fractional form, weight 1.0, after a 2,000-step warmup | identical to baseline until it engaged, then diverged |

The first two are scale and schedule problems, and both were fixed:
:meth:`SemigroupPenalty.relative_gap` now returns a squared *fraction* so the
weight means the same thing at every displacement scale, and
`semigroup_warmup_steps` delays the term until the kernel can sample sensibly.
With both in place the run matches the baseline exactly up to step 2,000 --
0.3895 / 1.792 A / 0.69 against 0.3915 / 1.795 A / 0.72 at step 350 -- which is
how we know the remaining failure is the penalty itself.

What happened after it engaged, backing the penalty out of the total loss:

| step | total loss | penalty | implied gap |
| --- | --- | --- | --- |
| 2,000 | 0.276 | off | -- |
| 2,050 | 0.469 | 0.20 | ~45% |
| 2,300 | 2.370 | 2.10 | ~145% |

RMSE went 1.491 -> 2.337 A and the gradient norm 0.76 -> 387. **The gap grew
while being penalized**, which is the signature of a moving target rather than
a hard optimization.

The likely reason is structural. The penalty compares a differentiated `direct`
branch against a `composed` branch computed under `no_grad` -- a deliberate
choice, documented in the class, to avoid paying for gradients through both.
But both branches are the *same network*. The only cheap way to raise
`msd_direct` toward `msd_composed` is to inflate displacements generally, which
raises `msd_composed` too on the next step. There is no fixed point: the
objective chases itself, both branches inflate together, and the primary
regression is starved because the shared `grad_clip` budget goes to the penalty.
This is inferred from the growth pattern rather than proven, but it is
consistent with every number above.

This is the same shape as the `clash_weight` finding earlier in this section: a
penalty on a sampled quantity, reached through a short differentiable solve, did
not do what the sampled quantity needed. There the fix was to move it to
sampling time. Here the analogous fix is not available -- the semigroup is a
property of the weights, not of one sample -- so the next thing to try is
differentiating *both* branches so the shared-weight coupling appears in the
gradient at all. That roughly doubles the penalty's cost and has not been run.

### Differentiating both branches fixes the training, and changes nothing sampled

`semigroup_differentiate_both` makes the gradient the actual derivative of the
gap instead of a chase after a `no_grad` target built from the same weights.
That was the right diagnosis, and it works. With it on, the run is stable and
the gap descends instead of exploding:

| | gap while penalized | gradient norm at 2,300 | RMSE at 2,300 |
| --- | --- | --- | --- |
| `no_grad` composed | 45% -> 145% | 387 | 2.235 A |
| both differentiated | 26% -> 14% | 0.86 | 1.521 A |

The full run finished 20,000 steps in 4.3 hours at RMSE 1.263 A, against the
baseline's 39 minutes and comparable RMSE. So the penalty can be trained with.

It makes no difference to the sampled model. Scored with
`evaluation.semigroup_consistency`, 24 starts x 16 samples, against the
matched baseline:

| short -> long | baseline `c/d` | trained with the penalty |
| --- | --- | --- |
| 1 -> 2 ns | 1.100 [1.014, 1.192] | 1.098 [1.012, 1.192] |
| 5 -> 10 ns | 1.126 [1.043, 1.215] | 1.128 [1.047, 1.217] |
| 25 -> 50 ns | 1.056 [0.977, 1.139] | 1.072 [0.995, 1.156] |

Identical within noise, in one case marginally worse. A gap that the training
loss drove from 26% to 14% through a 4-step Euler solve is unchanged at 10-13%
when measured through the 32-step Heun sampler the model actually uses.

This is the third instance of the same pattern in this document. `clash_weight`
fell 11x in training and moved the sampled clash not at all. Scale
normalization changed the loss and left the lag response alone or worse. Now
the semigroup penalty. In each case the training loss acted on an object
reached through a short, cheap, differentiable approximation of sampling, and
in each case the real sampler did something else. The lesson is not that any
one of these penalties was mis-specified -- the second and third were fixed
twice over and still did nothing -- but that **a 4-step differentiable solve is
not a usable proxy for a 32-step one**, and a training-loss term that only sees
the former cannot be expected to change the latter.

`semigroup_weight` stays at 0. The violation stands as measured rather than
fixed, and sampling-time correction -- which is what worked for clashes --
remains the only route that has ever moved a sampled quantity on this project.

---

## 9. Configuration surface

| block | dataclass | selected fields |
| --- | --- | --- |
| `model` | `MDOperatorConfig` | `target`, `sigma_data`, `history_len`, `superpose_window`, `lag_conditioning`, `lag_ref_ps`, `temperature_conditioning`, `self_conditioning`, `state_*_scale` |
| `window` | `WindowDataset` | `lag_frames_min/max`, `lag_sampling`, `history_spacing`, `drop_short` |
| `loss` | `LossConfig` | `weighting`, `time_dist`, `p_mean`, `p_std`, `self_cond_prob`, `bond_weight`, `semigroup_weight`, `scale_normalize` |
| `train` | `TrainConfig` | `steps`, `batch_size`, `lr`, `new_head_lr_multiplier`, `warmup_steps`, `grad_clip`, `ema_decay`, `amp_dtype` |

Worked configs: [`examples/train_mdcath_100_fixed.yaml`](../examples/train_mdcath_100_fixed.yaml)
is the one to copy. [`train_mdcath_100.yaml`](../examples/train_mdcath_100.yaml)
and [`train_mdcath_100_v2.yaml`](../examples/train_mdcath_100_v2.yaml) are kept
for provenance, but both were run before the autocast fix and their checkpoints
should not be scored.
Scoring: [`examples/eval_mdcath.py`](../examples/eval_mdcath.py), which reports
the response ratios above directly — the training loss looks healthy either way
and reveals none of it.
