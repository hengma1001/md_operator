# Fourier layers on ATLAS: does global mixing along the chain help?

Written before the runs (2026-12-07).

## Why this test

The Fourier (FNO) blocks were tested only on BBA ([`architecture.md`](architecture.md)
§3.1). There they did nothing for the dynamics, and their bond-geometry gain was
matched by a pointwise MLP with the same parameter count. That test was weak
evidence. BBA has 28 residues, so full attention is already global and cheap,
and the one thing a Fourier block adds, global mixing at `O(L log L)`, has
nothing to improve. ATLAS chains here run to 300 residues, and the validation
chains are whole unseen proteins, so this is the first setting where the
layer's argument could apply.

## Design

Three arms, all `flow_full` on ATLAS, seed 0, from scratch, 100k steps,
batch 64 on 4 GPUs, lr 1e-4. Same data, same split (the 40 held-out chains
come from the seed), same everything except the Fourier slots.

| arm | config | Fourier slots | parameters |
|---|---|---|---|
| baseline | `train_atlas_flow_full.yaml` (`runs/atlas_flowfull`, already trained) | none | 132,158,694 |
| spectral | `train_atlas_fno_spectral.yaml` | 2 pre + 2 post, spectral, 16 modes, width 128 | 135,113,958 |
| pointwise | `train_atlas_fno_pointwise.yaml` | same slots, per-residue MLP instead of FFT mixing | 135,113,958 |

**spectral − pointwise** is the effect of Fourier mixing itself, at an exactly
matched parameter count. **pointwise − baseline** is the effect of the extra
2.96M parameters.

**Scoring.** `eval_atlas.py` on each `final.pt`, 40 validation chains,
settings identical to the baseline's operating evaluation
(`runs/atlas_flowfull/eval_val_final_matched_5ns.json`):
`--guidance-strength 0.05 --rollout-lag 25 --rollout-steps 20`, 9 replicas
pooled in matched sets of 3. Differences are paired over chains: each bootstrap
resample draws the same chains for both arms, 10,000 resamples.

Endpoints:

1. lag fraction, 0.2 → 20 ns (the dynamics);
2. median per-chain CA RMSF Pearson r with MD (the ensemble shape);
3. bond RMS (chemistry);
4. **length dependence.** The per-chain spectral − pointwise difference in
   RMSF Pearson and in the 20 ns step (model / MD) against chain length
   (Spearman), and the same differences in the longest third of the chains.
   If global mixing matters anywhere, it should matter most here.

## Predictions

* **spectral − pointwise is null.** On lag fraction, RMSF Pearson and bond RMS
  the paired interval includes 0, as on BBA.
* **No length trend.** The Spearman correlation of the per-chain spectral −
  pointwise difference with length has an interval that includes 0, and the
  longest third shows no separated difference.
* **The extra parameters help chemistry a little.** Both Fourier-slot arms have
  bond RMS at or below the baseline's 0.124 Å, by no more than 10%. Lag fraction
  and RMSF Pearson are within the baseline's intervals (lag 59.5% [52.6, 68.2],
  RMSF r 0.934 [0.909, 0.952]).

**What would overturn the null:** spectral better than pointwise on lag fraction
or RMSF Pearson with the paired interval excluding 0, and concentrated in the
long chains.

**Caveat, fixed in advance.** There is one training seed per arm. The paired
bootstrap over chains covers which chains were held out, not the training noise
between seeds, and on BBA single-seed comparisons have misled more than once
(the large-batch pilot, the Chignolin recipe A/B). So any separated difference
in either direction is reported as a single-seed result. It needs a second seed
before it is claimed.

## Results (2026-12-08)

Both new arms trained 100k steps without incident (run with
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`: without it the extra slots
pushed the allocator to 85–95 GB and into retries). Final validation loss:
spectral 0.4578, pointwise 0.4577. The baseline was re-scored in the same
batch and reproduces `eval_val_final_matched_5ns.json` exactly on every
endpoint, so the evaluation is deterministic and the three arms are comparable.

`examples/compare_atlas_arms.py`, output in `runs/atlas_fno_ab_comparison.json`.
Differences are A − B, 95% paired bootstrap over the 40 validation chains.

| endpoint | spectral | pointwise | baseline | spectral − pointwise | pointwise − baseline | spectral − baseline |
|---|---|---|---|---|---|---|
| lag fraction | 57.5% | 58.3% | 59.5% | −0.9 pts [−1.4, −0.4] | −1.2 pts [−1.9, −0.5] | −2.1 pts [−2.9, −1.3] |
| RMSF Pearson, median | 0.936 | 0.937 | 0.934 | −0.001 [−0.022, +0.007] | +0.003 [−0.011, +0.015] | +0.002 [−0.019, +0.010] |
| bond RMS (Å) | 0.1259 | 0.1243 | 0.1238 | +0.0016 [+0.0003, +0.0031] | +0.0005 [−0.0005, +0.0015] | +0.0021 [+0.0011, +0.0034] |
| RMSF scale, median | 1.151 | 1.108 | 1.107 | +0.042 [−0.029, +0.073] | +0.002 [−0.023, +0.042] | +0.044 [−0.026, +0.082] |
| contact (Å) | 2.280 | 2.280 | 2.280 | +0.0004 [0.0000, +0.0008] | −0.0002 [−0.0006, +0.0001] | +0.0002 [−0.0003, +0.0006] |

Length dependence of spectral − pointwise (chains 196–291 residues in the
longest third):

| per-chain difference | Spearman with length | longest third | all chains |
|---|---|---|---|
| RMSF Pearson | +0.20 [−0.18, +0.52] | +0.003 [−0.012, +0.021] | −0.006 |
| 20 ns step ratio (model / MD) | +0.27 [−0.04, +0.53] | −0.004 [−0.009, +0.002] | −0.011 |

### Verdicts

| prediction | verdict |
|---|---|
| spectral − pointwise null on RMSF Pearson | **held** |
| spectral − pointwise null on lag fraction | **missed**: spectral is lower by 0.9 points, interval excludes 0 |
| spectral − pointwise null on bond RMS | **missed**: spectral is worse by 0.0016 Å (1.3%), interval excludes 0 |
| no length trend | **held**: both Spearman intervals include 0; the longest third shows nothing separated |
| both slot arms have bond RMS ≤ 0.124 Å | **missed** for spectral (0.1259); pointwise 0.1243 is above as written but not separated from the baseline |
| lag fraction and RMSF r within the baseline's intervals | **held** for both arms |
| overturn: spectral better, concentrated in long chains | **did not happen** |

**Reading.** Fourier mixing does not help on ATLAS, where the chains are long
enough for it to have a chance. The two missed nulls point the wrong way for
the layer: spectral is slightly *worse* than its matched pointwise control on
dynamics and on bonds, and nowhere better. Both effects are small (under one
point of lag fraction, about 1% of bond RMS), far inside the baseline's own
interval over chains, and from one training seed each. The paired bootstrap
makes them look separated because every chain moves together; it says nothing
about seed-to-seed training noise, which on BBA has been larger than this. So
by the rule fixed in advance they are single-seed results and are not claimed.

The extra 2.96M parameters also buy nothing: pointwise − baseline is null on
RMSF and bonds, and 1.2 points lower on lag fraction (single seed). Both slot
arms lag slightly more than the baseline, and the step-ratio difference is
concentrated in the longest third (−0.011 [−0.018, −0.003] pointwise, −0.014
[−0.022, −0.007] spectral, against the baseline).

**Decision.** Fourier slots stay off. No arm beats the baseline on any endpoint,
so a second seed (about 20 h on 4 GPUs per arm) is not worth running unless the question of a small
penalty from the slots matters for something else.

## Second seed (written before the runs, 2026-12-08)

The user asked for it. Spectral and pointwise are retrained with `--seed 1`:
new initialization, data order and noise draws. `atlas.seed` stays 0, so the
40 validation chains are the same. The baseline is not retrained, so
comparisons with it stay single-seed. Output in `runs/atlas_fno_{arm}_s1`,
scored with the same command, and compared with `compare_atlas_arms.py`.

**What decides it.** The seed-0 penalties for spectral (lag fraction −0.9 pts,
bond RMS +0.0016 Å) count as replicated only if seed 1's spectral − pointwise
has the same sign *and* a paired interval that excludes 0 on that endpoint.
The pooled estimate reported is the mean of the two seeds' differences.

**Prediction.** Neither penalty replicates: seed 1's spectral − pointwise
interval includes 0 on lag fraction and on bond RMS, or the sign flips. That
is, the seed-0 differences were training noise. RMSF Pearson stays null, and
there is still no length trend. If either penalty does replicate, the
conclusion becomes "Fourier mixing costs a little" rather than "does nothing".
Either way the decision to keep the slots off stands.

### Second-seed results (2026-12-09)

Training: 100k steps each, no errors. Final validation loss spectral 0.4566,
pointwise 0.4551 (seed 0: 0.4578, 0.4577). Scored with the same command as
seed 0; comparison in `runs/atlas_fno_ab_comparison_s1.json`.

| endpoint | spectral s0 / s1 | pointwise s0 / s1 | spectral − pointwise, seed 0 | spectral − pointwise, seed 1 | mean of the two seeds |
|---|---|---|---|---|---|
| lag fraction | 57.5% / 56.0% | 58.3% / 58.3% | −0.9 pts [−1.4, −0.4] | −2.3 pts [−3.3, −1.3] | −1.6 pts |
| RMSF Pearson, median | 0.936 / 0.931 | 0.937 / 0.934 | −0.001 [−0.022, +0.007] | −0.003 [−0.013, +0.006] | −0.002 |
| bond RMS (Å) | 0.1259 / 0.1259 | 0.1243 / 0.1230 | +0.0016 [+0.0003, +0.0031] | +0.0029 [+0.0011, +0.0054] | +0.0023 (1.8%) |

Length dependence, seed 1 spectral − pointwise: Spearman with length +0.11
[−0.21, +0.40] for RMSF Pearson and +0.12 [−0.22, +0.43] for the 20 ns step
ratio. In the longest third, RMSF Pearson is −0.012 [−0.025, −0.002] (spectral
worse; seed 0 had +0.003 [−0.012, +0.021]), and the step ratio is −0.006
[−0.014, +0.001].

| prediction (second seed) | verdict |
|---|---|
| the lag-fraction penalty does not replicate | **missed**: same sign, interval excludes 0 |
| the bond penalty does not replicate | **missed**: same sign, interval excludes 0 |
| RMSF Pearson stays null | **held** |
| still no length trend | **held**: both Spearman intervals include 0. The longest third is separated on RMSF Pearson in seed 1 but not in seed 0, and points against spectral. |

**Reading.** By the rule fixed in advance, the conclusion changes from "Fourier
mixing does nothing" to **"Fourier mixing costs a little"**. Averaged over the
two seeds, the spectral blocks lower the lag fraction by about 1.6 points and
raise bond RMS by about 0.002 Å, against a pointwise control with the same
parameter count. Neither is large, and RMSF Pearson is unchanged. The ordering
holds in every pairing: both spectral models lag more than both pointwise
models, and have worse bonds.

A caution on the size. Seed-to-seed spread is uneven: the two pointwise models
agree to 0.1 point of lag fraction, but the two spectral models differ by 1.5
[0.5, 2.5] points. With two seeds per arm the size of the penalty is uncertain
by about that much. Its sign is not.

Against the baseline (which has one seed only), the pointwise slots lower lag
fraction by 1.2 points in both seeds (seed 1: −1.25 [−2.2, −0.3]) and leave
RMSF and bonds unchanged. So the extra slots by themselves cost about a point
of lag response, and the FFT mixing costs about another point and a half.

**Decision.** Unchanged: Fourier slots stay off. The test that could have
favoured them, ATLAS chains up to 291 residues, shows a small consistent cost
and no benefit on long chains.
