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

## Results

(to be filled in after the runs)
