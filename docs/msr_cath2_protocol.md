# MSR_cath2: a transferable operator at 10 ns frames

Pre-registration, written 2026-12-11 before the training run was launched. The
smoke tests (200 training steps; a 2-domain, 5-step eval of that checkpoint, in
the scratchpad) checked only that the code runs.

## Question

Does the ATLAS recipe (`docs/atlas_protocol.md`) transfer to a dataset whose
frames are 50× coarser, with 20× more simulated time per protein? On
held-out CATH domains, does the operator reproduce MD's flexibility profile,
step-size response and chemistry over microsecond rollouts?

## Data

BioEmu's MSR_cath2 set (Lewis et al., *Science* 2025), at
`/nfs/.../dataset/bioemu_cath/MSR_cath2`; prepared by
`examples/prepare_msr_cath2.py` into `data/msr_cath2/` (41 GB).

| | |
|---|---|
| domains | 1,040 with runs (3 have none), 51–199 residues |
| simulation | amber ff99sb-ildn, 300 K, **one frame per 10 ns**; ~40 runs × 1 µs (101 frames) per domain, each from a different start |
| runs | 40,963 kept. 21 dropped: 19 with a time gap other than 10 ns (spliced segments), 2 with one frame |
| time stamps | reset inside 36% of runs; the coordinates are continuous across a reset (reset step / median 10 ns step = 0.98, against 0.65 for a 300 ns gap). Frames are used in file order |
| validation | the 50 domains `mol_ensemble_gen` holds out (`examples/msr_cath2_val.txt`; 16 are also in its mdCATH val/test sets), all runs: 1,995 |
| training | 990 domains, 38,968 runs, 1.99M windows per epoch |
| test | none set aside: MSR_cath2 is the training source here. ATLAS's 82-chain test split stays unopened |

Superposed heavy-atom RMS displacement, pooled over domains: 2.04, 2.21, 2.45,
2.66 and 2.99 Å at 10, 20, 50, 100 and 250 ns. Most of the motion has already
happened by the first frame. MD's step-size ratio from 10 to 250 ns is only
1.39, against ATLAS's ~2.3 from 0.2 to 20 ns, so the lag fraction will be
noisier.

## Model and recipe

`examples/train_msr_cath2_flow_full.yaml`: ATLAS's flow_full recipe with three
changes forced by the data.
* Lags are 1–25 frames (10–250 ns), log-uniform, with history spaced at the
  lag. `lag_ref_ps` is 50 ns, their geometric mean.
* `sigma_data` and `state_velocity_scale` are 2.5 Å (the pooled displacement
  above; ATLAS 2.8).
* The held-out list is fixed instead of drawn by permutation (new `val_list`
  key in the `atlas:` block).

Everything else is as for ATLAS:
* from scratch, learned topology tokens, no temperature conditioning;
* velocity weighting, logit-normal t, bond weight 0.05;
* 100k steps, global batch 64 (16 per rank on 4 GPUs), lr 1e-4, EMA 0.999,
  bf16;
* one seed (0).

Smoke run: 0.30 s per step on 4 H100 NVL, so about 8–9 h for 100k steps.

## Endpoints, on the 50 validation domains

`examples/eval_atlas.py --prepared-dir data/msr_cath2 --md-runs 3 --replicas 9
--rollout-lag 1 --rollout-steps 99 --lag-short 1 --lag-long 25
--guidance-strength 0.05`, at the 50k and final checkpoints.

* **Rollouts.** 9 replicas per domain, 99 steps of 10 ns (1 µs, the length of
  an MD run), started from the first two frames of MD runs 1–3 (3 replicas
  each). Sampling-time steric guidance is on (ATLAS Amendment 1 settings).
* **RMSF.** MD RMSF pools runs 1–3. The model's is pooled in sets of one
  replica per run and averaged (ATLAS Amendment 3).
* **MD self-agreement** (new `--md-runs` option). RMSF of runs 4–6 against
  runs 1–3, the same trajectory count, from independent starts.
* **MD drift** (new). For each scored run, CA-RMSD between its frame at the
  rollout's end time and its start frame.
* Everything is bootstrapped over domains.

MD references, computed before training (no model output involved):

| | value |
|---|---|
| MD self-agreement, RMSF Pearson r, median | 0.933 [0.899, 0.949] (10th percentile 0.80) |
| MD self RMSF scale, median | 1.00 [0.94, 1.10] |
| MD runs with drift > 10 Å at 1 µs | 0 of 150 (median 2.5 Å, 95th percentile 5.3 Å) |
| MD step ratio 250 ns / 10 ns | 1.39 |

## Predictions (final checkpoint unless stated)

1. **Transfer gap.** The fixed-noise validation error is within 10% of the
   training error (ATLAS 9.1%).
2. **RMSF profile.** Median Pearson r is 0.85–0.93. It sits below MD
   self-agreement by 0–0.08: the paired model − MD-self median difference has
   its point estimate in [−0.08, 0].
3. **RMSF scale.** The median model/MD scale is 0.9–1.15. ATLAS measured 1.11
   at 5 ns steps and 1.22 at 1 ns; fewer, longer steps gave less excess.
4. **Lag fraction, 10 → 250 ns.** 40–90% (ATLAS 60% over 0.2 → 20 ns). The
   interval will be wide because MD's ratio is only 1.39.
5. **Bonds.** Bond RMS ≤ 0.20 Å (ATLAS 0.12).
6. **Stability.** ≤ 5% of replicas drift > 10 Å over 1 µs (MD: 0 of 150 runs).
7. **Clashes, guided.** Mean closest non-bonded contact ≥ 2.1 Å.
8. **Training length.** At 50k, the median RMSF r is within 0.02 of the
   final checkpoint's (ATLAS: 50k matched 100k).

Single seed: a miss or a hit within about 0.03 in r, or 10 points of lag
fraction, is not read as a recipe effect.

## Launch

```
CUDA_VISIBLE_DEVICES=0,1,2,7 torchrun --standalone --nproc-per-node 4 \
    -m md_operator.cli train examples/train_msr_cath2_flow_full.yaml --from-scratch
```

Outputs go to `runs/msr_cath2_flowfull/`; the split is in `atlas_split.json`.

## Results (2026-12-12)

The training run finished in 8.9 h (100k steps, 4 GPUs, no restarts). The
evaluations used the pre-registered command. They were launched by hand
because the automatic launch passed its flags as one string. Intervals are 95%
bootstraps over the 50 domains unless stated. Single seed.

| # | prediction | 50k | final (100k) | verdict |
|---|---|---|---|---|
| 1 | val loss within 10% of training | 3.6% above | 6.1% above [5.9, 6.2]* | **held** |
| 2 | RMSF r median 0.85–0.93 | 0.890 [0.846, 0.922] | 0.898 [0.849, 0.933] | **held** |
| 2 | model − MD-self median r in [−0.08, 0] | −0.043 | −0.036 [−0.080, +0.016] | **held** (point) |
| 3 | RMSF scale median 0.9–1.15 | 1.30 [1.14, 1.42] | 1.19 [1.09, 1.28] | **missed** (MD self 1.00) |
| 4 | lag fraction 10 → 250 ns, 40–90% | 53% [48, 60] | 60% [53, 68] | **held** |
| 5 | bond RMS ≤ 0.20 Å | 0.161 Å | 0.168 Å [0.165, 0.171] (MD 0.043) | **held** |
| 6 | ≤ 5% of replicas drift > 10 Å | 0 / 450 | 0 / 450 (95% upper bound 0.7%) | **held** |
| 7 | guided closest contact ≥ 2.1 Å | 2.283 Å | 2.284 Å [2.283, 2.285] (MD 2.57) | **held** |
| 8 | 50k RMSF r within 0.02 of final | | final − 50k +0.008 [−0.023, +0.039] | **held** (point); interval wider than ±0.02 |

\* Training loss is the mean of the 40 batch-loss log lines in the 2,000
steps before the check, and validation uses EMA weights, as for ATLAS. The
interval covers batch noise only.

**Loss.** Validation loss fell at 41 of 49 checks; no rise exceeded 0.0006.
The gap to training loss widened steadily: −0.4% at 10k, 3.6% at 50k and 6.1%
at 100k, against ATLAS's 9.1%. Validation displacement error went from 0.783 Å
at 10k to 0.732 Å at 50k and 0.723 Å at 100k.

**Flexibility profile.** The median RMSF r is 0.898, and the median over
domains of each domain's model − MD-self difference is −0.023 [−0.045,
+0.001]. The model's flexibility profile is about as close to MD as a second
set of three MD runs is. The interval does not rule out a gap of 0.04.

**The RMSF scale miss is concentrated in rigid domains and residues.**

| domain-mean MD RMSF tercile | model/MD scale, median | MD self scale |
|---|---|---|
| 0.60–1.21 Å | 1.55 | 1.02 |
| 1.24–1.64 Å | 1.20 | 1.11 |
| 1.69–5.16 Å | 0.99 | 0.92 |

The same pattern holds within domains. Split each domain's residues into
terciles of MD RMSF: the median model/MD ratio is 1.44 for the most rigid
third, 1.29 for the middle and 1.02 for the most flexible third. Across
domains, scale and MD RMSF have a Spearman correlation of −0.71. MD's own
self-scale shows the same regression only weakly (−0.30).

In short, the model adds a floor of motion that is not in MD. It does not
over-move flexible regions. Bond RMS points the same way: it is 0.17 Å here,
against 0.12 Å on ATLAS and 0.043 Å for MD. Both fit per-step noise
accumulating over 99 steps. Longer training reduced the excess: the median
scale went from 1.30 at 50k to 1.19 at 100k, a paired difference of −0.11
[−0.18, −0.03]. RMSF r and the lag fraction barely moved over the same steps.

**Step size.** At 10 ns the model's step matches MD's: the median per-domain
ratio is 0.98. At 250 ns it is 0.90. The model's 10 → 250 ns ratio is 1.26
against MD's 1.43 on these domains, so the lag fraction is 60%, the same as on
ATLAS. Over 1 µs the model's median CA-RMSD from the start is 2.75 Å, against
2.46 Å for MD; the 95th percentiles are 5.5 and 5.3 Å. Nothing came apart.

![RMSF profiles](figures/msr_cath2_rmsf_profiles.png)

*CA RMSF on six validation domains: two from each tercile of domain-mean MD
RMSF, each near its tercile's median r and scale. Typical cases, not the best.
Blue line: MD runs 1–3, the reference used for every number above. Orange: the
model, whose rollouts start from those runs. Band: 10th–90th percentile over
disjoint 3-run sets from runs 4 onward (12–13 sets). "In band" is the fraction
of residues where the model is inside the band; another MD set would score
about 80% by construction. Made by `examples/plot_rmsf_profiles.py`.*

In the rigid and middle domains, the model sits 0.3–0.5 Å above MD along the
whole core and follows the peaks. This is the floor of motion described above,
not a misplaced loop. In the flexible domains it tracks MD, including the large
loops of 2x3fA01. For 5d1oA01 the model follows runs 1–3, but the other runs
are more flexible in the 40s and at the C-terminus. The rollouts inherit their
start structures and do not reach in 1 µs what other starts show.

## Zero-shot on the fast folders: pre-registration (2026-12-14)

Written before any rollout. Can the MSR_cath2 model (`runs/msr_cath2_flowfull/final.pt`,
untouched since the results above) roll out the three DESRES fast folders it never saw?
This is out of distribution on four axes. The lag, 10 ns, is the only thing in range.

| | MSR_cath2 training | Chignolin | BBA | NuG2 |
|---|---|---|---|---|
| residues | 51–199 | 10 | 28 | 56 |
| temperature | 300 K (no temperature input) | 340 K | 325 K | 350 K |
| force field | amber ff99sb-ildn | CHARMM22* | CHARMM22* | CHARMM22* |
| dynamics | native-state fluctuation | reversible folding | reversible folding | reversible folding |

All residues are standard, and every (residue, atom) pair also occurs in MSR_cath2.

**Protocol.** `examples/long_rollout.py --system {cln025,bba,nug2} --lag 50
--steps 100 --seed {0,1,2}`, which is 1 µs at 10 ns steps from the real
two-frame history. The other settings follow the specialist runs in
`docs/long_rollout_systems.md`: 8, 8 and 16 starts on the held-out MD, 32 ODE
steps, no guidance. With a 10 ns lag the start frames sit up to 5 ns after the
specialists'. Scoring:
* CA-RMSD to the native structure, folded below 2.5 Å, against the paired MD
  microsecond at the model's times;
* per-residue RMSF from `examples/rmsf_fast_folders.py --every-ns 10`, with the
  specialist 5 ns set as the baseline, subsampled to 10 ns;
* 95% bootstraps over starts, with the three sampling seeds averaged per start.

The three seeds are sampling seeds of one trained model.

Specialist reference, 3 seeds, folded fraction against paired MD: Chignolin
0.90–0.95 against 0.84, BBA 0.01–0.06 against 0.03, NuG2 0.49–0.52 against 0.43.

**Predictions.**
1. **Chemistry.** Final bond RMS ≤ 0.25 Å on each system (0.17 Å on the
   MSR_cath2 validation set).
2. **No blow-up.** On each system, ≤ 5% of model frames lie above the 99th
   percentile of the held-out MD's CA-RMSD to the native structure.
3. **Too much memory.** The model was trained at 300 K and has no temperature
   input, but these systems are simulated at 325–350 K. Its 10 ns lag-1 RMSD
   autocorrelation therefore exceeds the paired MD's on all three systems.
4. **Folding.** BBA folded fraction ≤ 0.10 (MD 0.03). On Chignolin the model's
   folded fraction is ≥ the paired MD's, because folded starts stay folded at
   300 K stiffness. On NuG2 |model − paired MD| ≤ 0.20.
5. **Specialists are closer.** The paired |mean RMSD − MD| is larger zero-shot
   than for the specialist on at least 2 of the 3 systems.
6. **Flexibility profile.** RMSF Pearson r against MD ≥ 0.6 on BBA and NuG2.
   Chignolin's 10-residue profile is reported only.

## Zero-shot on the fast folders: results (2026-12-14)

Run as pre-registered: 3 sampling seeds × 8, 8 and 16 starts; outputs in
`runs/zs_msr/{cln025,bba,nug2}/`. The statistics come from
`examples/compare_zero_shot.py` (`compare.json`) and
`examples/rmsf_fast_folders.py --every-ns 10` (`rmsf.json`). Seeds are averaged
per start, and intervals are 95% bootstraps over starts. All series, the
specialists' included, are scored at 10 ns spacing. One trained model; 8 starts
on Chignolin and BBA is few.

| # | prediction | Chignolin | BBA | NuG2 | verdict |
|---|---|---|---|---|---|
| 1 | bond RMS ≤ 0.25 Å | 0.174 (specialist 0.087) | 0.170 (0.175) | 0.158 (0.167) | **held** |
| 2 | ≤ 5% of frames above MD tail p99 | 0.04% (MD 1.3%) | 0% (MD 1.0%) | 0% (MD 2.2%) | **held** |
| 3 | lag-1 RMSD autocorrelation above MD's | 0.80 vs 0.42: +0.38 [0.11, 0.65] | 0.83 vs 0.55: +0.28 [0.15, 0.40] | 0.65 vs 0.45: +0.20 [0.08, 0.32] | **held**, all three |
| 4 | folding: BBA ≤ 0.10; Chignolin ≥ MD; NuG2 within ±0.20 | 0.72 vs 0.83: −0.11 [−0.36, +0.14] | 0.007 vs 0.029 | 0.53 vs 0.43: +0.10 [0.04, 0.18] | **held** for BBA and NuG2; **missed** on Chignolin's direction (point estimate; interval spans 0) |
| 5 | specialist closer on ≥ 2 of 3 (abs. mean-RMSD gap, zero-shot − specialist) | −0.16 [−0.82, +0.95] | +0.30 [−0.35, +0.97] | +0.38 [0.07, 0.71] | **held** (point); only NuG2 resolved |
| 6 | RMSF r ≥ 0.6 on BBA and NuG2 | 0.89 [0.82, 0.95] (specialist 0.99) | 0.95 [0.83, 0.97] (0.99) | 0.82 [0.66, 0.87] (0.98) | **held** |

**The zero-shot model is cold, not broken.** Chemistry and stability carry
over: bond RMS is the same as the specialists' on BBA and NuG2, and no rollout
leaves the range MD covers. The flexibility profile carries over in shape: r is
0.95 on BBA and 0.82 on NuG2. But the amplitude does not.

| RMSF scale vs MD | specialist (5 ns) | zero-shot (10 ns) | zero-shot − specialist |
|---|---|---|---|
| Chignolin | 0.77 [0.46, 1.50] | 0.95 [0.58, 1.91] | +0.18 [−0.01, +0.51] |
| BBA | 1.13 [1.00, 1.35] | 0.62 [0.52, 0.74] | −0.51 [−0.63, −0.45] |
| NuG2 | 0.86 [0.72, 1.14] | 0.53 [0.45, 0.74] | −0.32 [−0.47, −0.19] |

The model moves about half as much as MD does at 325–350 K. Its RMSD series
decorrelates more slowly on all three systems. None of its frames reaches the
top 1% of MD's RMSD range, where 1–2% of the paired MD frames sit. On NuG2
every folded start stays folded, against MD's 0.55–0.99. The six unfolded
starts stay unfolded and more compact than MD's: mean RMSD 6.8–9.6 Å against
9.3–12.9 Å. The higher folded fraction comes from this rigidity, not from
folding: no NuG2 start folds from the unfolded basin. *Note added 2026-12-14:*
two starts (14 and 15) begin in the near-native end-of-trajectory island at
3.25 and 3.57 Å, not in either basin. Start 14 drops below 2.5 Å for 48% of
its frames, against 2% for MD, which adds about 0.03 to the model's folded
fraction. The paragraph above originally said "no NuG2 start folds" without
this qualifier. The model was trained on 300 K native-state MD
and has no temperature input. It plays 300 K dynamics on systems simulated
much hotter. Prediction 3's mechanism fits, but the specialist's
autocorrelation on NuG2 is just as high (0.64), so temperature is not the only
cause there.

**Chignolin is the exception: it loosens instead of stiffening.** Folded
starts drift into a 1.5–3 Å state that MD barely visits:

| CA-RMSD percentile | 25th | 50th | 75th | 95th |
|---|---|---|---|---|
| zero-shot | 0.92 | 1.70 | 2.6 | 4.2 |
| paired MD | 0.86 | 0.99 | 1.15 | 6.2 |

The model sits on the 2.5 Å threshold and flickers across it 5.6 times per µs,
against 1.5 for MD (at 10 ns sampling). That is why its folded fraction falls
below MD's. The one unfolded start does not refold (0.08, against 0.85 for MD),
and no start unfolds deeply. Chignolin is 10 residues, and the smallest
MSR_cath2 domain is 51. Every residue is a terminus or surface, and the
model's extra motion in rigid cores (Results above) has no core to sit in.
The Chignolin result is a size extrapolation failure, separate from the cold
dynamics seen on the larger two.

**Where this leaves zero-shot use.** The model gives structurally sound
microsecond trajectories of unseen proteins with the right flexibility pattern.
It cannot reproduce folding or unfolding kinetics at another temperature. That
needs a temperature input and training data that contain transitions.
Specialists trained on each system's own MD remain closer on NuG2, and are
indistinguishable from the zero-shot model on BBA and Chignolin at 8 starts.

![Zero-shot RMSD traces](figures/zero_shot_fast_folders_rmsd.png)

*CA-RMSD to the native structure. One row per system; four starts per system,
evenly spaced through its starts (not picked). Each panel shows the paired MD,
the specialist (seed 0) and the zero-shot model (seed 0). All three traces are
drawn every 10 ns, because MD at 0.2 ns looks jumpier from the sampling alone.
Right: distributions over all held-out MD frames and every frame of every seed.
The folded percentages there use the whole held-out MD, not the paired windows
in the table. Made by `examples/plot_zero_shot_rmsd.py`.*

The traces show the summary statistics directly:
* **NuG2:** the zero-shot model sits flatter than MD both in the folded state
  and in the unfolded start (start 13). There it drifts to a more compact
  7–8 Å, while MD ranges over 9–18 Å.
* **BBA:** the zero-shot model wanders less than MD and the specialist, and
  piles up near 8–9 Å.
* **Chignolin:** start 3 is the unfolded start, where MD and the specialist
  refold within about 100 ns and the zero-shot model stays at 2.5–4 Å. Starts
  5 and 7 show folded starts loosening to about 2–3 Å, a state MD visits only
  in passing.

## Note (2026-12-16): the training corpus holds no fast-folder relative

The zero-shot claim on NuG2 rests on MSR_cath2 containing nothing like it.
That was assumed, not checked. It has now been checked, and widened to the
whole Lindorff-Larsen 2011 set: every one of MSR_cath2's 1,040 chains was
locally aligned against **all twelve** fast folders (plus wild-type protein G
B1, the scaffold NuG2 was engineered from), and **none scores above 40%** on
any of them. The best against NuG2 is 14.3% (`cath2_5i2lA00`) and against
wild-type GB1 11.6%, inside the chance band for a 56-residue query (median 5%).

The same scan over every corpus on this machine found 1,764 relatives — 1,756
in megasim, 5 in mdCATH, 3 in ATLAS — and **zero in MSR_cath2**. So the
zero-shot results above stand as zero-shot, and MSR_cath2 would also be a
clean training corpus for the nine fast folders not yet scored.

Method and the full breakdown are in [`prod_protocol.md`](prod_protocol.md),
under "Homologs of the evaluation systems"; the check runs as part of
`examples/build_prod_split.py`.
