# Barnase–barstar: zero-shot test of the ATLAS model on protein association

Written before the runs (2026-12-09).

## Question

Can the ATLAS baseline (`runs/atlas_flowfull/final.pt`, flow_full, 100k steps,
trained on single chains only) generate trajectories of a two-protein system
it was never trained on? Two questions sit inside that. Does it hold a bound
complex together with the right interface? And does it move two separate
proteins relative to each other the way MD does, including association?

## Data

Plattner, Doerr, De Fabritiis & Noé (2017), barnase–barstar, AMBER, explicit
solvent: 1,553 adaptive-sampling runs of 200 ns, one frame per ns
(`/homes/heng.ma/Research/FoldingTraj/barnase_barstar/amber-adaptive`).
Prepared by `examples/prepare_barnase_barstar.py` into `data/barnase_barstar/`:

* heavy atoms only (1,596; barnase 110 residues, barstar 89), Angstrom;
* the PDB has both proteins in one chain, so the topology is rebuilt as two
  chains (as one chain, mdtraj infers a peptide bond from barnase residue 110
  to barstar residue 1);
* each protein is whole in every frame, but barstar can sit in any periodic
  image. It is shifted by whole box vectors to the image nearest barnase. The
  model works in open space, so that image is the only one it can be compared
  with.

Measures, per frame:

* **COM distance**, barnase to barstar (crystal 1BRS: 23.2 Å);
* **fnat**, the fraction of the 47 crystal interface residue contacts that are
  formed. Crystal contacts are residue pairs with a heavy-atom distance < 4.5 Å
  in 1BRS chains B–E; formed means < 6 Å. Bound: fnat ≥ 0.5; unbound: < 0.1;
* **worst cross-chain contact**, the closest barnase–barstar heavy-atom pair;
* **relative move**, the change in barstar's COM per step in barnase's frame
  (barnase superposed between the two frames).

What the MD contains:

| | runs | frames bound | median COM | notes |
|---|---|---|---|---|
| start bound (`brun-*`) | 797 | 100% | 24.2 Å | none dissociates (fnat < 0.1) in 200 ns |
| start unbound (fnat < 0.1 at frame 0) | 716 | 0.3% | ~28 Å | mostly non-native encounter complexes; 7 reach fnat ≥ 0.5 within 200 ns |

Relative move per step in MD (sample of 40 runs per state): bound, median
1.1 Å at 5 ns; unbound, median 2.7 Å and 95th percentile 34.9 Å at 5 ns. The
unbound proteins stick most of the time, and occasionally diffuse far.

Barstar is in the ATLAS training set as a monomer (1b2s chains E and F, from a
barnase–barstar complex). Barnase is not. Neither complex nor any two-chain
system is.

## What was seen before writing the predictions

Two starts (one bound, one unbound) × 8 replicas × 4–12 steps of 5 ns, to check
the inputs:

* **Each protein alone is fine**: bond RMS 0.11 Å, steps of 1.3 Å, ATLAS-like.
* **As two chains, the complex collapses into itself.** Every barnase–barstar
  pair gets the "different chain" pair feature, which no ATLAS chain has. The
  COM distance falls from 24 to 10 Å in 20 ns (bound start), and 25 to 12 Å
  (unbound start), with bond RMS 0.3–0.4 Å. Steric guidance keeps the worst
  contact above 2.1 Å, so the proteins deform around each other instead of
  overlapping.
* **As one chain, it behaves.** Bound start: COM 23.1 Å and fnat 0.92 after
  60 ns (MD 23.6 Å, 0.98). Unbound start: COM stays ~34 Å, fnat ~0. Bond RMS
  0.13–0.19 Å.

So the primary encoding is **one chain**, with barstar's residue numbers
shifted so that every barnase–barstar offset exceeds the model's
`relpos_max_offset` (32): each cross-protein pair falls in the "far apart in
sequence" bin, which every ATLAS chain has, and the junction is not a false
peptide neighbour. (Numbering 1–199 straight through, as the source PDB does,
gave slightly better bonds in the pilot, 0.12 against 0.16 Å, but makes
barnase 110 and barstar 1 sequence neighbours. It is not tested further.)

## Design

`examples/eval_barnase_barstar.py`, baseline checkpoint, the ATLAS operating
sampler: 5 ns steps, 32 ODE steps, steric guidance 0.05.

* **Starts.** All 716 unbound-start runs, one rollout each; 32 bound-start
  runs drawn at random (seed 0), three rollouts each.
* **Rollouts.** From the run's real MD frames at 0 and 5 ns, 39 steps of 5 ns,
  to 200 ns. Compared with the same run's MD at the same times (10–200 ns,
  every 5 ns).
* **One-step test.** The first model step (5 → 10 ns from real MD history)
  against MD's 5 → 10 ns, same runs.
* **Diagnostic arm.** The 96 bound rollouts again with the two-chain encoding,
  to put the collapse on record.

Intervals: 95% bootstrap over runs (replicas averaged within a run).

## Predictions

**Bound complex (one chain).**

1. It stays bound: ≥ 90% of model frames have fnat ≥ 0.5 (MD 100%).
2. Mean fnat within 0.1 of MD's, and mean COM distance within 1 Å of MD's.
3. Per-chain CA RMSF Pearson r with the bound MD ≥ 0.8 for each protein, and
   RMSF scale (model / MD) between 0.8 and 1.4.
4. Bond RMS above the ATLAS 0.124 Å, and at most 0.20 Å.

**Unbound proteins (one chain).**

5. Relative motion is too slow. On the first step, the model's median relative
   move is below MD's, and its 95th percentile is less than half of MD's. The
   model has never seen one rigid body diffuse away from another, and its lag
   response on ATLAS is 60%.
6. Association is no more frequent than in MD: at most 7 of the 716 runs reach
   fnat ≥ 0.5 within 200 ns (MD: 7).
7. The pooled COM-distance distribution over 10–200 ns has a median within 2 Å
   of MD's, and a 95th percentile below MD's (less spread to large separation).

**Both.**

8. No interpenetration: the worst cross-chain contact is ≥ 2.0 Å in ≥ 99% of
   model frames (guidance floor 2.3 Å).

**Two-chain diagnostic.**

9. The bound complex collapses: mean COM at 200 ns < 18 Å and bond RMS
   > 0.3 Å.

**What this can and cannot show.** It tests transfer of a single-chain model to
a complex without retraining. It is one checkpoint and one encoding, chosen
after a two-start pilot (above). A failure on 5–7 says the model lacks
inter-protein dynamics, which is expected; it does not say a model trained on
complexes would fail.

## Results (2026-12-09)

`examples/analyze_barnase_barstar.py`; outputs in `runs/bnbs_zeroshot/` (one
chain, 812 rollouts) and `runs/bnbs_twochain/` (96), each with
`summary.json`. Intervals: 95% bootstrap over runs.

![Barnase-barstar zero-shot rollouts against MD](figures/barnase_barstar_zeroshot.png)

### Bound starts (32 runs × 3 rollouts, one chain)

| | model | MD, same runs and times | model − MD |
|---|---|---|---|
| frames bound (fnat ≥ 0.5) | 53.6% [47.0, 60.5] | 100% | −46 pts [−53, −40] |
| mean fnat | 0.548 [0.521, 0.575] | 0.891 [0.867, 0.915] | −0.343 [−0.362, −0.325] |
| mean COM distance | 24.58 Å [24.25, 24.92] | 24.25 Å [24.13, 24.36] | +0.33 [+0.05, +0.64] |
| CA RMSF Pearson, barnase / barstar | 0.861 / 0.643 | — | — |
| RMSF scale (model / MD), barnase / barstar | 2.22 / 1.83 | — | — |
| bond RMS | 0.185 Å [0.184, 0.186] | — | — |
| worst cross-chain contact ≥ 2.0 Å | 100% of frames | 100% | — |

**The complex stays together at the right distance, but the interface
drifts.** The COM distance holds at 24.6 Å for the full 200 ns. fnat starts at
0.87 at 10 ns, about MD's 0.90, and falls steadily to 0.69 at 50 ns, 0.53 at
100 ns and 0.35 at 200 ns, while MD stays at 0.89 throughout.

**What drives it is the proteins deforming, not the interface opening.**
Median CA-RMSD of each protein to its 5 ns structure:

| | 10 ns | 50 ns | 200 ns |
|---|---|---|---|
| barnase, model / MD | 1.36 / 1.24 Å | 2.72 / 1.54 Å | 5.06 / 1.84 Å |
| barstar, model / MD | 0.99 / 0.79 Å | 1.90 / 0.86 Å | 2.87 / 0.89 Å |

This is the long-rollout drift already seen on ATLAS, not something specific to
the complex: ATLAS validation chains of 90–130 residues reach 4.0 Å median from
their start after 20 × 5 ns. Over 200 ns it more than doubles the RMSF and
takes the interface residues with it. The largest RMSF excess is in barnase's
37–43 loop and C-terminus and in barstar's N-terminus. Whether the interface
would hold on proteins that did not drift is not separated by this test.

### Unbound starts (716 runs × 1 rollout, one chain)

| | model | MD | |
|---|---|---|---|
| first-step relative move, median | 2.86 Å [2.62, 2.99] | 3.89 Å [3.55, 4.33] | model slower |
| first-step relative move, 95th pct | 8.69 Å [8.06, 9.76] | 61.6 Å (46.1 time-continuous) | 5–7× smaller |
| all-step relative move, p50 / p95 / p99 | 2.1 / 5.7 / 9.4 Å | 2.7 / 16.3 / 51.6 Å (time-continuous) | no long jumps |
| runs reaching fnat ≥ 0.5 in 200 ns | 0 / 716 | 7 / 716 | |
| COM distance, p5 / p50 / p95 | 22.5 / 27.9 / 37.5 Å | 24.5 / 28.1 / 35.6 Å | |
| COM below MD's minimum (21.8 Å) | 2.5% of frames | 0 | |
| worst cross-chain contact ≥ 2.0 Å | 100% | 99.9% | |
| bond RMS | 0.177 Å | — | |

The MD tail needed one correction. In 39 of the 716 first steps barstar is near
half the box away and the nearest periodic image switches, which adds jumps of
a box length. Following the image continuously in time, MD's 95th percentile
is 46 Å, not 62. The remaining large moves are real: a free protein diffuses
tens of Å in 5 ns.

**The model moves the proteins relative to each other like stuck encounter
complexes and never lets them diffuse.** Its typical step is close to MD's
(median 2.1 against 2.7 Å over all steps), but its largest steps are 10–20 Å
against MD's 50–90. It never produced a free-diffusion jump, and never
associated. It also lets the proteins approach closer than MD ever does: 2.5%
of frames have a COM distance below MD's minimum, down to 18.7 Å. Guidance
keeps atoms ≥ 2.1 Å apart, so the surfaces press into each other rather than
overlap.

### Two-chain diagnostic (bound, 96 rollouts)

The complex collapses into itself: COM 18 Å at 10 ns and 2.6 Å at 200 ns
(MD 24.3), bond RMS 0.42 Å, and 16% of frames have cross-chain contacts below
2.0 Å even with guidance.

### Verdicts

| # | prediction | result | verdict |
|---|---|---|---|
| 1 | bound ≥ 90% of frames | 53.6% | **missed** |
| 2 | fnat within 0.1 of MD; COM within 1 Å | fnat −0.34; COM +0.33 Å | **missed** on fnat, held on COM |
| 3 | RMSF r ≥ 0.8 per protein; scale 0.8–1.4 | r 0.86 / 0.64; scale 2.2 / 1.8 | **missed** (barnase r held) |
| 4 | bond RMS above 0.124, ≤ 0.20 Å | 0.185 / 0.177 Å | **held** |
| 5 | first-step median below MD's; 95th pct < half of MD's | 2.86 vs 3.89; 8.7 vs 46–62 Å | **held** |
| 6 | ≤ 7 of 716 associate | 0 | **held** (the model never associates) |
| 7 | COM median within 2 Å; 95th pct below MD's | 27.9 vs 28.1; 37.5 vs 35.6 Å | median **held**, 95th **missed** |
| 8 | worst contact ≥ 2.0 Å in ≥ 99% of frames | 100% | **held** |
| 9 | two chains collapse: COM < 18 Å, bonds > 0.3 Å | 2.6 Å, 0.42 Å | **held** |

### Reading

Zero-shot, the ATLAS model does not generate barnase–barstar trajectories that
can stand in for MD.

* **What transfers.** Encoded as one chain, each protein keeps ATLAS-quality
  geometry (bonds 0.18 Å, no clashes), the bound complex stays at the right
  separation, and one-step relative motion is about the right size for stuck
  proteins.
* **What fails, and why.**
  * The interface erodes over 200 ns because the proteins themselves drift, as
    on ATLAS. The time scale that matters here, 200 ns, is longer than the
    100 ns the ATLAS evaluation covers.
  * Free diffusion is absent, so association cannot happen. The model has only
    seen displacements of a few Å, and a second protein diffusing away is far
    outside that.
  * The model's own chain-pair feature is unusable: as two chains the complex
    implodes.
* **What would be needed.** Training data with complexes (so the cross-chain
  feature means something), and either much longer rollouts trained against
  drift or a separate treatment of the rigid-body relative motion.
