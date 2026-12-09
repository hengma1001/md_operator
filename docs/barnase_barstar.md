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
