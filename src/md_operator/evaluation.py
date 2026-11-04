"""Scoring a trained propagator against the MD it was trained to emulate.

A falling loss says the denoiser fits its objective. It says nothing about
whether a *sampled* step looks like an MD step, and the two come apart easily:
a model that ignores its conditioning entirely and always emits its marginal
displacement can post a perfectly respectable flow-matching loss, because at the
low noise levels most training steps sample, the noisy input already reveals the
answer. So everything here works on samples drawn through the full ODE, and
compares them against the same held-out frames rather than a remembered number.

Four questions, in increasing order of how hard they are to fake:

* :func:`step_size_response` -- *how far* does a step move, as a function of lag
  and temperature? A scalar per condition, and the easiest thing to get right.
* :func:`bonded_geometry` -- are bonded distances right? Cheap, but narrow:
  bonded neighbours can be near-perfect while the structure is still physically
  impossible, so never read it alone.
* :func:`steric_clashes` -- do non-bonded atoms overlap? On this model that term
  turned out to carry 93% of the gap to a force-field energy, while bond RMS
  looked healthy. It is the metric that catches what the other one cannot.
* :func:`per_atom_mobility` -- does the model know *which* atoms move? This is
  the one that cannot be faked by a global scale factor: a model emitting
  isotropic noise of the right magnitude scores zero here.
* :func:`rollout_stability` -- does it survive being fed its own output? The
  failure mode of every autoregressive emulator, and invisible in single-step
  metrics.
* :func:`drift_field` -- *why* does a rollout drift where it drifts? Separates
  the two mechanisms that move an emulated ensemble off the physical one: a
  biased mean step, and a too-narrow spread.
* :func:`conformational_coverage` -- does a long rollout land in the same region
  of conformational space the simulation occupies? Only meaningful on a
  trajectory that actually samples its landscape, which rules out short runs,
  but it is the closest thing here to asking whether the dynamics are right.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from . import parallel
from .frames import encode_window
from .model import FlowOperator
from .model.geometry import rigid_align, rmsd
from .rollout import rollout
from .system import SystemConditioning

__all__ = [
    "Sampler",
    "bonded_geometry",
    "bootstrap_mean",
    "percentile_ci",
    "conformational_coverage",
    "drift_field",
    "steric_clashes",
    "infer_bonds",
    "lag_response",
    "per_atom_mobility",
    "rollout_stability",
    "semigroup_consistency",
    "step_size_response",
]


# ---------------------------------------------------------------------------
# error bars
# ---------------------------------------------------------------------------


def bootstrap_mean(values, *, n_boot: int = 20000, seed: int = 0) -> np.ndarray:
    """Resample ``values`` with replacement and return the bootstrap means.

    Every number this module reports is an average over a finite number of
    start points, and the spread between those starts is large -- a folded
    region and an unfolded one step very differently. Reporting the average
    without the interval has twice produced a "finding" on this project that a
    larger sample erased.
    """
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    return values[rng.integers(0, len(values), (n_boot, len(values)))].mean(axis=1)


def percentile_ci(samples, *, level: float = 95.0) -> tuple[float, float]:
    """The central ``level``% interval of a bootstrap distribution."""
    tail = (100.0 - level) / 2.0
    lo, hi = np.percentile(np.asarray(samples, dtype=float), [tail, 100.0 - tail])
    return float(lo), float(hi)


# ---------------------------------------------------------------------------
# bonds
# ---------------------------------------------------------------------------


def infer_bonds(
    system: SystemConditioning,
    *,
    min_dist: float = 1.0,
    max_dist: float = 1.95,
    in_place: bool = True,
) -> SystemConditioning:
    """Infer covalent heavy-atom bonds from the reference structure by distance.

    The ESMFold2 conditioning cache carries no connectivity -- the denoiser never
    needed any -- so a chemistry check has to recover it. Heavy atoms bonded in a
    protein sit between ~1.2 and ~1.85 Angstrom apart while the closest
    non-bonded contacts are beyond ~2.4, so a distance window separates them
    cleanly enough for a geometry *probe*. It is not a substitute for a real
    topology: it will miss a bond distorted in the reference frame and can invent
    one across an unusually tight contact. Use it to detect a structure falling
    apart, not to assign chemistry.
    """
    if system.reference_xyz is None:
        raise ValueError("infer_bonds needs system.reference_xyz")
    if system.batch_size != 1:
        raise ValueError("infer_bonds expects a batch-1 system")

    xyz = system.reference_xyz[0]
    mask = system.ref_mask[0].bool()
    real = torch.nonzero(mask).flatten()
    dist = torch.cdist(xyz[real], xyz[real])
    i, j = torch.nonzero((dist > min_dist) & (dist < max_dist), as_tuple=True)
    keep = i < j  # each pair once
    pairs = torch.stack([real[i[keep]], real[j[keep]]], dim=-1).unsqueeze(0)

    target = system if in_place else system.copy()
    target.bonds = pairs
    target.bond_mask = torch.ones(1, pairs.shape[1], dtype=torch.bool, device=pairs.device)
    target.bond_lengths = torch.linalg.norm(xyz[pairs[0, :, 0]] - xyz[pairs[0, :, 1]], dim=-1).unsqueeze(0)
    return target


def _bond_deviation(system: SystemConditioning, frames: Tensor) -> Tensor:
    """``[B]`` RMS deviation of bonded distances from their reference lengths."""
    i, j = system.bonds[..., 0], system.bonds[..., 1]
    if i.shape[0] != frames.shape[0]:
        i, j = i.expand(frames.shape[0], -1), j.expand(frames.shape[0], -1)
    left = torch.gather(frames, 1, i.unsqueeze(-1).expand(-1, -1, 3))
    right = torch.gather(frames, 1, j.unsqueeze(-1).expand(-1, -1, 3))
    dist = torch.linalg.norm(left - right, dim=-1)
    ref = system.bond_lengths.expand(frames.shape[0], -1)
    return torch.sqrt(((dist - ref) ** 2).mean(dim=-1))


# ---------------------------------------------------------------------------
# sampling helper
# ---------------------------------------------------------------------------


@dataclass
class Sampler:
    """Draws ``n`` next-frames for a given start, in the conditioning frame.

    Everything is compared in the *superposed* frame the operator works in, so
    the model's output and the MD reference are never rotated relative to one
    another by the comparison itself.
    """

    model: object
    device: str = "cuda"
    n_samples: int = 16
    ode_steps: int = 24
    sampler: str = "heun"
    #: Which variable the ODE integrates in: ``"auto"`` (``"t"`` at 8 steps or
    #: fewer, ``"sigma"`` above), ``"sigma"`` (EDM probability flow) or ``"t"``
    #: (the flow-matching ODE). See :meth:`md_operator.model.flow.FlowOperator.sample`.
    space: str = "auto"
    #: Step placement for ``space="t"``.
    schedule: str = "karras"
    #: Optional sampling-time energy guidance; see :mod:`md_operator.guidance`.
    guidance_spec: dict | None = None

    def __post_init__(self) -> None:
        self.flow = FlowOperator(self.model)
        self.cfg = self.model.config

    def draw(self, system, history: Tensor, lag_ps: float, temperature_k: float, seed: int) -> Tensor:
        """``[n, A, 3]`` sampled next frames, in the conditioning frame."""
        from .rollout import propagate

        many = system.expand(self.n_samples)
        hist = history.expand(self.n_samples, *history.shape[1:]).contiguous()
        return propagate(
            self.flow,
            many,
            hist,
            lag_ps=lag_ps,
            temperature_k=temperature_k if self.cfg.temperature_conditioning else None,
            steps=self.ode_steps,
            sampler=self.sampler,
            space=self.space,
            schedule=self.schedule,
            guidance_spec=self.guidance_spec,
            generator=torch.Generator(device=self.device).manual_seed(seed),
        )


def _starts(n_frames: int, lag: int, count: int) -> list[int]:
    lo, hi = lag, n_frames - lag - 1
    if hi <= lo:
        return []
    return [int(round(v)) for v in np.linspace(lo, hi, min(count, hi - lo))]


def _md_reference(source, system, cfg, start: int, lag: int, device: str) -> tuple[Tensor, Tensor]:
    """``(history, true displacement)`` for one window, in the conditioning frame.

    ``lag`` is in **frames**, always -- it indexes ``source.coords`` directly.
    Converting it for the model means ``lag * source.frame_interval_ps``, never
    a hardcoded factor. Four metrics here used ``lag * 1000.0``, which is right
    only for mdCATH's 1 ns frames and told the model to take a 5x longer step
    than the MD it was being compared against on the 200 ps folding
    trajectories.
    """
    idx = np.array([start - lag, start, start + lag])
    window = torch.from_numpy(np.array(source.coords[idx], dtype=np.float32)).to(device)
    history = window[:2].unsqueeze(0)
    _, y_true, _ = encode_window(history, window[2].unsqueeze(0), system.ref_mask.bool(), cfg, system.reference_xyz)
    return history, y_true


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------


@torch.no_grad()
def step_size_response(sampler: Sampler, system, source, *, lags, n_starts: int = 48) -> list[dict]:
    """How far a sampled step moves, against how far MD moves, per lag.

    The per-start spread is large, and the lag *response* -- the ratio between
    the longest and shortest lag -- divides two noisy means, so it needs far
    more start points than it looks like it does. At ``n_starts=8`` the same
    checkpoint has measured anywhere from x1.06 to x1.60 on Chignolin. The
    per-start values are returned as ``model_steps_A`` / ``md_steps_A`` so a
    caller can bootstrap an interval; see ``lag_response``.
    """
    cfg = sampler.cfg
    flat_mask = system.ref_mask[0].bool()
    out = []
    for lag in lags:

        def one(start: int, lag: int = lag) -> tuple[float, float]:
            history, y_true = _md_reference(source, system, cfg, start, lag, sampler.device)
            md = float(torch.sqrt(((y_true[0][flat_mask] ** 2).sum(-1)).mean()))
            drawn = sampler.draw(system, history, lag * source.frame_interval_ps, source.temperature_k, seed=start)
            disp = drawn - history[:, -1]
            return md, float(torch.sqrt(((disp[:, flat_mask] ** 2).sum(-1)).mean()))

        rows = parallel.map_ordered(one, _starts(source.num_frames, lag, n_starts))
        md, model = [r[0] for r in rows], [r[1] for r in rows]
        if md:
            out.append(
                {
                    "lag_ns": lag,
                    "md_step_A": float(np.mean(md)),
                    "model_step_A": float(np.mean(model)),
                    "ratio": float(np.mean(model) / max(np.mean(md), 1e-6)),
                    "md_steps_A": np.asarray(md),
                    "model_steps_A": np.asarray(model),
                }
            )
    return out


def lag_response(steps: list[dict], *, n_boot: int = 20000, seed: int = 0) -> dict:
    """Longest-to-shortest-lag step ratio, with a bootstrap interval.

    Resamples start points (the unit of independence) to put a 95% CI on the
    model and MD response ratios and on ``fraction``, the model's share of the
    response MD shows, ``(model - 1) / (md - 1)``. That last quantity divides
    by a small number and its interval is correspondingly wide -- report it.
    """
    if len(steps) < 2:
        raise ValueError("need at least two lags to form a response ratio")
    rng = np.random.default_rng(seed)
    short, long = steps[0], steps[-1]

    def draw(key: str, rec: dict) -> np.ndarray:
        a = rec[key]
        return a[rng.integers(0, len(a), (n_boot, len(a)))].mean(1)

    model = draw("model_steps_A", long) / draw("model_steps_A", short)
    md = draw("md_steps_A", long) / draw("md_steps_A", short)
    frac = (model - 1.0) / np.where(np.abs(md - 1.0) < 1e-6, np.nan, md - 1.0)

    def ci(a: np.ndarray) -> tuple[float, float]:
        lo, hi = np.nanpercentile(a, [2.5, 97.5])
        return float(lo), float(hi)

    return {
        "lag_ns_short": short["lag_ns"],
        "lag_ns_long": long["lag_ns"],
        "model": float(long["model_step_A"] / short["model_step_A"]),
        "model_ci": ci(model),
        "md": float(long["md_step_A"] / short["md_step_A"]),
        "md_ci": ci(md),
        "fraction": float(np.nanmedian(frac)),
        "fraction_ci": ci(frac),
        "n_starts": int(len(short["model_steps_A"])),
    }


@torch.no_grad()
def bonded_geometry(sampler: Sampler, system, source, *, lag: int, n_starts: int = 4) -> dict:
    """RMS bond-length deviation of sampled frames, against two reference points.

    A bare number here is uninterpretable, so both bracketing cases come with it:

    * ``md_bond_rms_A`` -- what a real MD frame scores. The floor.
    * ``isotropic_bond_rms_A`` -- what you get by displacing every atom
      independently by the same RMS distance the model moved them. The ceiling,
      and the score of a model that has learned nothing about the *correlation*
      between neighbouring atoms' motion.

    Landing between the two is the interesting case, and says how much local
    structure the model has actually acquired.
    """
    if system.bonds is None:
        infer_bonds(system)
    cfg = sampler.cfg
    flat_mask = system.ref_mask[0].bool()

    def one(start: int) -> tuple[float, float, float]:
        history, _ = _md_reference(source, system, cfg, start, lag, sampler.device)
        true_next = (
            torch.from_numpy(np.array(source.coords[start + lag], dtype=np.float32))
            .float()
            .to(sampler.device)
            .unsqueeze(0)
        )
        md = float(_bond_deviation(system, true_next).mean())

        drawn = sampler.draw(system, history, lag * source.frame_interval_ps, source.temperature_k, seed=start)
        model = float(_bond_deviation(system.expand(drawn.shape[0]), drawn).mean())

        # the control: uncorrelated displacement of the same RMS magnitude (off
        # the global RNG, so it alone is not reproduced exactly across world sizes)
        step = float(torch.sqrt((((drawn - history[:, -1])[:, flat_mask] ** 2).sum(-1)).mean()))
        noise = history[:, -1] + (step / np.sqrt(3.0)) * torch.randn_like(history[:, -1])
        return md, model, float(_bond_deviation(system, noise).mean())

    rows = parallel.map_ordered(one, _starts(source.num_frames, lag, n_starts))
    md, model, isotropic = ([r[i] for r in rows] for i in range(3))
    return {
        "md_bond_rms_A": float(np.mean(md)),
        "model_bond_rms_A": float(np.mean(model)),
        "isotropic_bond_rms_A": float(np.mean(isotropic)),
        # per start, so a caller can bootstrap or pair them across checkpoints
        "md_bond_rms_per_start_A": np.asarray(md),
        "model_bond_rms_per_start_A": np.asarray(model),
    }


@torch.no_grad()
def per_atom_mobility(sampler: Sampler, system, source, *, lag: int, n_starts: int = 6) -> dict:
    """Does the model know *which* atoms move?

    Builds a per-atom RMS displacement profile for MD and for the model over the
    same starts, and correlates them across atoms. A model that emits isotropic
    noise of exactly the right magnitude scores ~0 here; only one that has
    learned where a protein is floppy -- loops and sidechain tips against a rigid
    core -- scores high.
    """
    cfg = sampler.cfg
    flat_mask = system.ref_mask[0].bool()

    def one(start: int) -> tuple[Tensor, Tensor]:
        history, y_true = _md_reference(source, system, cfg, start, lag, sampler.device)
        drawn = sampler.draw(system, history, lag * source.frame_interval_ps, source.temperature_k, seed=start)
        disp = drawn - history[:, -1]
        return (y_true[0] ** 2).sum(-1).cpu(), (disp**2).sum(-1).mean(dim=0).cpu()

    rows = parallel.map_ordered(one, _starts(source.num_frames, lag, n_starts))
    count = len(rows)
    if not count:
        return {}
    # summed in start order, so the profile does not depend on how starts were sharded
    md_sq, model_sq = rows[0]
    for md_step, model_step in rows[1:]:
        md_sq, model_sq = md_sq + md_step, model_sq + model_step

    cpu_mask = flat_mask.cpu()
    md_profile = torch.sqrt(md_sq[cpu_mask] / count).numpy()
    model_profile = torch.sqrt(model_sq[cpu_mask] / count).numpy()
    pearson = float(np.corrcoef(md_profile, model_profile)[0, 1])
    order_md = np.argsort(np.argsort(md_profile))
    order_model = np.argsort(np.argsort(model_profile))
    spearman = float(np.corrcoef(order_md, order_model)[0, 1])
    return {
        "mobility_pearson": pearson,
        "mobility_spearman": spearman,
        "md_mobility_spread": float(md_profile.std() / max(md_profile.mean(), 1e-8)),
        "model_mobility_spread": float(model_profile.std() / max(model_profile.mean(), 1e-8)),
        # the per-atom profiles, and the number of starts they average over, so
        # that a caller scoring several disjoint slices can pool them -- an RMS
        # profile is not linear in the starts, so the weight has to travel with
        # it: sqrt(sum(n_b * profile_b**2) / sum(n_b)).
        "md_profile_A": md_profile.tolist(),
        "model_profile_A": model_profile.tolist(),
        "n_starts_used": count,
    }


@torch.no_grad()
def steric_clashes(
    sampler: Sampler,
    system,
    source,
    *,
    lag: int,
    n_starts: int = 4,
    contact_A: float = 2.6,
    bonded_exclusion: int = 2,
) -> dict:
    """Non-bonded atom pairs closer than a physical contact distance.

    Bond-length RMS is a narrow check: it constrains atoms that are *supposed*
    to be close and says nothing about atoms that should not be. A structure can
    post a good bond RMS and still have atoms sitting inside one another, which
    is both physically impossible and invisible to every other metric here.

    Measured directly: the fraction of frames containing at least one
    non-bonded heavy-atom pair below ``contact_A``, and the worst such distance.
    Pairs within ``bonded_exclusion`` bonds of each other are excluded via the
    bond graph, since those are legitimately close.

    Calibrate against the same quantity computed on real MD frames, which is
    returned alongside -- the threshold is a convention, the comparison is not.
    """
    if system.bonds is None:
        infer_bonds(system)
    device = sampler.device
    n_atoms = system.num_atoms

    # atoms within `bonded_exclusion` bonds are allowed to be close
    adj = torch.zeros(n_atoms, n_atoms, dtype=torch.bool, device=device)
    b = system.bonds[0]
    adj[b[:, 0], b[:, 1]] = True
    adj[b[:, 1], b[:, 0]] = True
    reach = adj.clone()
    for _ in range(bonded_exclusion - 1):
        reach = reach | (reach.float() @ adj.float() > 0)
    excluded = reach | torch.eye(n_atoms, dtype=torch.bool, device=device)
    real = system.ref_mask[0].to(device)
    excluded = excluded | ~real[:, None] | ~real[None, :]

    def _worst(frames: Tensor) -> Tensor:
        d = torch.cdist(frames, frames)
        d = d.masked_fill(excluded.unsqueeze(0), float("inf"))
        return d.reshape(frames.shape[0], -1).min(dim=-1).values

    def one(start: int) -> tuple[Tensor, Tensor]:
        history, _ = _md_reference(source, system, sampler.cfg, start, lag, device)
        nxt = torch.from_numpy(np.array(source.coords[start + lag], dtype=np.float32)).to(device).unsqueeze(0)
        drawn = sampler.draw(system, history, lag * source.frame_interval_ps, source.temperature_k, seed=start)
        return _worst(nxt).cpu(), _worst(drawn).cpu()

    rows = parallel.map_ordered(one, _starts(source.num_frames, lag, n_starts))
    md_worst, model_worst = [r[0] for r in rows], [r[1] for r in rows]
    md_w = torch.cat(md_worst).numpy()
    model_w = torch.cat(model_worst).numpy()
    return {
        "contact_A": contact_A,
        "md_worst_contact_A": float(np.median(md_w)),
        "model_worst_contact_A": float(np.median(model_w)),
        "md_clashing_fraction": float((md_w < contact_A).mean()),
        "model_clashing_fraction": float((model_w < contact_A).mean()),
        # per-frame closest approaches, so disjoint slices can be pooled into
        # one clashing fraction rather than averaged as eight small ones
        "md_worst_A": md_w.tolist(),
        "model_worst_A": model_w.tolist(),
    }


@torch.no_grad()
def drift_field(
    sampler: Sampler,
    system,
    source,
    *,
    native: Tensor,
    lag: int,
    subset: Tensor | None = None,
    n_bins: int = 6,
    n_per_bin: int = 6,
    n_md_frames: int = 4000,
    seed: int = 0,
) -> list[dict]:
    """Per-step drift and spread along the folding coordinate, model against MD.

    An emulated ensemble can sit in the wrong place for two quite different
    reasons, and they need different fixes:

    * **Biased drift.** The mean step is systematically directed -- the model
      pulls toward the native state harder (or more weakly) than the free energy
      does. That is a property of the learned conditional mean, and only
      retraining or a Metropolis correction changes it.
    * **Deficient spread.** The mean step is right but the conditional
      distribution is too narrow. Iterating a too-narrow kernel concentrates the
      chain in whatever basin it starts near, regardless of the drift being
      correct. A deterministic probability-flow ODE is a known way to produce
      this, and it is fixable at *sampling* time -- by adding churn -- with no
      retraining at all.

    Both are measured here as a function of position along the coordinate:
    conditioning frames are drawn from MD across the RMSD range, and for each,
    MD's own next frame is compared against the model's sampled next frames.
    ``md_drift`` and ``model_drift`` are mean changes in RMSD-to-native over the
    lag; ``md_spread`` and ``model_spread`` are the standard deviations.
    """
    device = sampler.device
    native = native.to(device)
    if subset is not None:
        subset = subset.to(device)
        weights = torch.ones(1, subset.numel(), device=device)
    else:
        weights = system.ref_mask.to(torch.float32)

    def _rmsd_to_native(frames: Tensor) -> Tensor:
        if subset is not None:
            frames = frames[:, subset]
        ref = native.expand(frames.shape[0], -1, -1)
        w = weights.expand(frames.shape[0], -1)
        return rmsd(rigid_align(frames, ref, w), ref, w)

    # survey MD to find the RMSD range, then pick conditioning frames across it
    rng = np.random.default_rng(seed)
    survey = np.sort(rng.choice(np.arange(lag, source.num_frames - lag - 1), size=n_md_frames, replace=False))
    vals = []
    for chunk in np.array_split(survey, max(1, len(survey) // 250)):
        f = torch.from_numpy(np.array(source.coords[chunk], dtype=np.float32)).to(device)
        vals.append(_rmsd_to_native(f).cpu().numpy())
    survey_rmsd = np.concatenate(vals)

    edges = np.quantile(survey_rmsd, np.linspace(0.02, 0.98, n_bins + 1))
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        pool = survey[(survey_rmsd >= lo) & (survey_rmsd < hi)]
        if len(pool) < 2:
            continue
        picks = rng.choice(pool, size=min(n_per_bin, len(pool)), replace=False)
        md_d, model_d, model_s, centres = [], [], [], []
        for start in picks:
            start = int(start)
            idx = np.array([start - lag, start])
            history = torch.from_numpy(np.array(source.coords[idx], dtype=np.float32)).to(device).unsqueeze(0)
            here = float(_rmsd_to_native(history[:, -1]))
            centres.append(here)

            nxt_md = torch.from_numpy(np.array(source.coords[start + lag], dtype=np.float32)).to(device).unsqueeze(0)
            md_d.append(float(_rmsd_to_native(nxt_md)) - here)

            drawn = sampler.draw(system, history, lag * source.frame_interval_ps, source.temperature_k, seed=start)
            r = _rmsd_to_native(drawn).cpu().numpy()
            model_d.append(float(r.mean()) - here)
            model_s.append(float(r.std()))
        rows.append(
            {
                "rmsd_A": float(np.mean(centres)),
                "md_drift_A": float(np.mean(md_d)),
                "model_drift_A": float(np.mean(model_d)),
                "md_spread_A": float(np.std(md_d)),
                "model_spread_A": float(np.mean(model_s)),
                "n": len(picks),
            }
        )
    return rows


@torch.no_grad()
def conformational_coverage(
    sampler: Sampler,
    system,
    source,
    *,
    native: Tensor,
    lag: int,
    subset: Tensor | None = None,
    folded_threshold_A: float = 3.0,
    n_steps: int = 100,
    n_replicas: int = 8,
    n_md_frames: int = 2000,
    burn_in: int = 0,
    seed: int = 0,
) -> dict:
    """Compare where a long rollout *lives* against where the simulation lives.

    Both are reduced to one coordinate -- RMSD to the native structure after
    optimal superposition -- and summarized as a distribution. For a reversible
    folder this separates the folded and unfolded basins, so the comparison asks
    a real question: does the emulator occupy the same landscape, or has it
    wandered somewhere the physics never goes?

    The overlap reported is the fraction of rollout frames falling inside MD's
    own 1st-99th percentile band. It is a coarse test -- matching a 1-D marginal
    is necessary, not sufficient -- but a model that melts fails it outright,
    and one that freezes fails it from the other side.

    ``burn_in`` discards that many leading steps of the rollout. **Set it.** A
    rollout started from an MD frame is not in the model's own stationary
    distribution, and the approach to it can take tens of steps; averaging over
    the transient and comparing that against an equilibrium ensemble measures
    the startup, not the fixed point. The trace returned as ``rmsd_trace`` shows
    how long the transient lasts, so the choice can be checked rather than
    guessed.

    ``subset`` restricts the RMSD to a subset of atoms (C-alpha, typically) and
    ``native`` is then given in that layout. Prefer this whenever the reference
    comes from an experimental structure rather than from the simulation:
    matching C-alpha by residue is unambiguous, whereas a full heavy-atom
    comparison silently assumes the deposited file orders atoms within a residue
    exactly as the force field does.
    """
    device = sampler.device
    native = native.to(device)
    if subset is not None:
        subset = subset.to(device)
        weights = torch.ones(1, subset.numel(), device=device)
    else:
        weights = system.ref_mask.to(torch.float32)

    def _rmsd_to_native(frames: Tensor) -> Tensor:
        if subset is not None:
            frames = frames[:, subset]
        ref = native.expand(frames.shape[0], -1, -1)
        w = weights.expand(frames.shape[0], -1)
        return rmsd(rigid_align(frames, ref, w), ref, w)

    # where MD lives
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(source.num_frames, size=min(n_md_frames, source.num_frames), replace=False))
    md_rmsd = []
    for chunk in np.array_split(idx, max(1, len(idx) // 200)):
        frames = torch.from_numpy(np.array(source.coords[chunk], dtype=np.float32)).float().to(device)
        md_rmsd.append(_rmsd_to_native(frames).cpu())
    md_rmsd = torch.cat(md_rmsd).numpy()

    # where the model goes
    start = lag
    history = (
        torch.from_numpy(np.array(source.coords[np.array([start - lag, start])], dtype=np.float32))
        .to(device)
        .unsqueeze(0)
    )
    many = system.expand(n_replicas)
    hist = history.expand(n_replicas, *history.shape[1:]).contiguous()
    result = rollout(
        sampler.flow,
        many,
        hist,
        n_steps=n_steps,
        lag_ps=lag * source.frame_interval_ps,
        temperature_k=source.temperature_k if sampler.cfg.temperature_conditioning else None,
        steps=sampler.ode_steps,
        sampler=sampler.sampler,
        space=sampler.space,
        schedule=sampler.schedule,
        guidance_spec=sampler.guidance_spec,
        generator=torch.Generator(device=device).manual_seed(seed),
    )
    kept = result.frames[:, burn_in:]
    flat = kept.reshape(-1, *kept.shape[2:])
    model_rmsd = _rmsd_to_native(flat).cpu().numpy()
    trace = [float(_rmsd_to_native(result.frames[:, i]).mean()) for i in range(result.frames.shape[1])]

    lo, hi = np.percentile(md_rmsd, [1, 99])
    return {
        "md_rmsd_mean_A": float(md_rmsd.mean()),
        "md_rmsd_std_A": float(md_rmsd.std()),
        "md_rmsd_p1_A": float(lo),
        "md_rmsd_p99_A": float(hi),
        "model_rmsd_mean_A": float(model_rmsd.mean()),
        "model_rmsd_std_A": float(model_rmsd.std()),
        "model_rmsd_max_A": float(model_rmsd.max()),
        "overlap_fraction": float(((model_rmsd >= lo) & (model_rmsd <= hi)).mean()),
        "folded_threshold_A": folded_threshold_A,
        "burn_in": burn_in,
        "rmsd_trace": trace,
        "md_folded_fraction": float((md_rmsd < folded_threshold_A).mean()),
        "model_folded_fraction": float((model_rmsd < folded_threshold_A).mean()),
        # both RMSD populations, so a caller covering several slices can take
        # the p1-p99 band from all of MD at once. The band is a percentile of
        # the reference ensemble, and a slice that never folds has a band that
        # describes that slice rather than the landscape.
        "md_rmsd_A": md_rmsd.tolist(),
        "model_rmsd_A": model_rmsd.tolist(),
    }


@torch.no_grad()
def rollout_stability(sampler: Sampler, system, source, *, lag: int, n_steps: int = 50, n_replicas: int = 4) -> dict:
    """Feed the model its own output and watch for the wheels coming off.

    Reports bond deviation and RMSD from the starting structure at the first and
    last step. MD's own RMSD at the same total elapsed time is the reference: a
    rollout that stays far below it has frozen, one that runs far above it has
    melted, and both look identical in a single-step metric.
    """
    if system.bonds is None:
        infer_bonds(system)
    cfg = sampler.cfg
    device = sampler.device
    flat_mask = system.ref_mask[0].bool()
    mask_f = system.ref_mask.to(torch.float32)

    start = lag
    idx = np.array([start - lag, start])
    history = torch.from_numpy(np.array(source.coords[idx], dtype=np.float32)).to(device).unsqueeze(0)
    many = system.expand(n_replicas)
    hist = history.expand(n_replicas, *history.shape[1:]).contiguous()

    result = rollout(
        sampler.flow,
        many,
        hist,
        n_steps=n_steps,
        lag_ps=lag * source.frame_interval_ps,
        temperature_k=source.temperature_k if cfg.temperature_conditioning else None,
        steps=sampler.ode_steps,
        sampler=sampler.sampler,
        space=sampler.space,
        schedule=sampler.schedule,
        guidance_spec=sampler.guidance_spec,
        generator=torch.Generator(device=device).manual_seed(0),
    )
    frames = result.frames
    origin = hist[:, -1]

    def _rmsd_from_start(step: int) -> float:
        aligned = rigid_align(frames[:, step], origin, mask_f)
        return float(rmsd(aligned, origin, mask_f).mean())

    # MD's own RMSD over the same elapsed time, as the yardstick
    elapsed = min(n_steps * lag, source.num_frames - start - 1)
    md_end = torch.from_numpy(np.array(source.coords[start + elapsed], dtype=np.float32)).to(device).unsqueeze(0)
    md_rmsd = float(
        rmsd(
            rigid_align(md_end, history[:, -1], system.ref_mask.to(torch.float32)),
            history[:, -1],
            system.ref_mask.to(torch.float32),
        ).mean()
    )

    return {
        "rollout_steps": n_steps,
        "rollout_ns": n_steps * lag,
        "bond_rms_first_A": float(result.bond_drift[:, 0].mean()),
        "bond_rms_last_A": float(result.bond_drift[:, -1].mean()),
        "rmsd_first_A": _rmsd_from_start(0),
        "rmsd_last_A": _rmsd_from_start(n_steps - 1),
        "md_rmsd_over_same_time_A": md_rmsd,
        "finite": bool(torch.isfinite(frames).all()),
        "n_real_atoms": int(flat_mask.sum()),
    }


@torch.no_grad()
def semigroup_consistency(
    sampler: Sampler,
    system,
    source,
    *,
    lag: int,
    n_starts: int = 24,
    n_md_starts: int = 512,
    seed: int = 0,
    bins: int = 30,
) -> dict:
    """Does one step of ``2a`` match two steps of ``a``? The operator property.

    ``G_{2a} = G_a . G_a`` is what makes this a semigroup rather than a
    collection of unrelated conditional models, and it is the one claimed
    operator property that nothing else here measures. The training loss has a
    :class:`~md_operator.training.loss.SemigroupPenalty`, but it defaults to
    zero weight and compares second moments only.

    Three comparisons are returned, because together they say *where* a failure
    lives -- which a single number cannot:

    ===========================  =======================================
    ``direct_vs_md``             is the long-lag kernel itself calibrated?
    ``composed_vs_md``           does chaining short steps land correctly?
    ``direct_vs_composed``       the semigroup gap proper
    ===========================  =======================================

    Read them together:

    * direct agrees with MD, composed does not -> composition accumulates
      error, which is a rollout problem and not a kernel problem.
    * composed agrees, direct does not -> the long-lag kernel is
      miscalibrated; prefer chaining short steps at inference.
    * ``direct_vs_composed`` inside its noise floor -> the semigroup holds as
      well as this much sampling can tell, whatever the two say against MD.

    Each comparison carries the divergence MD shows *against itself*, so
    "different" always means different relative to the resolution of the
    experiment. See :func:`md_operator.thermodynamics.distribution_discrepancy`.

    **The two statistics differ in power, and the weaker one is the obvious
    one.** A Jensen-Shannon divergence over pooled displacement magnitudes has
    to compete with how much that magnitude varies between start points, which
    on these systems is much larger than the effect being looked for: a 10%
    shift in the mean sits well inside that noise floor. ``composed_over_direct``
    and its bootstrap interval are paired over the same starts and are sharper
    by a wide margin. ``verdict`` therefore weighs the second moment first, and
    ``second_moment_consistent`` is the field to read if only one is wanted.

    A note on the conditioning, which is not a confound but a choice. With
    ``history_spacing="lag"`` the two branches see history at different
    spacings -- ``[t-2a, t]`` for the direct step and ``[t-a, t]`` for the
    composed one. That is deliberate: it is how each branch is actually used,
    so this measures the operator as deployed rather than an idealization of
    it.
    """
    from .rollout import rollout
    from .thermodynamics import distribution_discrepancy

    cfg = sampler.cfg
    if cfg.target != "displacement":
        raise ValueError(
            f"semigroup_consistency reads displacements off the target and config.target is {cfg.target!r}; "
            "it is only meaningful for the displacement parameterization"
        )
    short = int(lag)
    if short < 1:
        raise ValueError(f"lag must be at least 1 frame, got {lag}")
    long = 2 * short
    dt = float(source.frame_interval_ps)
    flat_mask = system.ref_mask[0].bool()
    temp = source.temperature_k

    def _rms(disp: Tensor) -> np.ndarray:
        """``[n, A, 3]`` -> ``[n]`` RMS displacement over real atoms, in Angstrom."""
        return torch.sqrt((disp[:, flat_mask] ** 2).sum(-1).mean(-1)).cpu().numpy()

    starts = _starts(source.num_frames, long, n_starts)
    if not starts:
        raise ValueError(f"no usable starts for lag {long} in a {source.num_frames}-frame source")

    def one(start: int) -> tuple[np.ndarray, np.ndarray]:
        h_long, _ = _md_reference(source, system, cfg, start, long, sampler.device)
        drawn = sampler.draw(system, h_long, long * dt, temp, seed=seed + start)
        direct = _rms(drawn - h_long[:, -1])

        # two chained steps of `short`, each sample carrying its own chain
        h_short, _ = _md_reference(source, system, cfg, start, short, sampler.device)
        many = system.expand(sampler.n_samples)
        hist = h_short.expand(sampler.n_samples, *h_short.shape[1:]).contiguous()
        result = rollout(
            sampler.flow,
            many,
            hist,
            n_steps=2,
            lag_ps=short * dt,
            temperature_k=temp if cfg.temperature_conditioning else None,
            config=cfg,
            guidance_spec=sampler.guidance_spec,
            steps=sampler.ode_steps,
            sampler=sampler.sampler,
            space=sampler.space,
            schedule=sampler.schedule,
            generator=torch.Generator(device=sampler.device).manual_seed(seed + start + 1),
        )
        return direct, _rms(result.frames[:, -1] - hist[:, -1])

    rows = parallel.map_ordered(one, starts)
    direct = np.concatenate([r[0] for r in rows])
    composed = np.concatenate([r[1] for r in rows])

    # MD's own displacement over the same 2a; cheap, so take far more starts
    md_vals = []
    for start in _starts(source.num_frames, long, n_md_starts):
        _, y_true = _md_reference(source, system, cfg, start, long, sampler.device)
        md_vals.append(_rms(y_true)[0])
    md = np.asarray(md_vals)

    def _cmp(ref, test, label):
        out = distribution_discrepancy(ref, test, bins=bins, label=label, temperature=temp)
        return {
            "label": label,
            "js": out["js_model_vs_md"],
            "noise_floor": out["js_md_self_max"],
            "excess_over_noise": out["excess_over_noise"],
            "significant": out["significant"],
            "ref_mean_A": out["md_mean"],
            "test_mean_A": out["model_mean"],
        }

    d_md = _cmp(md, direct, "direct vs MD")
    c_md = _cmp(md, composed, "composed vs MD")
    d_c = _cmp(direct, composed, "direct vs composed")

    rng = np.random.default_rng(seed)
    b = 20000
    ratio = (
        composed[rng.integers(0, composed.size, (b, composed.size))].mean(1)
        / direct[rng.integers(0, direct.size, (b, direct.size))].mean(1)
    )
    lo, hi = (float(v) for v in np.percentile(ratio, [2.5, 97.5]))

    # Two statistics, and they have very different power. The JS divergence on
    # pooled displacement magnitudes is swamped by across-start variation -- its
    # noise floor is wide, so a 10% shift in the mean passes it comfortably. The
    # bootstrapped second-moment ratio is paired over the same starts and is far
    # sharper. A verdict that consulted only the first would read "holds" while
    # the second rejected equality, so both are weighed here, sharper first.
    second_moment_ok = bool(lo <= 1.0 <= hi)
    if not second_moment_ok:
        direction = "further" if ratio.mean() > 1.0 else "less far"
        pct = abs(ratio.mean() - 1.0) * 100.0
        verdict = (
            f"semigroup violated: two short steps move {pct:.0f}% {direction} than one long step "
            f"(95% CI [{lo:.3f}, {hi:.3f}] excludes 1)"
        )
        if d_md["significant"] and not c_md["significant"]:
            verdict += "; composed is the one that matches MD, so prefer chaining short steps"
        elif c_md["significant"] and not d_md["significant"]:
            verdict += "; direct is the one that matches MD, so composition is what drifts"
    elif d_c["significant"]:
        verdict = "semigroup violated: the displacement distributions differ beyond their noise floor"
    else:
        verdict = (
            "semigroup holds: second moments agree and the distributions are inside their noise floor "
            "(note the distribution test is the weaker of the two)"
        )

    return {
        "lag_short_ns": short * dt / 1000.0,
        "lag_long_ns": long * dt / 1000.0,
        "n_starts": len(starts),
        "n_samples": sampler.n_samples,
        "md_mean_A": float(md.mean()),
        "direct_mean_A": float(direct.mean()),
        "composed_mean_A": float(composed.mean()),
        "composed_over_direct": float(composed.mean() / max(direct.mean(), 1e-9)),
        "composed_over_direct_ci": (lo, hi),
        "second_moment_consistent": second_moment_ok,
        "direct_vs_md": d_md,
        "composed_vs_md": c_md,
        "direct_vs_composed": d_c,
        "verdict": verdict,
        # the raw per-sample displacements, so a caller scoring several
        # disjoint slices of one trajectory can pool them rather than average
        # ratios that each carry their own slice's ensemble
        "direct_values_A": direct,
        "composed_values_A": composed,
        "md_values_A": md,
    }
