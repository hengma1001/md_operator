"""Training objective: conditional flow matching on the step target.

The core term is a weighted ``y0`` regression under noise, which is flow matching
in disguise: with ``y_t = (1-t)y0 + t*eps`` the velocity residual is
``(y0_hat - y0)/t``, so velocity matching *is* ``y0`` matching at weight
``1/t^2``. Writing it as a ``y0`` loss keeps the EDM preconditioning of the
network intact and makes the weighting an explicit, swappable choice instead of
an accident of parameterization.

Two optional terms sit on top:

* a **bonded-geometry** penalty on the predicted structure. Flow matching is a
  distributional objective and is perfectly content to place a little mass on
  stretched bonds; in a single-shot sample that is invisible, but a rollout
  visits its own tail thousands of times and stretched bonds are where it starts
  to come apart. This term is cheap insurance, not a force field.
* a **semigroup** penalty, which is the property that makes this an operator
  family rather than a collection of fixed-step models: ``G_{a+b}`` should equal
  ``G_b . G_a``. Both sides are distributions, so the penalty matches moments
  rather than samples -- see :class:`SemigroupPenalty` for what that buys and
  what it does not.
"""

from __future__ import annotations

import contextlib

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from ..config import MDOperatorConfig
from ..frames import decode_target, encode_window
from ..model.flow import FlowOperator, sample_flow_time, sigma_to_t
from ..system import SystemConditioning

__all__ = ["LossConfig", "OperatorFlowLoss", "SemigroupPenalty", "steric_clash_error"]

WEIGHTINGS = ("edm", "min_snr", "velocity", "uniform")


@dataclass
class LossConfig:
    """Knobs of the training objective (not of the model)."""

    #: How each noise level is weighted. Writing Karras' EDM weight as
    #: ``(1 + SNR)/sigma_d^2`` with ``SNR = sigma_d^2/sigma^2`` shows that
    #: it **diverges as sigma goes to zero**. It equalizes error in the
    #: network's raw output, which is not the same as equalizing how much the
    #: task depends on the conditioning.
    #:
    #: The hypothesis that followed: conditioning (lag, temperature) is only
    #: load-bearing at high noise, where the noisy input does not already
    #: reveal the answer, so EDM should starve it. Two runs seemed to confirm
    #: it, with lag responses of 9% and -2%. **Both ran on the autocast-frozen
    #: trainer, and the controlled test refutes the hypothesis.** In the
    #: seed-paired A/B from random initialization (docs/flow_ab_protocol.md,
    #: BBA, 3 seeds, 40k steps):
    #:
    #: ==========  =============  ========  =================  ===============
    #: weighting   lag response   bond RMS  closest contact    error, 0.05 sd
    #: ==========  =============  ========  =================  ===============
    #: edm         83%            0.231 A   1.01 A             0.307 A
    #: min_snr     84% (+1.2)     0.325 A   0.85 A             0.363 A
    #: velocity    82% (-1.0)     0.376 A   0.76 A             0.364 A
    #: ==========  =============  ========  =================  ===============
    #:
    #: Moving weight to high noise works as designed: high-noise error falls
    #: (by under 0.5%) and low-noise error rises (by ~18%). But high noise was
    #: not the bottleneck, and low-noise accuracy is what sets the geometry at
    #: the end of the solve.
    #:
    #: * ``"edm"`` -- Karras. The default, and the best measured here.
    #: * ``"min_snr"`` -- ``(1 + min(SNR, gamma))/sigma_d^2``. Caps the low-noise
    #:   blow-up; at ``gamma = 5`` the high-noise share of the gradient goes from
    #:   0.7% to 20% (in the old ESMFold2 band). It was expected to keep
    #:   local geometry sharp; measured, it costs +41% bond RMS for +1.2
    #:   points of lag response.
    #: * ``"velocity"`` -- ``1/t^2``, literal flow matching. It weights the
    #:   *noise* end harder than EDM, not the data end -- the opposite of what
    #:   this line said until it was measured. Scoring each level by its weight
    #:   times the posterior variance a perfect denoiser is left with, the share
    #:   of the gradient sitting above ``sigma_data`` runs ``edm`` 50% <
    #:   ``min_snr`` 62% < ``velocity`` 73% < ``uniform`` 84% in the band these
    #:   configs train in (``p_mean=0``, ``p_std=1.5``, ``sigma_data=4``); the
    #:   ordering is unchanged in the old ESMFold2 band. So literal flow
    #:   matching sits on the *helpful* side of the axis described above,
    #:   between ``min_snr`` and ``uniform``.
    #: * ``"uniform"`` -- raw Angstrom error. Maximal high-noise emphasis, at the
    #:   cost of spending capacity where the target is nearly irreducible.
    weighting: str = "edm"
    #: Divide each window's squared error by the target scale expected at its
    #: lag, so every conditioning regime contributes comparably to the gradient.
    #:
    #: The motivation: the residual is squared while the target scale varies
    #: with the conditioning, so without this the fit is dominated by whichever
    #: corner moves furthest -- 45:1 across conditions on mdCATH, 11.6:1 on BBA.
    #:
    #: The counter-evidence, recorded because it matters more than the
    #: motivation: across three systems the imbalance does not track the failure
    #: it is supposed to explain. mdCATH 45:1 gives a 9% lag response, BBA
    #: 11.6:1 gives 44%, Chignolin 3.0:1 gives 8%. The *least* imbalanced system
    #: is the worst. Treat this as an experiment, not a fix.
    #:
    #: Deliberately implemented as a reweighting only. Making ``sigma_data`` a
    #: function of lag would balance the gradient too, but it would also hand
    #: the model the step magnitude analytically, and then an improved lag
    #: response would not distinguish the two effects.
    scale_normalize: bool = False
    #: Expected target scale in Angstrom at a 1 ns lag, and its power-law
    #: exponent: ``s(tau) = a * (tau / 1 ns) ** b``. Fitted offline from the
    #: trajectory (BBA 4.10 / 0.128, Chignolin 2.10 / 0.066).
    target_scale_a: float = 4.0
    target_scale_exponent: float = 0.0

    #: SNR cap for ``weighting="min_snr"``. Smaller pushes more weight to high
    #: noise: gamma = 10 gives it 14% of the gradient, 5 gives 20%, 1 gives 38%.
    min_snr_gamma: float = 5.0
    time_dist: str = "logitnormal"
    p_mean: float = -1.2
    p_std: float = 1.5
    t_min: float = 1e-3

    #: Fraction of steps that get a self-conditioning pass. The extra forward is
    #: run under ``no_grad``, so the cost is one inference, not one training step.
    self_cond_prob: float = 0.5

    #: Weight of the bonded-geometry penalty on the predicted clean structure.
    #: Note this constrains only atoms that are *supposed* to be close. It is
    #: not a substitute for ``clash_weight``; a structure can post an excellent
    #: bond RMS while non-bonded atoms sit inside one another.
    bond_weight: float = 0.0

    #: Weight of the steric-clash penalty -- a one-sided harmonic on non-bonded
    #: heavy-atom pairs closer than ``clash_distance_A``.
    #:
    #: This exists because bond geometry turned out to be the *small* part of
    #: the problem. Scored against an amber14 energy, a trained BBA model sat
    #: ~1e5 kJ/mol above real MD frames and **93% of that gap was the nonbonded
    #: term**, with the closest non-bonded pair at 1.40 A against MD's 2.63 --
    #: atoms inside each other, while bond RMS looked healthy at 0.133 A.
    clash_weight: float = 0.0
    #: Distance below which a non-bonded pair is penalized, in Angstrom.
    #: Calibrated so the penalty is *zero on real data*: with 1-2 and 1-3 pairs
    #: excluded, MD frames of BBA bottom out at 2.39 A (0.1st percentile), so
    #: 2.3 A never fires on ground truth and cannot fight the main objective.
    clash_distance_A: float = 2.3
    #: Bond-graph separation to exclude. 2 excludes 1-2 and 1-3 pairs, which are
    #: legitimately close (MD reaches 2.08 A across an angle).
    clash_exclusion_bonds: int = 2
    #: Weight of the semigroup moment-matching penalty. Off by default: it costs
    #: several extra ODE solves per batch.
    semigroup_weight: float = 0.0
    semigroup_steps: int = 4
    #: Steps to train before the semigroup penalty switches on. The gap it
    #: measures is only meaningful once the kernel is roughly right: from a
    #: barely-trained model the short Euler solve emits tens of Angstrom and the
    #: fractional gap starts near 0.7, which at any weight large enough to
    #: matter later saturates ``grad_clip`` and starves the primary objective.
    #: Measured on Chignolin at weight 2.0 from step 0: gradient norm 51 against
    #: a clip of 1.0 and RMSE 2.87 A at step 350, where the baseline was 1.80 A.
    semigroup_warmup_steps: int = 0
    #: Differentiate the *composed* branch too, rather than treating it as a
    #: fixed target under ``no_grad``. The cheap version does not work: both
    #: branches are the same network, so inflating displacements to raise the
    #: direct step raises the composed one as well, there is no fixed point, and
    #: the measured gap grows from ~45% to ~145% while being penalized. Costs
    #: roughly 3x the penalty (8 more retained forwards) but makes the gradient
    #: the actual derivative of the gap with respect to the weights.
    semigroup_differentiate_both: bool = True

    def __post_init__(self) -> None:
        if self.weighting not in WEIGHTINGS:
            raise ValueError(f"weighting must be one of {WEIGHTINGS}, got {self.weighting!r}")
        if self.target_scale_a <= 0:
            raise ValueError(f"target_scale_a must be positive, got {self.target_scale_a}")
        if self.min_snr_gamma <= 0:
            raise ValueError(f"min_snr_gamma must be positive, got {self.min_snr_gamma}")


def _clash_exclusion(system: SystemConditioning, separation: int) -> Tensor:
    """``[B, A, A]`` mask of pairs too close in the bond graph to count as a clash.

    Built per example from that example's own bonds, honouring ``bond_mask``.
    A batch of different proteins (ATLAS) has a different bond graph in every
    row; using row 0's for all of them would exclude the wrong pairs.
    """
    n = system.num_atoms
    device = system.ref_pos.device
    eye = torch.eye(n, dtype=torch.bool, device=device)
    batch = system.batch_size
    if system.bonds is None:
        return eye.expand(batch, n, n).clone()
    b = system.bonds if system.bonds.dim() == 3 else system.bonds.unsqueeze(0)
    keep = (
        system.bond_mask.bool()
        if system.bond_mask is not None
        else torch.ones(b.shape[:2], dtype=torch.bool, device=device)
    )
    if b.shape[0] != batch:
        b, keep = b.expand(batch, -1, -1), keep.expand(batch, -1)
    adj = torch.zeros(batch, n, n, dtype=torch.float32, device=device)
    rows = torch.arange(batch, device=device).unsqueeze(-1).expand_as(b[..., 0])
    w = keep.to(adj.dtype)
    adj[rows, b[..., 0], b[..., 1]] = w
    adj[rows, b[..., 1], b[..., 0]] = w
    adj = adj > 0
    reach = adj | eye
    for _ in range(max(separation - 1, 0)):
        reach = reach | (torch.bmm(reach.float(), adj.float()) > 0)
    return reach


def steric_clash_error(
    system: SystemConditioning,
    frame: Tensor,
    min_dist: float,
    excluded: Tensor,
) -> Tensor:
    """Per-example mean squared violation of a minimum non-bonded distance.

    One-sided: a pair further apart than ``min_dist`` contributes exactly zero,
    so with the threshold calibrated below MD's own floor the term vanishes on
    real structures and only pushes apart atoms that have collided.
    """
    d = torch.cdist(frame, frame)
    viol = (min_dist - d).clamp(min=0.0)
    keep = system.ref_mask.bool()
    if excluded.dim() == 2:
        excluded = excluded.unsqueeze(0)
    pair_ok = keep.unsqueeze(-1) & keep.unsqueeze(-2) & ~excluded
    viol = viol * pair_ok.to(viol.dtype)
    n_real = keep.sum(dim=-1).clamp(min=1).to(viol.dtype)
    return (viol**2).sum(dim=(-1, -2)) / (2.0 * n_real)  # /2 for double counting


def _masked_mean_sq(err: Tensor, mask: Tensor) -> Tensor:
    """Per-example mean squared error over unmasked atoms (summed over xyz)."""
    w = mask.to(err.dtype)
    per_atom = (err**2).sum(dim=-1)
    return (per_atom * w).sum(dim=-1) / (3.0 * w.sum(dim=-1).clamp(min=1e-8))


def bonded_geometry_error(system: SystemConditioning, frame: Tensor) -> Tensor | None:
    """Per-example mean squared bond-length deviation, or ``None`` if no bonds."""
    if system.bonds is None or system.bond_lengths is None:
        return None
    i, j = system.bonds[..., 0], system.bonds[..., 1]
    left = torch.gather(frame, 1, i.unsqueeze(-1).expand(-1, -1, 3))
    right = torch.gather(frame, 1, j.unsqueeze(-1).expand(-1, -1, 3))
    dist = torch.linalg.norm(left - right + 1e-8, dim=-1)
    w = (system.bond_mask if system.bond_mask is not None else torch.ones_like(dist)).to(dist.dtype)
    return (((dist - system.bond_lengths) ** 2) * w).sum(dim=-1) / w.sum(dim=-1).clamp(min=1e-8)


class OperatorFlowLoss(nn.Module):
    """The flow-matching loss for one batch of ``(history, lag, target)`` windows."""

    def __init__(self, config: MDOperatorConfig, loss_config: LossConfig | None = None) -> None:
        super().__init__()
        self.config = config
        self.loss_config = loss_config or LossConfig()
        self.semigroup = SemigroupPenalty(
            config,
            steps=self.loss_config.semigroup_steps,
            differentiate_both=self.loss_config.semigroup_differentiate_both,
        )
        #: Training step, set by the trainer. Only the semigroup warmup reads it.
        self.step = 0
        # the exclusion mask depends only on connectivity, so build it once per
        # distinct bond tensor rather than once per step
        self._clash_cache: dict = {}

    def noise_weight(self, sigma: Tensor, t: Tensor) -> Tensor:
        """Per-example loss weight for this noise level, per ``LossConfig.weighting``."""
        sd = self.config.sigma_data
        if self.loss_config.weighting == "edm":
            return (sigma**2 + sd**2) / (sigma * sd) ** 2
        if self.loss_config.weighting == "min_snr":
            snr = (sd / sigma) ** 2
            return (1.0 + snr.clamp(max=self.loss_config.min_snr_gamma)) / sd**2
        if self.loss_config.weighting == "velocity":
            return 1.0 / t**2
        return torch.ones_like(sigma)

    def forward(
        self,
        model,
        batch: dict,
        generator: torch.Generator | None = None,
        sigma: float | None = None,
    ) -> tuple[Tensor, dict]:
        """Return ``(loss, metrics)`` for one collated batch of windows.

        Pass ``generator`` to make the noise draw reproducible -- validation must,
        or successive evaluations of the same weights differ by a few percent,
        which is the same order as the effects being compared.

        Pass ``sigma`` (Angstrom) to evaluate every window at that one noise
        level instead of drawing from the training band. ``target_rmse_A`` is
        then the unweighted error at that level, which is the only loss-side
        number that compares across weightings: ``loss_flow`` is scaled by the
        run's own weighting, so two runs differing only in ``weighting`` report
        incommensurable losses on identical predictions.
        """
        cfg = self.config
        lc = self.loss_config
        system: SystemConditioning = batch["system"]
        history: Tensor = batch["history"]
        target: Tensor = batch["target"]
        mask = system.ref_mask.bool()
        device = history.device
        b = history.shape[0]

        state, y, transform = encode_window(history, target, mask, cfg, system.reference_xyz)

        if sigma is not None:
            sigma = torch.full((b,), float(sigma), device=device, dtype=torch.float32)
            t = sigma_to_t(sigma)
        else:
            t, sigma = sample_flow_time(
                b,
                device=device,
                time_dist=lc.time_dist,
                p_mean=lc.p_mean,
                p_std=lc.p_std,
                sigma_data=cfg.sigma_data,
                t_min=lc.t_min,
                generator=generator,
            )
        eps = torch.randn(y.shape, device=device, dtype=y.dtype, generator=generator)
        eps = eps * mask.unsqueeze(-1).to(eps.dtype)
        y_noisy = y + sigma[:, None, None] * eps

        cond = dict(
            system=system,
            state=state,
            lag_ps=batch["lag_ps"],
            temperature_k=batch.get("temperature_k") if cfg.temperature_conditioning else None,
            flow_t=t,
        )

        self_cond = None
        if cfg.self_conditioning and lc.self_cond_prob > 0:
            take = torch.rand(b, device=device, generator=generator) < lc.self_cond_prob
            if bool(take.any()):
                with torch.no_grad():
                    guess = model(y_noisy, sigma, self_cond=None, **cond).detach()
                self_cond = guess * take[:, None, None].to(guess.dtype)

        y_hat = model(y_noisy, sigma, self_cond=self_cond, **cond)

        err = _masked_mean_sq(y_hat - y, mask)
        weight = self.noise_weight(sigma, t)
        if lc.scale_normalize:
            lag_ns = (batch["lag_ps"].to(err.dtype) / 1000.0).clamp(min=1e-6)
            scale = lc.target_scale_a * lag_ns**lc.target_scale_exponent
            weight = weight / scale**2
        loss = (weight * err).mean()

        metrics = {
            "loss_flow": float(loss.detach()),
            "target_rmse_A": float(torch.sqrt(err.detach().mean() * 3.0)),
            "sigma_median": float(sigma.median()),
            "target_scale_A": float(torch.sqrt(_masked_mean_sq(y, mask).mean() * 3.0)),
        }

        if lc.bond_weight > 0 or lc.clash_weight > 0:
            frame_hat = decode_target(y_hat, history, transform, mask, cfg)

            if lc.bond_weight > 0:
                bond_err = bonded_geometry_error(system, frame_hat)
                if bond_err is not None:
                    bond_loss = bond_err.mean()
                    loss = loss + lc.bond_weight * bond_loss
                    metrics["loss_bond"] = float(bond_loss.detach())

            if lc.clash_weight > 0 and system.bonds is not None:
                key = (system.bonds.data_ptr(), system.num_atoms)
                excluded = self._clash_cache.get(key)
                if excluded is None:
                    excluded = _clash_exclusion(system, lc.clash_exclusion_bonds)
                    self._clash_cache = {key: excluded}  # only the current system is useful
                clash_loss = steric_clash_error(system, frame_hat, lc.clash_distance_A, excluded).mean()
                loss = loss + lc.clash_weight * clash_loss
                metrics["loss_clash"] = float(clash_loss.detach())

        if lc.semigroup_weight > 0 and self.step >= lc.semigroup_warmup_steps:
            sg = self.semigroup(model, batch)
            loss = loss + lc.semigroup_weight * sg
            metrics["loss_semigroup"] = float(sg.detach())

        metrics["loss"] = float(loss.detach())
        return loss, metrics


class SemigroupPenalty(nn.Module):
    """Penalize the gap between ``G_{2a}`` and ``G_a . G_a``, in distribution.

    The exact statement -- that the two *distributions* agree -- is not something
    a per-sample L2 can express, because the two branches draw independent noise
    and their samples are not paired. What is compared instead is the second
    moment of the displacement: the mean-square step of the direct operator
    against that of the composed one. That is a genuine necessary condition of
    the semigroup property, it is cheap, and it directly targets the failure mode
    that matters in practice -- a model whose single long step is systematically
    less mobile than two short ones, which is what makes rollouts freeze.

    It is *not* sufficient: matching second moments does not match distributions.
    Treat this as a regularizer, not a proof.

    The gap is returned as a squared *fraction* (see :meth:`relative_gap`), so
    the weight is interpretable: a 10% violation costs 0.01 before weighting,
    against a main objective of order 0.25. Weights of order 1 are therefore
    the useful range, not the 0.01-0.05 that an Angstrom^4 version needed.
    :func:`md_operator.evaluation.semigroup_consistency` measures the same
    quantity on a trained model, and on both trained systems it reads 6-13%.
    """

    def __init__(self, config: MDOperatorConfig, steps: int = 4, differentiate_both: bool = True) -> None:
        super().__init__()
        self.config = config
        self.steps = steps
        self.differentiate_both = differentiate_both

    def _euler_sample(self, flow: FlowOperator, system, state, lag_ps, temperature_k, grad: bool) -> Tensor:
        """A short deterministic ODE solve, optionally differentiable."""
        from ..model.flow import karras_sigmas

        sd = self.config.sigma_data
        device = state.device
        b = state.shape[0]
        sigmas = karras_sigmas(self.steps, 16.0 * sd, 1e-3 * sd, device=device)
        mask = system.ref_mask.to(torch.float32).unsqueeze(-1)
        y = float(sigmas[0]) * torch.randn(b, system.num_atoms, 3, device=device) * mask

        with torch.set_grad_enabled(grad):
            cache: dict = {}
            for i in range(self.steps):
                sig = torch.full((b,), float(sigmas[i]), device=device)
                y0 = flow.module(
                    y,
                    sig,
                    system=system,
                    state=state,
                    lag_ps=lag_ps,
                    temperature_k=temperature_k,
                    flow_t=sigma_to_t(sig),
                    cache=cache,
                )
                y = y + (float(sigmas[i + 1]) - float(sigmas[i])) * (y - y0) / float(sigmas[i])
        return y * mask

    @staticmethod
    def relative_gap(rms_direct: Tensor, rms_composed: Tensor, eps: float = 1e-3) -> Tensor:
        """Squared *fractional* gap between the two branches' RMS displacements.

        Dimensionless on purpose. An earlier version returned
        ``(msd_direct - msd_composed)**2``, which is in Angstrom^4 and therefore
        unbounded: early in training the 4-step Euler solve emits ~40 A
        displacements, the penalty reaches ~2e6, and at any weight that matters
        later it saturates ``grad_clip`` immediately and the main objective
        stops contributing. Measured: loss 37,855 and gradient norm 324,382 at
        step 50 against a clip of 1.0.

        As a fraction, a 10% gap is 0.01 whatever the absolute scale, so the
        weight means the same thing at every lag and in every training regime.
        """
        return (((rms_direct - rms_composed) / rms_composed.clamp(min=eps)) ** 2).mean()

    def forward(self, model, batch: dict) -> Tensor:
        """Squared fractional gap between the direct and composed step sizes."""
        cfg = self.config
        system: SystemConditioning = batch["system"]
        history: Tensor = batch["history"]
        mask = system.ref_mask.bool()
        lag = batch["lag_ps"]
        temp = batch.get("temperature_k") if cfg.temperature_conditioning else None
        flow = FlowOperator(model, sigma_data=cfg.sigma_data)

        state, _, transform = encode_window(history, None, mask, cfg, system.reference_xyz)
        direct = self._euler_sample(flow, system, state, lag, temp, grad=True)

        # Composed path: two half-lag steps. Whether it carries gradient is the
        # whole question -- see LossConfig.semigroup_differentiate_both. Holding
        # it fixed is cheaper and is what the original version did, but both
        # branches share weights, so a fixed target is a target that moves the
        # moment the weights update.
        half = lag * 0.5
        grad = self.differentiate_both
        with contextlib.nullcontext() if grad else torch.no_grad():
            mid_state, _, mid_transform = encode_window(history, None, mask, cfg, system.reference_xyz)
            y_mid = self._euler_sample(flow, system, mid_state, half, temp, grad=grad)
            x_mid = decode_target(y_mid, history, mid_transform, mask, cfg)
            hist2 = torch.cat([history[:, 1:], x_mid.unsqueeze(1)], dim=1)
            state2, _, transform2 = encode_window(hist2, None, mask, cfg, system.reference_xyz)
            y_end = self._euler_sample(flow, system, state2, half, temp, grad=grad)
            x_end = decode_target(y_end, hist2, transform2, mask, cfg)
            composed = x_end - history[:, -1]

        direct_disp = decode_target(direct, history, transform, mask, cfg) - history[:, -1]
        w = mask.to(direct.dtype)
        msd_direct = ((direct_disp**2).sum(-1) * w).sum(-1) / w.sum(-1).clamp(min=1e-8)
        msd_composed = ((composed**2).sum(-1) * w).sum(-1) / w.sum(-1).clamp(min=1e-8)
        return self.relative_gap(msd_direct.clamp(min=0).sqrt(), msd_composed.clamp(min=0).sqrt())
