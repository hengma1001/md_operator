"""Conditional flow matching over the step target, and the ODE that samples it.

The propagator is an EDM ``x0``-predictor ``D(y; sigma)``. Flow matching lives on
the linear path

    ``y_s = (1 - s)*y0 + s*eps``,  ``eps ~ N(0, I)``,  ``s: 0 = data -> 1 = noise``

and wants a velocity ``v(y_s, s) = dy_s/ds = eps - y0``. The two are the same
model under a change of variables:

    ``y_s / (1 - s) = y0 + sigma*eps``   with   ``sigma = s / (1 - s)``

so ``y0_hat = D(y_s/(1-s); sigma)`` and ``v_hat = (y_s - y0_hat) / s``. That
identity is what lets a flow-matching objective train weights that were
pretrained as an EDM denoiser, and it is why the ``1/s`` factor makes velocity
matching a ``1/s^2``-weighted ``y0`` loss.

Two deliberate differences from the ESMFold2 sampler this is derived from:

* **No per-step rigid alignment, and no per-step random augmentation.** Those
  exist upstream because structure prediction generates a molecule with an
  arbitrary global pose, so the state has to be re-superposed on the running
  prediction. Here the pose is pinned: the conditioning frame fixes it, and
  :mod:`md_operator.model.geometry` has already put everything in one canonical
  frame. Re-aligning would inject exactly the pose noise the canonicalization was
  built to remove.
* **The noise scale follows the target.** ``sigma_data`` is ~1 A for displacement
  targets rather than the 16 A of a whole structure, so the sigma grid is scaled
  by it rather than hard-coded.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

from ..system import SystemConditioning

__all__ = [
    "AUTO_T_MAX_STEPS",
    "FLOW_SCHEDULES",
    "FlowOperator",
    "few_step_warning",
    "flow_time_grid",
    "karras_sigmas",
    "resolve_space",
    "sample_flow_time",
    "sigma_to_t",
    "t_to_sigma",
    "velocity_from_y0",
    "velocity_preconditioning",
    "y0_from_velocity",
]

#: Step placements available to the flow-matching solver; see :func:`flow_time_grid`.
FLOW_SCHEDULES = ("karras", "linear", "shifted")

#: ``space="auto"`` integrates in ``t`` at this many steps or fewer, in ``sigma``
#: above it. Measured on every BBA objective (docs/flow_ab_protocol.md, Stage 3)
#: and on NuG2 (architecture §6.3): ``t`` is ~50% closer to the converged sample
#: at 4 steps, the two are even at 8, and ``sigma`` is closer from 16 up.
AUTO_T_MAX_STEPS = 8


def few_step_warning(steps: int, space: str = "auto") -> str | None:
    """A warning for ensemble work below 16 ODE steps, or ``None``.

    Coarse solves are biased, and in opposite directions. With an *exact*
    Gaussian denoiser (``test_few_step_solves_are_biased_in_opposite_directions``)
    the 4-step ``t`` solve under-disperses by about 20% and the ``sigma`` solve
    over-disperses by about 70%. Over a rollout that error compounds instead of
    averaging out. On BBA at 4 steps, ``t`` folds 44% of frames and ``sigma``
    0.8%, against 22% at convergence (architecture §6.3). Single draws are fine.
    The step-size ratio behind the lag fraction is not.
    """
    if steps >= 16:
        return None
    space = resolve_space(space, steps)
    direction = "under" if space == "t" else "over"
    return (f"{steps} ODE steps: few-step solves are biased ({space}-space {direction}-disperses), and the "
            "bias compounds over a rollout and skews the lag fraction. Use >= 16 steps for ensembles.")


def resolve_space(space: str, steps: int) -> str:
    """``"auto"`` -> ``"t"`` or ``"sigma"`` by step count; anything else is checked and passed through."""
    if space == "auto":
        return "t" if steps <= AUTO_T_MAX_STEPS else "sigma"
    if space not in ("sigma", "t"):
        raise ValueError(f"unknown space {space!r} (expected 'auto', 'sigma' or 't')")
    return space

#: Log-normal noise-sampling band, in units of ``sigma_data`` (EDM/Karras).
TRAIN_NOISE_LOG_MEAN = -1.2
TRAIN_NOISE_LOG_STD = 1.5


def t_to_sigma(t: Tensor | float):
    """``sigma = t/(1-t)`` -- flow time to the EDM noise level the network takes."""
    return t / (1.0 - t)


def sigma_to_t(sigma: Tensor | float):
    """``t = sigma/(1+sigma)`` -- the inverse of :func:`t_to_sigma`."""
    return sigma / (1.0 + sigma)


def sample_flow_time(
    batch: int,
    *,
    device: torch.device | str = "cpu",
    time_dist: str = "logitnormal",
    p_mean: float = TRAIN_NOISE_LOG_MEAN,
    p_std: float = TRAIN_NOISE_LOG_STD,
    sigma_data: float = 1.0,
    t_min: float = 1e-3,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor]:
    """Draw ``(t, sigma)`` for a batch of steps, already clamped.

    ``"logitnormal"`` reproduces the EDM noise band: EDM draws
    ``sigma = sigma_data*exp(p)`` with ``p ~ N(p_mean, p_std)``, so the matching
    flow time is ``t = sigmoid(ln sigma_data + p)``. **The ``ln sigma_data`` shift
    is load-bearing** -- dropping it trains at ``1/sigma_data`` of the intended
    noise level, which for a 1 A displacement target happens to be harmless and
    for a 16 A structure target is a silent factor-of-16 bug.

    ``"uniform"`` draws ``t ~ U(0,1)``: uniform in path time, deliberately not
    EDM-matched, and a reasonable choice when training from scratch.

    ``"logitnormal_t"`` is the flow-matching convention: logit-normal in the
    *path time*, ``t = sigmoid(N(p_mean, p_std))``, with **no** ``ln sigma_data``
    shift. That shift is what makes ``"logitnormal"`` reproduce the EDM band, so
    leaving it out is the whole difference between the two: at ``sigma_data = 4``
    it moves the median training time from ``t = 0.55`` to ``t = 0.23``, i.e. off
    the noise end and towards the data end. Pair it with
    ``weighting="velocity"`` for literal conditional flow matching.
    """
    if time_dist == "uniform":
        t = torch.rand(batch, device=device, generator=generator)
    elif time_dist in ("logitnormal", "logitnormal_t"):
        shift = math.log(sigma_data) if time_dist == "logitnormal" else 0.0
        t = torch.sigmoid(shift + p_mean + p_std * torch.randn(batch, device=device, generator=generator))
    else:
        raise ValueError(
            f"unknown time_dist {time_dist!r} (expected 'logitnormal', 'logitnormal_t' or 'uniform')"
        )
    t = t.clamp(min=t_min, max=1.0 - t_min).to(torch.float32)
    return t, t_to_sigma(t)


def velocity_from_y0(y_t: Tensor, y0_hat: Tensor, t: Tensor) -> Tensor:
    """``v_hat = (y_t - y0_hat)/t``."""
    return (y_t - y0_hat) / t.reshape(-1, *([1] * (y_t.dim() - 1)))


def y0_from_velocity(y_t: Tensor, v: Tensor, t: Tensor) -> Tensor:
    """``y0_hat = y_t - t*v_hat``."""
    return y_t - t.reshape(-1, *([1] * (y_t.dim() - 1))) * v


def velocity_preconditioning(t: Tensor, sigma_data: float) -> tuple[Tensor, Tensor, Tensor]:
    """``(c_in, c_skip, c_out)`` for a *velocity* predictor on the linear path.

    Derived the way Karras derives the EDM coefficients: pick them so the
    network sees unit-variance input and is asked for a unit-variance target.
    With ``y_t = (1-t)y0 + t*eps`` and ``v = eps - y0``, writing
    ``v_hat = c_skip*y_t + c_out*F`` and minimizing ``Var[F*]`` over ``c_skip``
    gives, with ``D = t^2 + sigma_d^2 (1-t)^2``::

        c_in = 1/sqrt(D)      c_skip = (t - sigma_d^2 (1-t)) / D      c_out = sigma_d/sqrt(D)

    **This is the EDM preconditioning again, with the residual branch negated.**
    Not approximately -- identically. Substituting ``sigma = t/(1-t)`` into
    Karras' coefficients and folding in the ``y_t/(1-t)`` rescaling reproduces
    ``c_in`` exactly, reproduces the skip term applied to ``y_t`` exactly, and
    gives a ``c_out`` of equal magnitude and opposite sign. So "predict the
    velocity instead of ``x0``" is, on this path and at this preconditioning, a
    sign a network absorbs into its output weights: it is not a different model
    and it cannot train to a different optimum.

    What *is* different is worth having anyway. Reading the velocity off the
    branch costs no division, whereas recovering it as ``(y_t - y0_hat)/t``
    divides a near-cancellation by a vanishing number -- exactly what the final
    steps of a flow ODE ask for. :meth:`FlowOperator.velocity` uses this, and
    because the identity is exact it does so for checkpoints trained as EDM
    denoisers, with no retraining.
    """
    # float32 is the floor, not the rule: under autocast t can arrive as bf16,
    # where (1 - t) at t near 1 loses most of its significant digits. A float64
    # caller keeps float64.
    if t.dtype not in (torch.float32, torch.float64):
        t = t.to(torch.float32)
    sd2 = sigma_data * sigma_data
    denom = t * t + sd2 * (1.0 - t) ** 2
    c_in = torch.rsqrt(denom)
    c_skip = (t - sd2 * (1.0 - t)) / denom
    c_out = sigma_data * c_in
    return c_in, c_skip, c_out


def flow_time_grid(
    steps: int,
    *,
    t_max: float,
    t_min: float,
    schedule: str = "karras",
    rho: float = 7.0,
    shift: float = 3.0,
    device: torch.device | str = "cpu",
) -> Tensor:
    """``steps + 1`` flow times from ``t_max`` down to ``t_min``.

    * ``"karras"`` -- the EDM rho-schedule mapped through ``t = sigma/(1+sigma)``.
      The default **because it is the control**: it places the steps exactly where
      the sigma-space solver places them, so a comparison between the two isolates
      the integration variable instead of confounding it with step placement.
    * ``"linear"`` -- uniform in ``t``. The textbook rectified-flow schedule, and
      the one that shows why the sigma grid exists: uniform in ``t`` spends almost
      every step in the low-noise decade where the sample has already committed.
    * ``"shifted"`` -- uniform in ``t`` pushed towards the noise end by
      ``t' = shift*t / (1 + (shift - 1)*t)``, the usual flow-matching remedy.
    """
    if schedule not in FLOW_SCHEDULES:
        raise ValueError(f"unknown schedule {schedule!r} (expected one of {FLOW_SCHEDULES})")
    if schedule == "karras":
        sigmas = karras_sigmas(steps, t_to_sigma(t_max), t_to_sigma(t_min), rho=rho, device=device)
        return sigma_to_t(sigmas)
    if schedule == "shifted":
        # Shift a unit interval and *then* map onto [t_min, t_max]. Shifting the
        # times directly leaves the last one at shift*t_min/(1+(shift-1)t_min)
        # instead of t_min -- at shift=3 that is 3x too high, so the solve stops
        # short of the data end and returns a sample that is still noisy. It
        # shows up as a schedule whose error stops falling with more steps.
        u = torch.linspace(1.0, 0.0, steps + 1, device=device, dtype=torch.float32)
        u = shift * u / (1.0 + (shift - 1.0) * u)
        return t_min + (t_max - t_min) * u
    return torch.linspace(t_max, t_min, steps + 1, device=device, dtype=torch.float32)


def karras_sigmas(
    steps: int,
    sigma_max: float,
    sigma_min: float,
    rho: float = 7.0,
    device: torch.device | str = "cpu",
) -> Tensor:
    """The EDM rho-schedule, ``steps + 1`` levels from ``sigma_max`` to ``sigma_min``.

    Roughly geometric in sigma, which is the point: a schedule linear in flow time
    crushes the entire high-noise decade into the first step, and the high-noise
    steps are the ones that choose *which* basin the sample lands in.
    """
    i = torch.arange(steps + 1, device=device, dtype=torch.float32) / max(1, steps)
    a, b = sigma_max ** (1.0 / rho), sigma_min ** (1.0 / rho)
    return (a + i * (b - a)) ** rho


class FlowOperator:
    """Velocity view of the propagator, plus the ODE that draws a step from it.

    Not an ``nn.Module``: it owns no parameters and deliberately stays out of
    every ``state_dict``. It exists so callers think in ``(y_t, t)`` while the
    ``(1-t)`` rescaling and the EDM bookkeeping happen in exactly one place.
    """

    def __init__(self, module, *, sigma_data: float | None = None) -> None:
        self.module = module
        self.sigma_data = float(sigma_data if sigma_data is not None else module.sigma_data)

    # ----------------------------------------------------------- predictions --
    def predict_y0(self, y_t: Tensor, t: Tensor, **cond) -> Tensor:
        """``y0_hat = D(y_t/(1-t); t/(1-t))`` -- note the ``(1-t)`` rescaling."""
        t = t.to(torch.float32).reshape(-1)
        shape = (-1, *([1] * (y_t.dim() - 1)))
        # Only the *state* changes parameterization; y0 -- and therefore the
        # self-conditioning estimate of it -- is the same tensor in both.
        y_edm = y_t / (1.0 - t).reshape(*shape)
        return self.module(y_edm, t_to_sigma(t), flow_t=t, **cond)

    def velocity(self, y_t: Tensor, t: Tensor, *, direct: bool = True, **cond) -> Tensor:
        """Flow velocity ``v_hat(y_t, t)``.

        ``direct`` reads the velocity straight off the network's residual branch
        under the velocity preconditioning, which is the same function as
        ``(y_t - y0_hat)/t`` but does not divide by ``t``. The two agree to
        float32 roundoff at moderate ``t`` and come apart below ``t ~ 1e-3``,
        where the division is amplifying the cancellation in ``y_t - y0_hat``.
        Pass ``direct=False`` to get the division route, which is what the
        sigma-space sampler effectively uses.
        """
        t = t.to(torch.float32).reshape(-1)
        if not direct:
            return velocity_from_y0(y_t, self.predict_y0(y_t, t, **cond), t)
        shape = (-1, *([1] * (y_t.dim() - 1)))
        y_edm = y_t / (1.0 - t).reshape(*shape)
        return self.module(y_edm, t_to_sigma(t), flow_t=t, return_velocity=True, **cond)

    # -------------------------------------------------------------- sampling --
    @torch.no_grad()
    def sample(
        self,
        system: SystemConditioning,
        state: Tensor,
        *,
        lag_ps: Tensor | float | None = None,
        temperature_k: Tensor | float | None = None,
        steps: int = 32,
        sampler: str = "heun",
        sigma_max: float | None = None,
        sigma_min: float | None = None,
        rho: float = 7.0,
        churn: float = 0.0,
        self_conditioning: bool | None = None,
        generator: torch.Generator | None = None,
        cache: bool = True,
        guidance=None,
        return_trace: bool = False,
        space: str = "auto",
        schedule: str = "karras",
        shift: float = 3.0,
    ) -> Tensor | tuple[Tensor, list[Tensor]]:
        """Draw one step target from ``p(y | state, lag, T)`` with a probability-flow ODE.

        Parameters
        ----------
        steps:
            ODE steps. ``heun`` costs two network calls per step but converges in
            far fewer of them; 16-32 Heun steps is usually indistinguishable from
            hundreds, which matters because a rollout pays this per frame.
        churn:
            Optional Karras-style stochasticity: at each step the state is noised
            up by ``churn`` (as a fraction of the current sigma) before the
            denoise. ``0.0`` -- the default -- is the deterministic probability
            flow, whose per-step map is a function, so the emulator is
            reproducible from its seed. Nonzero churn trades that for extra
            diversity and is occasionally useful at long lags.
        guidance:
            Optional ``(y0, sigma) -> y0`` hook applied after each denoising
            step. This is where an energy correction belongs: the defects worth
            fixing live in the sample, not in the ``x0`` prediction a training
            loss can reach. See :mod:`md_operator.guidance`.
        return_trace:
            Also return the ``y0`` estimate after each step, for diagnosing how
            early the sample commits.
        space:
            Which variable the ODE is integrated in. ``"sigma"`` is the EDM
            probability flow on the Karras grid. ``"t"`` is the flow-matching
            ODE ``dy/dt = v(y_t, t)``, which steps the velocity read straight
            off the network instead of reconstructing it from a ``y0``
            prediction. ``"auto"`` -- the default -- picks ``"t"`` at
            :data:`AUTO_T_MAX_STEPS` steps or fewer and ``"sigma"`` above, the
            better of the two at each budget. Above 8 steps it is exactly
            ``"sigma"``, which is what every number recorded before it was
            produced with.

            The two solve the *same* ODE: the probability flow in sigma and the
            flow-matching ODE in t are one object under ``sigma = t/(1-t)``, and
            with ``schedule="karras"`` they even place their steps identically.
            What differs is the arithmetic -- which variable the step is taken
            in, and whether the velocity is divided out of a cancellation -- so
            any gap between them is discretization and float error, not physics.
        schedule:
            Step placement for ``space="t"``; see :func:`flow_time_grid`.
        shift:
            The ``"shifted"`` schedule's shift.
        """
        if sampler not in ("euler", "heun"):
            raise ValueError(f"unknown sampler {sampler!r} (expected 'euler' or 'heun')")
        space = resolve_space(space, steps)
        if space == "t":
            return self._sample_flow(
                system, state, lag_ps=lag_ps, temperature_k=temperature_k, steps=steps,
                sampler=sampler, sigma_max=sigma_max, sigma_min=sigma_min, rho=rho,
                schedule=schedule, shift=shift, churn=churn, self_conditioning=self_conditioning,
                generator=generator, cache=cache, guidance=guidance, return_trace=return_trace,
            )
        module = self.module
        device = system.ref_pos.device
        b, n_atoms = system.ref_pos.shape[:2]
        if state.shape[0] != b:
            raise ValueError(f"state batch {state.shape[0]} != system batch {b}; call system.expand(n) first")

        sigma_max = 16.0 * self.sigma_data if sigma_max is None else sigma_max
        sigma_min = 1e-3 * self.sigma_data if sigma_min is None else sigma_min
        sigmas = karras_sigmas(steps, sigma_max, sigma_min, rho=rho, device=device)

        use_sc = module.config.self_conditioning if self_conditioning is None else self_conditioning
        shared: dict = {} if cache else None
        cond = dict(system=system, state=state, lag_ps=lag_ps, temperature_k=temperature_k, cache=shared)
        atom_mask = system.ref_mask.to(torch.float32).unsqueeze(-1)

        y = float(sigmas[0]) * torch.randn(b, n_atoms, 3, device=device, dtype=torch.float32, generator=generator)
        y = y * atom_mask
        prev_y0: Tensor | None = None
        trace: list[Tensor] = []

        def _denoise(x: Tensor, sigma_val: float) -> Tensor:
            sig = torch.full((b,), sigma_val, device=device, dtype=torch.float32)
            y0 = module(
                x,
                sig,
                self_cond=prev_y0 if use_sc else None,
                flow_t=sigma_to_t(sig),
                **cond,
            )
            return y0 * atom_mask

        for i in range(steps):
            sigma, sigma_next = float(sigmas[i]), float(sigmas[i + 1])

            if churn > 0.0:
                sigma_up = sigma * math.sqrt(1.0 + churn**2)
                noise = torch.randn(y.shape, device=device, dtype=y.dtype, generator=generator) * atom_mask
                y = y + math.sqrt(max(sigma_up**2 - sigma**2, 0.0)) * noise
                sigma = sigma_up

            y0 = _denoise(y, sigma)
            if guidance is not None:
                y0 = guidance(y0, sigma)
            d = (y - y0) / sigma
            y_euler = y + (sigma_next - sigma) * d

            if sampler == "heun" and sigma_next > 0.0:
                prev_y0 = y0 if use_sc else None
                y0_next = _denoise(y_euler, sigma_next)
                if guidance is not None:
                    y0_next = guidance(y0_next, sigma_next)
                d_next = (y_euler - y0_next) / sigma_next
                y = y + (sigma_next - sigma) * 0.5 * (d + d_next)
                y0 = y0_next
            else:
                y = y_euler

            prev_y0 = y0 if use_sc else None
            if return_trace:
                trace.append(y0.clone())

        y = y * atom_mask
        return (y, trace) if return_trace else y

    @torch.no_grad()
    def _sample_flow(
        self,
        system: SystemConditioning,
        state: Tensor,
        *,
        lag_ps,
        temperature_k,
        steps: int,
        sampler: str,
        sigma_max: float | None,
        sigma_min: float | None,
        rho: float,
        schedule: str,
        shift: float,
        churn: float,
        self_conditioning: bool | None,
        generator,
        cache: bool,
        guidance,
        return_trace: bool,
    ) -> Tensor | tuple[Tensor, list[Tensor]]:
        """The flow-matching ODE ``dy/dt = v(y_t, t)``, integrated down in ``t``.

        Structurally the twin of the sigma-space loop above, and deliberately so:
        the only differences that matter are the stepping variable and the fact
        that ``v`` is read off the network rather than reconstructed from ``y0``.
        """
        module = self.module
        device = system.ref_pos.device
        b, n_atoms = system.ref_pos.shape[:2]
        if state.shape[0] != b:
            raise ValueError(f"state batch {state.shape[0]} != system batch {b}; call system.expand(n) first")

        sigma_max = 16.0 * self.sigma_data if sigma_max is None else sigma_max
        sigma_min = 1e-3 * self.sigma_data if sigma_min is None else sigma_min
        ts = flow_time_grid(
            steps, t_max=float(sigma_to_t(sigma_max)), t_min=float(sigma_to_t(sigma_min)),
            schedule=schedule, rho=rho, shift=shift, device=device,
        )

        use_sc = module.config.self_conditioning if self_conditioning is None else self_conditioning
        shared: dict = {} if cache else None
        cond = dict(system=system, state=state, lag_ps=lag_ps, temperature_k=temperature_k, cache=shared)
        atom_mask = system.ref_mask.to(torch.float32).unsqueeze(-1)

        # y_t at the noise end: y_t = (1-t)y0 + t*eps is t*eps there, which is the
        # sigma-space start y = sigma_max*eps rescaled by (1-t). Same draw.
        y = float(ts[0]) * torch.randn(b, n_atoms, 3, device=device, dtype=torch.float32, generator=generator)
        y = y * atom_mask
        prev_y0: Tensor | None = None
        trace: list[Tensor] = []

        def _velocity(x: Tensor, t_val: float) -> tuple[Tensor, Tensor]:
            """``(v_hat, y0_hat)`` at flow time ``t_val``."""
            t = torch.full((b,), t_val, device=device, dtype=torch.float32)
            v = module(
                x / (1.0 - t_val),
                t_to_sigma(t),
                self_cond=prev_y0 if use_sc else None,
                flow_t=t,
                return_velocity=True,
                **cond,
            )
            v = v * atom_mask
            y0 = x - t_val * v
            if guidance is not None:
                # The hook corrects y0; a y0 correction of size d demands a
                # velocity correction of d/t, which is the one place this path
                # still divides by t. It is the correction that is amplified,
                # not the prediction.
                y0_guided = guidance(y0, float(t_to_sigma(torch.tensor(t_val))))
                v = v + (y0 - y0_guided) / t_val
                y0 = y0_guided
            return v * atom_mask, y0 * atom_mask

        for i in range(steps):
            t_cur, t_next = float(ts[i]), float(ts[i + 1])

            if churn > 0.0:
                # Step back up the path to t_up while holding y0: scale by
                # (1-t_up)/(1-t) and add the variance that leaves.
                sigma_up = t_to_sigma(torch.tensor(t_cur)) * math.sqrt(1.0 + churn**2)
                t_up = float(sigma_to_t(sigma_up))
                c = (1.0 - t_up) / (1.0 - t_cur)
                extra = max(t_up**2 - (c * t_cur) ** 2, 0.0)
                noise = torch.randn(y.shape, device=device, dtype=y.dtype, generator=generator) * atom_mask
                y = c * y + math.sqrt(extra) * noise
                t_cur = t_up

            v, y0 = _velocity(y, t_cur)
            y_euler = y + (t_next - t_cur) * v

            if sampler == "heun" and t_next > 0.0:
                prev_y0 = y0 if use_sc else None
                v_next, y0 = _velocity(y_euler, t_next)
                y = y + (t_next - t_cur) * 0.5 * (v + v_next)
            else:
                y = y_euler

            prev_y0 = y0 if use_sc else None
            if return_trace:
                trace.append(y0.clone())

        # The grid stops at t_min > 0, where y is still y_t rather than y0. The
        # sigma-space loop returns y_edm = y_t/(1-t) at sigma_min, so undo the
        # same factor here and the two paths return the same convention.
        y = (y / (1.0 - float(ts[-1]))) * atom_mask
        return (y, trace) if return_trace else y
