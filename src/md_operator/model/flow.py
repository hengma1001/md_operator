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
    "FlowOperator",
    "karras_sigmas",
    "sample_flow_time",
    "sigma_to_t",
    "t_to_sigma",
    "velocity_from_y0",
    "y0_from_velocity",
]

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
    """
    if time_dist == "uniform":
        t = torch.rand(batch, device=device, generator=generator)
    elif time_dist == "logitnormal":
        log_sigma = math.log(sigma_data) + p_mean + p_std * torch.randn(batch, device=device, generator=generator)
        t = torch.sigmoid(log_sigma)
    else:
        raise ValueError(f"unknown time_dist {time_dist!r} (expected 'logitnormal' or 'uniform')")
    t = t.clamp(min=t_min, max=1.0 - t_min).to(torch.float32)
    return t, t_to_sigma(t)


def velocity_from_y0(y_t: Tensor, y0_hat: Tensor, t: Tensor) -> Tensor:
    """``v_hat = (y_t - y0_hat)/t``."""
    return (y_t - y0_hat) / t.reshape(-1, *([1] * (y_t.dim() - 1)))


def y0_from_velocity(y_t: Tensor, v: Tensor, t: Tensor) -> Tensor:
    """``y0_hat = y_t - t*v_hat``."""
    return y_t - t.reshape(-1, *([1] * (y_t.dim() - 1))) * v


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

    def velocity(self, y_t: Tensor, t: Tensor, **cond) -> Tensor:
        """Flow velocity ``v_hat(y_t, t)``."""
        t = t.to(torch.float32).reshape(-1)
        return velocity_from_y0(y_t, self.predict_y0(y_t, t, **cond), t)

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
        """
        if sampler not in ("euler", "heun"):
            raise ValueError(f"unknown sampler {sampler!r} (expected 'euler' or 'heun')")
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
