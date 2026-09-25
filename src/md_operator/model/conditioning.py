"""Building the conditioning representations ``s`` (per token) and ``z`` (per pair).

``s`` and ``z`` are where everything that is *not* a coordinate enters the
network: sequence identity, pair geometry priors, the diffusion noise level, and
-- new here -- the lag time and the thermostat temperature. The pretrained
ESMFold2 path is preserved name-for-name so its weights load; the dynamics knobs
are bolted on as additional zero-initialized terms in the same sum.

``z`` does not depend on the noise level, the flow time or the lag, so inside a
sampling ODE it is computed once and cached -- which matters, because it is the
only ``O(L^2 c_z)`` tensor in the model.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from ..config import MDOperatorConfig
from .blocks import LAYER_NORM_EPS, FourierEmbedding, ScalarConditioner, TransitionLayer

__all__ = ["OperatorConditioning", "TopologyEncoder"]


class TopologyEncoder(nn.Module):
    """Synthesize token conditioning from residue identity when no trunk cache exists.

    This is a deliberate fallback, not a trunk replacement. ESMFold2's trunk is a
    pairformer over an evolutionary profile; what is reconstructed here is residue
    type, chain layout and sequence separation -- enough to specify *which*
    molecule is being propagated, which is most of what a single-system MD
    emulator needs, and far short of what a fold-from-sequence model needs.

    Prefer :meth:`SystemConditioning.from_esmfold2_cache` when the cache exists.
    """

    def __init__(self, config: MDOperatorConfig) -> None:
        super().__init__()
        cfg = config
        self.max_offset = cfg.relpos_max_offset
        # clipped relative index bins, plus one bin for "different chain"
        self.n_relpos_bins = 2 * cfg.relpos_max_offset + 2

        self.restype_embedding = nn.Embedding(cfg.num_restypes, cfg.c_s_inputs)
        self.relpos_proj = nn.Linear(self.n_relpos_bins + 2, cfg.c_z, bias=False)
        self.z_left = nn.Linear(cfg.c_s_inputs, cfg.c_z, bias=False)
        self.z_right = nn.Linear(cfg.c_s_inputs, cfg.c_z, bias=False)

    def single(self, restype: Tensor) -> Tensor:
        """``[B, L]`` residue ids -> ``[B, L, c_s_inputs]``."""
        return self.restype_embedding(restype)

    def pair(self, residue_index: Tensor, asym_id: Tensor, entity_id: Tensor | None) -> Tensor:
        """AF3-style relative position encoding -> ``[B, L, L, c_z]``."""
        offset = residue_index.unsqueeze(-1) - residue_index.unsqueeze(-2)
        same_chain = asym_id.unsqueeze(-1) == asym_id.unsqueeze(-2)
        clipped = offset.clamp(-self.max_offset, self.max_offset) + self.max_offset
        # last bin is the catch-all for cross-chain pairs, whose offset is meaningless
        bin_idx = torch.where(same_chain, clipped, torch.full_like(clipped, self.n_relpos_bins - 1))
        feats = torch.nn.functional.one_hot(bin_idx, self.n_relpos_bins).to(torch.float32)

        if entity_id is None:
            same_entity = same_chain
        else:
            same_entity = entity_id.unsqueeze(-1) == entity_id.unsqueeze(-2)
        feats = torch.cat([feats, same_chain.unsqueeze(-1).float(), same_entity.unsqueeze(-1).float()], dim=-1)
        return self.relpos_proj(feats)

    def trunk_pair(self, s_inputs: Tensor) -> Tensor:
        """A cheap stand-in for ``z_trunk``: the outer sum of two views of ``s``."""
        return self.z_left(s_inputs).unsqueeze(-2) + self.z_right(s_inputs).unsqueeze(-3)


class OperatorConditioning(nn.Module):
    """``(s, z)`` for the token transformer, given the system and the step's scalars.

    Parameter names of the ESMFold2 path (``z_input_norm``, ``z_proj``,
    ``z_transitions``, ``s_input_norm``, ``s_proj``, ``fourier``, ``noise_norm``,
    ``noise_proj``, ``s_transitions``) are exactly upstream's. The ``scalars``
    ``ModuleDict`` holds everything new.
    """

    def __init__(self, config: MDOperatorConfig) -> None:
        super().__init__()
        cfg = config
        self.config = cfg
        c_s, c_z = cfg.c_token, cfg.c_z
        self.sigma_data = float(cfg.sigma_data)

        self.z_input_norm = nn.LayerNorm(2 * c_z, eps=LAYER_NORM_EPS)
        self.z_proj = nn.Linear(2 * c_z, c_z, bias=False)
        self.z_transitions = nn.ModuleList(
            [TransitionLayer(c_z, n=cfg.transition_multiplier, eps=LAYER_NORM_EPS) for _ in range(2)]
        )

        self.s_input_norm = nn.LayerNorm(cfg.c_s_inputs, eps=LAYER_NORM_EPS)
        self.s_proj = nn.Linear(cfg.c_s_inputs, c_s, bias=False)
        self.fourier = FourierEmbedding(cfg.fourier_dim)
        self.noise_norm = nn.LayerNorm(cfg.fourier_dim, eps=LAYER_NORM_EPS)
        self.noise_proj = nn.Linear(cfg.fourier_dim, c_s, bias=False)
        self.s_transitions = nn.ModuleList(
            [TransitionLayer(c_s, n=cfg.transition_multiplier, eps=LAYER_NORM_EPS) for _ in range(2)]
        )

        scalars: dict[str, nn.Module] = {}
        if cfg.flow_time_conditioning:
            scalars["flow_time"] = ScalarConditioner(c_s, cfg.fourier_dim, zero_init=cfg.zero_init_new_heads)
        if cfg.lag_conditioning:
            scalars["lag"] = ScalarConditioner(c_s, cfg.fourier_dim, zero_init=cfg.zero_init_new_heads)
        if cfg.temperature_conditioning:
            scalars["temperature"] = ScalarConditioner(c_s, cfg.fourier_dim, zero_init=cfg.zero_init_new_heads)
        self.scalars = nn.ModuleDict(scalars)

        self.topology = TopologyEncoder(cfg) if cfg.learned_topology_conditioning else None

    # ------------------------------------------------------------------ utils --
    @staticmethod
    def _broadcast(value, batch: int, device, name: str) -> Tensor:
        t = torch.as_tensor(value, dtype=torch.float32, device=device).reshape(-1)
        if t.numel() == 1:
            return t.expand(batch)
        if t.shape[0] != batch:
            raise ValueError(f"{name}: expected {batch} values (or 1), got {t.shape[0]}")
        return t

    def lag_feature(self, lag_ps: Tensor) -> Tensor:
        """``log(tau / lag_ref)``.

        Logarithmic because lags are swept over decades and because the physics is
        roughly self-similar in ``log tau``: the displacement distribution widens
        smoothly with ``log tau`` in the diffusive regime, so a log feature makes
        interpolation between trained lags close to linear.
        """
        return torch.log(lag_ps.clamp(min=1e-8) / self.config.lag_ref_ps)

    def temperature_feature(self, temperature_k: Tensor) -> Tensor:
        return (temperature_k - self.config.temperature_ref_k) / self.config.temperature_scale_k

    # --------------------------------------------------------------- forward --
    def forward(
        self,
        sigma: Tensor,
        s_inputs: Tensor,
        z_trunk: Tensor,
        relative_position_encoding: Tensor,
        *,
        flow_t: Tensor | None = None,
        lag_ps: Tensor | None = None,
        temperature_k: Tensor | None = None,
        z_cache: dict | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Return ``(s, z)`` for the token transformer.

        ``z`` depends on nothing that changes within an ODE solve, so passing a
        ``z_cache`` dict computes it once and reuses it -- it is the only
        ``O(L^2 c_z)`` tensor in the model.
        """
        batch = s_inputs.shape[0]
        device = s_inputs.device

        if z_cache is not None and "z" in z_cache:
            z = z_cache["z"]
        else:
            z = torch.cat([z_trunk.float(), relative_position_encoding.float()], dim=-1)
            z = self.z_proj(self.z_input_norm(z))
            for block in self.z_transitions:
                z = z + block(z)
            if z_cache is not None:
                z_cache["z"] = z

        s = self.s_proj(self.s_input_norm(s_inputs.float()))

        # Pretrained EDM noise embedding. 0.25*ln(sigma/sigma_data) is upstream's
        # feature and is kept verbatim so warm-started weights see what they expect.
        sig = self._broadcast(sigma, batch, device, "sigma")
        noise_feat = 0.25 * torch.log((sig / self.sigma_data).clamp(min=1e-20))
        s = s + self.noise_proj(self.noise_norm(self.fourier(noise_feat))).unsqueeze(1)

        if "flow_time" in self.scalars:
            if flow_t is None:
                flow_t = sig / (1.0 + sig)  # sigma carries the same information
            ft = self._broadcast(flow_t, batch, device, "flow_t")
            # centred about the path midpoint so the Fourier features see zero mean
            s = s + self.scalars["flow_time"](2.0 * ft - 1.0).unsqueeze(1)

        if "lag" in self.scalars:
            if lag_ps is None:
                raise ValueError("lag_conditioning is on but no lag_ps was supplied")
            lag = self._broadcast(lag_ps, batch, device, "lag_ps")
            s = s + self.scalars["lag"](self.lag_feature(lag)).unsqueeze(1)

        if "temperature" in self.scalars:
            if temperature_k is None:
                raise ValueError("temperature_conditioning is on but no temperature_k was supplied")
            temp = self._broadcast(temperature_k, batch, device, "temperature_k")
            s = s + self.scalars["temperature"](self.temperature_feature(temp)).unsqueeze(1)

        for block in self.s_transitions:
            s = s + block(s)
        return s, z
