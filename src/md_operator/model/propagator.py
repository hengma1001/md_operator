"""The neural operator itself: a conditional generative model of the MD transition density.

What is learned
---------------
Not a trajectory and not a force field, but the family of Markov propagators

    ``G_tau : p(x_t) -> p(x_{t+tau})``

represented by its transition kernel ``p(x_{t+tau} | x_{t-(K-1)h..t}, tau, T)``.
A single network covers the whole family because the lag ``tau`` enters as a
continuous conditioning scalar, exactly the way the noise level does.

Why a *distribution* and not a regression
-----------------------------------------
Molecular dynamics at any finite lag is stochastic -- thermostatted, chaotic, and
observed through a projection onto positions. The conditional mean
``E[x_{t+tau} | x_t]`` is not a physical configuration: it is a blurred average
over the basins reachable in ``tau``, and an L2-regressed emulator converges to
exactly that blur and then rolls out into it. So the step is *sampled*, from a
conditional flow-matching model (:mod:`md_operator.model.flow`) whose velocity
field is this module.

Why this is an operator and not just a network
----------------------------------------------
Three properties, all of which are testable and two of which are tested:

* **Discretization invariance in space.** Every layer is either pointwise over
  atoms or a kernel integral over them (attention with a learned pair kernel), so
  the same weights act on any atom count -- there is no fixed-size grid anywhere.
* **A continuous parameter family.** ``tau`` is an input, not a training constant,
  so one model yields the whole semigroup and can be queried at unseen lags.
* **Composition.** ``G_{tau1+tau2}`` should equal ``G_{tau2} . G_{tau1}``; the
  training loss can penalize the gap (see
  :class:`md_operator.training.loss.SemigroupPenalty`).

Relationship to ESMFold2
------------------------
The backbone is the ESMFold2 all-atom diffusion denoiser, name-for-name, so its
pretrained weights load into it (:func:`load_pretrained_denoiser`). That is worth
a great deal: the hard, slow-to-learn part of this problem is *all-atom protein
stereochemistry*, which those weights already contain. Everything dynamical is
added as zero-initialized heads, so a warm-started model begins life reproducing
the pretrained denoiser exactly and learns dynamics as a departure from it.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..config import MDOperatorConfig
from ..system import SystemConditioning
from .blocks import (
    ATOM_FEATURE_DIM,
    CHAR_VOCAB_SIZE,
    MAX_CHARS,
    XYZ_DIMS,
    DiffusionTransformer,
    PointwiseMixing,
    SpectralMixing,
    SWAAtomTransformer,
    gather_token_to_atom,
    scatter_atom_to_token,
)
from .conditioning import OperatorConditioning
from .flow import sigma_to_t, velocity_preconditioning

__all__ = ["MDPropagator", "load_pretrained_denoiser", "rekey_legacy_spectral"]


class AtomEncoder(nn.Module):
    """Embed atom features, the noisy target and the history state; pool to tokens.

    ``coords_linear`` is the pretrained 6-channel slot (noisy coordinates plus a
    self-conditioning estimate). ``state_linear`` is new: it carries the
    conditioning frames, i.e. the entire dependence on where the system *is*, and
    is zero-initialized so a warm-started model starts from the pretrained
    function and switches the dynamics on during training.
    """

    def __init__(self, config: MDOperatorConfig) -> None:
        super().__init__()
        cfg = config
        self.atom_linear = nn.Linear(ATOM_FEATURE_DIM, cfg.c_atom, bias=False)
        self.atom_norm = nn.LayerNorm(cfg.c_atom)
        self.coords_linear = nn.Linear(6, cfg.c_atom, bias=False)
        self.state_linear = nn.Linear(cfg.state_channels, cfg.c_atom, bias=False)
        if cfg.zero_init_new_heads:
            nn.init.zeros_(self.state_linear.weight)
        self.atom_transformer = SWAAtomTransformer(
            d_atom=cfg.c_atom,
            n_blocks=cfg.atom_num_blocks,
            n_heads=cfg.atom_num_heads,
            swa_window_size=cfg.swa_window_size,
            expansion_ratio=cfg.transition_multiplier,
            spatial_rope_base_frequency=cfg.spatial_rope_base_frequency,
            n_spatial_rope_pairs_per_axis=cfg.n_spatial_rope_pairs_per_axis,
            n_uid_rope_pairs=cfg.n_uid_rope_pairs,
            uid_rope_base_frequency=cfg.uid_rope_base_frequency,
        )
        self.atom_to_token_linear = nn.Linear(cfg.c_atom, cfg.c_token, bias=False)

    def forward(
        self,
        system: SystemConditioning,
        r_noisy: Tensor,
        state: Tensor,
        self_cond: Tensor,
        n_tokens: int,
        feature_cache: dict | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, tuple]:
        """Return ``(token features, atom features, atom conditioning, attention params)``.

        The last three are handed straight to the decoder as skip connections.
        ``feature_cache`` memoizes the pieces that do not depend on the noise
        level: the atom-feature embedding and the RoPE tables.
        """
        b, a = system.ref_pos.shape[:2]
        mask = system.ref_mask.bool()

        if feature_cache is not None and "c_base" in feature_cache:
            c_base = feature_cache["c_base"]
            attention_params = feature_cache["attention_params"]
        else:
            atom_feats = torch.cat(
                [
                    system.ref_pos,
                    system.ref_charge.unsqueeze(-1),
                    system.ref_mask.to(system.ref_pos.dtype).unsqueeze(-1),
                    system.ref_element.to(system.ref_pos.dtype),
                    system.ref_atom_name_chars.to(system.ref_pos.dtype).reshape(b, a, MAX_CHARS * CHAR_VOCAB_SIZE),
                ],
                dim=-1,
            )
            c_base = self.atom_norm(self.atom_linear(atom_feats))
            cos, sin = self.atom_transformer.build_3d_rope(system.ref_pos, system.ref_space_uid)
            attention_params = (cos, sin, mask)
            if feature_cache is not None:
                feature_cache["c_base"] = c_base
                feature_cache["attention_params"] = attention_params

        c = c_base
        q = c + self.coords_linear(torch.cat([r_noisy, self_cond], dim=-1)) + self.state_linear(state)
        q = self.atom_transformer(q_l=q, c_l=c, attention_params=attention_params)

        a_tok = scatter_atom_to_token(F.relu(self.atom_to_token_linear(q)), system.tok_idx, n_tokens, atom_mask=mask)
        return a_tok, q, c, attention_params


class AtomDecoder(nn.Module):
    """Broadcast token features back to atoms and read out the coordinate update."""

    def __init__(self, config: MDOperatorConfig) -> None:
        super().__init__()
        cfg = config
        self.token_to_atom_linear = nn.Linear(cfg.c_token, cfg.c_atom, bias=False)
        self.atom_transformer = SWAAtomTransformer(
            d_atom=cfg.c_atom,
            n_blocks=cfg.atom_num_blocks,
            n_heads=cfg.atom_num_heads,
            swa_window_size=cfg.swa_window_size,
            expansion_ratio=cfg.transition_multiplier,
            spatial_rope_base_frequency=cfg.spatial_rope_base_frequency,
            n_spatial_rope_pairs_per_axis=cfg.n_spatial_rope_pairs_per_axis,
            n_uid_rope_pairs=cfg.n_uid_rope_pairs,
            uid_rope_base_frequency=cfg.uid_rope_base_frequency,
        )
        self.norm = nn.LayerNorm(cfg.c_atom)
        self.output_linear = nn.Linear(cfg.c_atom, XYZ_DIMS, bias=False)

    def forward(self, a_tok: Tensor, q_l: Tensor, c_l: Tensor, attention_params: tuple, tok_idx: Tensor) -> Tensor:
        q_l = q_l + gather_token_to_atom(self.token_to_atom_linear(a_tok), tok_idx)
        q_l = self.atom_transformer(q_l=q_l, c_l=c_l, attention_params=attention_params)
        return self.output_linear(self.norm(q_l))


class MDPropagator(nn.Module):
    """EDM-preconditioned denoiser for the MD transition kernel.

    ``forward`` answers one question: given a noisy version of the step target at
    noise level ``sigma``, the conditioning frames, the lag and the topology, what
    is the clean target? The flow-matching layer on top turns that into velocities
    and ODE steps; nothing about the noise schedule lives here.
    """

    #: Parameter prefixes that a pretrained ESMFold2 denoiser cannot supply.
    NEW_HEAD_PREFIXES = (
        "conditioning.scalars.",
        "conditioning.topology.",
        "atom_encoder.state_linear.",
        "spectral.",
        "spectral_pre.",
    )

    def __init__(self, config: MDOperatorConfig | None = None, **overrides) -> None:
        super().__init__()
        cfg = config or MDOperatorConfig(**overrides)
        self.config = cfg
        self.sigma_data = float(cfg.sigma_data)

        self.conditioning = OperatorConditioning(cfg)
        self.atom_encoder = AtomEncoder(cfg)
        self.atom_decoder = AtomDecoder(cfg)
        self.s_to_token = nn.Linear(cfg.c_token, cfg.c_token, bias=False)
        nn.init.zeros_(self.s_to_token.weight)
        self.token_transformer = DiffusionTransformer(
            d_model=cfg.c_token,
            d_pair=cfg.c_z,
            num_heads=cfg.token_num_heads,
            num_blocks=cfg.token_num_blocks,
            d_cond=cfg.c_token,
            transition_multiplier=cfg.transition_multiplier,
            use_conditioning=True,
        )
        self.s_step_norm = nn.LayerNorm(cfg.c_token)
        self.token_norm = nn.LayerNorm(cfg.c_token)
        block_cls = {"spectral": SpectralMixing, "pointwise": PointwiseMixing}[cfg.fno_block]

        def _block():
            return block_cls(
                cfg.c_token,
                width=cfg.fno_width,
                n_modes=cfg.fno_modes,
                zero_init=cfg.zero_init_new_heads,
            )

        self.spectral_pre = nn.ModuleList(_block() for _ in range(cfg.fno_pre_layers))
        self.spectral = nn.ModuleList(_block() for _ in range(cfg.fno_post_layers))

    # ------------------------------------------------------------ inspection --
    def new_head_parameter_names(self) -> list[str]:
        """Parameters absent from a pretrained ESMFold2 denoiser checkpoint."""
        return [n for n, _ in self.named_parameters() if n.startswith(self.NEW_HEAD_PREFIXES)]

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    # -------------------------------------------------------------- internals --
    def _token_conditioning(self, system: SystemConditioning) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Resolve ``(s_inputs, z_trunk, relpos, token_mask)``, synthesizing if needed."""
        topo = self.conditioning.topology
        s_inputs = system.s_inputs
        if s_inputs is None:
            if topo is None:
                raise ValueError(
                    "system.s_inputs is None and learned_topology_conditioning is off; "
                    "either load an ESMFold2 conditioning cache or enable the in-package encoder"
                )
            if system.restype is None:
                raise ValueError("learned topology conditioning needs system.restype")
            s_inputs = topo.single(system.restype)

        n_tok = s_inputs.shape[1]
        relpos = system.relative_position_encoding
        if relpos is None:
            if topo is None:
                raise ValueError("no relative_position_encoding and no in-package topology encoder")
            residue_index = system.residue_index
            if residue_index is None:
                residue_index = torch.arange(n_tok, device=s_inputs.device).expand(s_inputs.shape[0], n_tok)
            asym_id = system.asym_id
            if asym_id is None:
                asym_id = torch.zeros_like(residue_index)
            relpos = topo.pair(residue_index, asym_id, system.entity_id)

        z_trunk = system.z_trunk
        if z_trunk is None:
            z_trunk = topo.trunk_pair(s_inputs) if topo is not None else torch.zeros_like(relpos)

        token_mask = system.token_attention_mask
        if token_mask is None:
            # a token is real if any real atom maps to it
            token_mask = (
                scatter_atom_to_token(
                    system.ref_mask.to(s_inputs.dtype).unsqueeze(-1),
                    system.tok_idx,
                    n_tok,
                    atom_mask=system.ref_mask.bool(),
                ).squeeze(-1)
                > 0
            )
        return s_inputs, z_trunk, relpos, token_mask

    # ---------------------------------------------------------------- forward --
    def forward(
        self,
        y_noisy: Tensor,
        sigma: Tensor,
        system: SystemConditioning,
        state: Tensor,
        *,
        lag_ps: Tensor | None = None,
        temperature_k: Tensor | None = None,
        flow_t: Tensor | None = None,
        self_cond: Tensor | None = None,
        cache: dict | None = None,
        return_velocity: bool = False,
    ) -> Tensor:
        """Denoise one step target.

        Parameters
        ----------
        y_noisy:
            ``[B, A, 3]`` noisy target -- a displacement or an absolute structure
            depending on ``config.target`` -- already in the canonical frame.
        sigma:
            ``[B]`` (or scalar) EDM noise level.
        state:
            ``[B, A, 3*history_len]`` conditioning frames, canonical frame; build
            it with :func:`md_operator.data.trajectory.build_state_features`.
        cache:
            Optional dict reused across the steps of one ODE solve; holds the
            atom-feature embedding, the RoPE tables and ``z``, none of which
            depend on the noise level.

        return_velocity:
            Return the flow velocity ``v_hat(y_t, t)`` instead of ``y0_hat``.
            Exact, not an approximation, and available on any checkpoint: see
            :func:`~md_operator.model.flow.velocity_preconditioning` for why the
            velocity view of this branch is the same network with one sign
            flipped. Worth using because it reaches ``v`` without the ``1/t``
            division that the ``(y_t - y0_hat)/t`` route needs.

        Returns
        -------
        ``[B, A, 3]`` the denoised (clean) target, or the velocity if
        ``return_velocity``.
        """
        b = y_noisy.shape[0]
        device = y_noisy.device
        sig = torch.as_tensor(sigma, dtype=torch.float32, device=device).reshape(-1)
        if sig.numel() == 1:
            sig = sig.expand(b)
        if state.shape[-1] != self.config.state_channels:
            raise ValueError(
                f"state has {state.shape[-1]} channels, expected {self.config.state_channels} "
                f"(3 * history_len={self.config.history_len})"
            )

        s_inputs, z_trunk, relpos, token_mask = self._token_conditioning(system)
        s, z = self.conditioning(
            sigma=sig,
            s_inputs=s_inputs,
            z_trunk=z_trunk,
            relative_position_encoding=relpos,
            flow_t=flow_t,
            lag_ps=lag_ps,
            temperature_k=temperature_k,
            z_cache=cache,
        )

        # EDM input preconditioning.
        scale = torch.rsqrt(sig * sig + self.sigma_data**2)[:, None, None]
        r_noisy = y_noisy * scale
        if self_cond is None:
            self_cond = torch.zeros_like(y_noisy)
        else:
            self_cond = self_cond * scale

        a_tok, q_skip, c_skip, attn_params = self.atom_encoder(
            system=system,
            r_noisy=r_noisy,
            state=state,
            self_cond=self_cond,
            n_tokens=s_inputs.shape[1],
            feature_cache=cache,
        )

        a_tok = a_tok + self.s_to_token(self.s_step_norm(s))
        # Global mixing along the chain *before* attention. Placed after the `s`
        # injection rather than before it so these blocks see the noise level and
        # the lag, which is what the model is conditioned on.
        for block in self.spectral_pre:
            a_tok = a_tok + block(a_tok, token_mask)
        a_tok = self.token_transformer(a_tok, s, z, attention_mask=token_mask)
        a_tok = self.token_norm(a_tok)
        # global mixing along the chain, as residuals, before going back to atoms
        for block in self.spectral:
            a_tok = a_tok + block(a_tok, token_mask)

        update = self.atom_decoder(a_tok, q_skip, c_skip, attn_params, system.tok_idx)

        mask = system.ref_mask.to(y_noisy.dtype).unsqueeze(-1)
        if return_velocity:
            # Velocity view of the same branch, with the velocity preconditioning
            # applied to y_t = (1-t)*y_noisy. Equals (y_t - y0_hat)/t exactly, but
            # without dividing a near-cancellation by a vanishing t.
            t = sigma_to_t(sig) if flow_t is None else torch.as_tensor(flow_t, dtype=torch.float32, device=device)
            t = t.reshape(-1)
            if t.numel() == 1:
                t = t.expand(b)
            _, c_skip, c_out = velocity_preconditioning(t, self.sigma_data)
            y_t = y_noisy * (1.0 - t)[:, None, None]
            v = c_skip[:, None, None] * y_t - c_out[:, None, None] * update
            return v * mask

        # EDM output preconditioning: skip-scaled input + out-scaled update.
        sd2, s2 = self.sigma_data**2, sig * sig
        out = (sd2 / (sd2 + s2))[:, None, None] * y_noisy
        out = out + ((self.sigma_data * sig) / torch.sqrt(sd2 + s2))[:, None, None] * update
        return out * mask


# ---------------------------------------------------------------------------
# warm start
# ---------------------------------------------------------------------------


#: Upstream names for the native flow-time head that ``mol_ensemble_gen``'s
#: flow-matching finetune adds to the ESMFold2 denoiser (``t_conditioning="add"``),
#: mapped onto this package's generic scalar-conditioner layout. The shapes are
#: identical, so a flow-finetuned checkpoint donates a *trained* flow-time
#: embedding rather than leaving it to be relearned from zero.
_UPSTREAM_ALIASES = {
    "conditioning.t_fourier.w": "conditioning.scalars.flow_time.fourier.w",
    "conditioning.t_fourier.b": "conditioning.scalars.flow_time.fourier.b",
    "conditioning.t_norm.weight": "conditioning.scalars.flow_time.norm.weight",
    "conditioning.t_norm.bias": "conditioning.scalars.flow_time.norm.bias",
    "conditioning.t_proj.weight": "conditioning.scalars.flow_time.proj.weight",
}


def rekey_legacy_spectral(state: dict) -> dict:
    """Map a pre-stack checkpoint's flat ``spectral.*`` keys onto ``spectral.0.*``.

    The post-transformer slot was a single optional module before it took a
    count, so its parameters were named ``spectral.norm.weight`` and so on.
    Making it a ``ModuleList`` renumbers them, which would make every checkpoint
    trained with ``fno_layer: true`` fail to load. This renames them on the way
    in; ``spectral_pre.*`` and already-indexed ``spectral.<n>.*`` are untouched.
    """
    out = {}
    for k, v in state.items():
        if k.startswith("spectral.") and not k.split(".")[1].isdigit():
            k = "spectral.0." + k[len("spectral.") :]
        out[k] = v
    return out


def load_pretrained_denoiser(
    model: MDPropagator,
    source: str | Path | dict,
    *,
    strict: bool = True,
    verbose: bool = True,
) -> dict:
    """Load an ESMFold2 / mol_ensemble_gen denoiser checkpoint into ``model``.

    Only the dynamics heads (:attr:`MDPropagator.NEW_HEAD_PREFIXES`) are permitted
    to be missing -- anything else missing, or any unexpected key, is an error, so
    a genuine architecture mismatch cannot hide behind the exemption.

    Shape-mismatched tensors are reported rather than silently dropped; the usual
    cause is a config whose backbone dimensions no longer match the pretrained
    ones, which means the warm start would not have been meaningful anyway.

    Returns a summary dict ``{"loaded", "missing", "unexpected", "mismatched"}``.

    A checkpoint from ``mol_ensemble_gen``'s flow-matching finetune carries a
    native flow-time head under its own names; those are translated on the way in
    (see :data:`_UPSTREAM_ALIASES`), so such a checkpoint warm-starts the flow
    conditioning too and only ``state_linear`` and the lag head stay fresh.

    Loading from a path uses ``weights_only=True``, which refuses to unpickle
    arbitrary Python objects -- a checkpoint is an executable file otherwise, and
    these are files from elsewhere. There is deliberately no flag to turn that
    off: a checkpoint that wraps its tensors in a custom class can be opened by
    the caller, who can see what they are trusting, and the resulting dict passed
    in as ``source``.
    """
    if isinstance(source, dict):
        state = source
    else:
        blob = torch.load(source, map_location="cpu", weights_only=True)
        state = blob.get("diffusion_module", blob) if isinstance(blob, dict) else blob
    if isinstance(state, dict) and isinstance(state.get("diffusion_module"), dict):
        state = state["diffusion_module"]
    if isinstance(state, dict) and isinstance(state.get("model"), dict):
        state = state["model"]

    state = {_UPSTREAM_ALIASES.get(k, k): v for k, v in state.items()}

    own = model.state_dict()
    mismatched = [k for k, v in state.items() if k in own and tuple(own[k].shape) != tuple(v.shape)]
    usable = {k: v for k, v in state.items() if k in own and k not in mismatched}

    result = model.load_state_dict(usable, strict=False)
    allowed_missing = set(model.new_head_parameter_names())
    allowed_missing |= {n for n, _ in model.named_buffers() if n.startswith(model.NEW_HEAD_PREFIXES)}
    unexpected = [k for k in state if k not in own]
    hard_missing = [k for k in result.missing_keys if k not in allowed_missing]

    if strict and (hard_missing or unexpected or mismatched):
        raise RuntimeError(
            "pretrained denoiser does not match this propagator -- "
            f"missing: {hard_missing[:6]}, unexpected: {unexpected[:6]}, mismatched: {mismatched[:6]}"
        )
    if verbose:
        print(
            f"[md_operator] warm start: loaded {len(usable)} tensors, "
            f"{len(result.missing_keys)} dynamics-head tensor(s) freshly initialized"
        )
    return {
        "loaded": sorted(usable),
        "missing": sorted(result.missing_keys),
        "unexpected": sorted(unexpected),
        "mismatched": sorted(mismatched),
    }
