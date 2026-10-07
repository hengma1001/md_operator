"""Transformer primitives shared by the propagator's atom and token stacks.

These are adapted from ``mol_ensemble_gen.model.denoiser``, which is itself a
weight-compatible reimplementation of ESMFold2's all-atom diffusion denoiser.
They are *vendored rather than imported* for one concrete reason: the propagator
must keep every pretrained module and parameter **name** intact so an ESMFold2
denoiser checkpoint still loads with only the new dynamics heads missing (see
:func:`md_operator.model.propagator.load_pretrained_denoiser`). Vendoring makes
that contract local and testable instead of hostage to a sibling package.

What is *not* carried over: the reference's bf16-promotion quirks and non-flash
fallback details exist to match upstream numerics bit-for-bit during inference of
the pretrained model. Here the network is retrained, so the attention is written
in the plain way and is allowed to run in whatever dtype autocast picks.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

# --- ESMFold2 atom-feature layout (modeling_esmfold2_common.py) ------------
CHAR_VOCAB_SIZE = 64
MAX_CHARS = 4
XYZ_DIMS = 3
MAX_ATOMIC_NUMBER = 128
#: 3 + 1 + 1 + 128 + 64*4 = 389
ATOM_FEATURE_DIM = XYZ_DIMS + 1 + 1 + MAX_ATOMIC_NUMBER + CHAR_VOCAB_SIZE * MAX_CHARS
LAYER_NORM_EPS = 1e-5

__all__ = [
    "ATOM_FEATURE_DIM",
    "CHAR_VOCAB_SIZE",
    "LAYER_NORM_EPS",
    "MAX_ATOMIC_NUMBER",
    "MAX_CHARS",
    "XYZ_DIMS",
    "AdaptiveLayerNorm",
    "AttentionPairBias",
    "ConditionedTransitionBlock",
    "DiffusionTransformer",
    "FourierEmbedding",
    "SWA3DRoPEAttention",
    "SWAAtomBlock",
    "SWAAtomTransformer",
    "ScalarConditioner",
    "PointwiseMixing",
    "SpectralMixing",
    "matched_hidden",
    "SwiGLUFFN",
    "TransitionLayer",
    "build_3d_rope",
    "gather_token_to_atom",
    "scatter_atom_to_token",
]


# ---------------------------------------------------------------------------
# atom <-> token plumbing
# ---------------------------------------------------------------------------


def gather_token_to_atom(token_features: Tensor, atom_to_token_idx: Tensor) -> Tensor:
    """Broadcast ``[B, L, d]`` token features to ``[B, A, d]`` per-atom features."""
    idx = atom_to_token_idx.unsqueeze(-1).expand(-1, -1, token_features.size(-1))
    return torch.gather(token_features, 1, idx)


def scatter_atom_to_token(
    atom_features: Tensor,
    atom_to_token_idx: Tensor,
    n_tokens: int,
    atom_mask: Tensor | None = None,
) -> Tensor:
    """Mean-aggregate ``[B, A, d]`` atom features into ``[B, L, d]`` token features.

    Masked atoms are routed to a scratch row at index ``n_tokens`` which is then
    dropped, so padding never contributes to a token's mean.
    """
    b, a, d = atom_features.shape
    n_out = n_tokens
    idx = atom_to_token_idx
    if atom_mask is not None:
        idx = torch.where(atom_mask, atom_to_token_idx, n_tokens)
        n_out = n_tokens + 1
    idx_expanded = idx.unsqueeze(-1).expand(b, a, d)
    out = torch.zeros(b, n_out, d, device=atom_features.device, dtype=atom_features.dtype)
    out.scatter_reduce_(1, idx_expanded, atom_features, reduce="mean", include_self=False)
    return out[:, :n_tokens, :]


# ---------------------------------------------------------------------------
# rotary position embedding over 3D space + residue uid
# ---------------------------------------------------------------------------


def _rotate_half(x: Tensor) -> Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_emb_3d(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Apply RoPE to ``[B, L, H, D]`` with per-batch ``cos``/``sin`` of ``[B, L, D/2]``."""
    ro_dim = cos.shape[-1] * 2
    cos = cos.unsqueeze(2).repeat(1, 1, 1, 2).to(x.dtype)
    sin = sin.unsqueeze(2).repeat(1, 1, 1, 2).to(x.dtype)
    return torch.cat(
        [x[..., :ro_dim] * cos + _rotate_half(x[..., :ro_dim]) * sin, x[..., ro_dim:]],
        dim=-1,
    )


def build_3d_rope(
    ref_pos: Tensor,
    ref_space_uid: Tensor,
    head_dim: int,
    n_spatial_per_axis: int = 2,
    n_uid_pairs: int = 10,
    spatial_base_freq: float = 20.0,
    uid_base_freq: float = 10000.0,
) -> tuple[Tensor, Tensor]:
    """Build ``(cos, sin)`` for spatial (x/y/z) RoPE concatenated with UID RoPE.

    ``ref_pos`` holds the *reference conformer* — idealized per-residue local
    geometry, not the simulation box — so these frequencies encode intra-residue
    spatial layout, while ``ref_space_uid`` (one id per residue) separates
    residues. That is exactly what the pretrained weights expect, which is why the
    propagator feeds the live MD frame through the coordinate channels instead of
    substituting it here.

    The frequency block is zero-padded out to ``head_dim // 2`` so unused rotary
    channels are identity.
    """
    device = ref_pos.device
    b, n = ref_pos.shape[:2]
    half_dim = head_dim // 2
    n_spatial_total = 3 * n_spatial_per_axis

    spatial_inv_freq = 1.0 / (
        spatial_base_freq
        ** (torch.arange(0, n_spatial_per_axis, dtype=torch.float32, device=device) / n_spatial_per_axis)
    )
    uid_inv_freq = 1.0 / (
        uid_base_freq ** (torch.arange(0, n_uid_pairs, dtype=torch.float32, device=device) / n_uid_pairs)
    )

    spatial_freqs = torch.einsum("bna,k->bnak", ref_pos.float(), spatial_inv_freq)
    spatial_freqs = spatial_freqs.reshape(b, n, n_spatial_total)
    uid_freqs = torch.einsum("bn,k->bnk", ref_space_uid.float(), uid_inv_freq)

    n_active = n_spatial_total + n_uid_pairs
    if n_active > half_dim:
        raise ValueError(f"3D RoPE needs {n_active} frequency pairs but head_dim={head_dim} allows {half_dim}")
    freqs = torch.cat([spatial_freqs, uid_freqs], dim=-1)
    if n_active < half_dim:
        pad = torch.zeros(b, n, half_dim - n_active, device=device, dtype=torch.float32)
        freqs = torch.cat([freqs, pad], dim=-1)

    return freqs.cos(), freqs.sin()


def qk_norm(x: Tensor) -> Tensor:
    return F.rms_norm(x, (x.size(-1),)).to(x.dtype)


# ---------------------------------------------------------------------------
# small modules
# ---------------------------------------------------------------------------


class TransitionLayer(nn.Module):
    """SwiGLU transition: LayerNorm -> (a_proj, b_proj) -> silu(a)*b -> out_proj."""

    def __init__(self, d_model: int, n: int, eps: float = LAYER_NORM_EPS) -> None:
        super().__init__()
        hidden = n * d_model
        self.norm = nn.LayerNorm(d_model, eps=eps)
        self.a_proj = nn.Linear(d_model, hidden, bias=False)
        self.b_proj = nn.Linear(d_model, hidden, bias=False)
        self.out_proj = nn.Linear(hidden, d_model, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        x = self.norm(x)
        return self.out_proj(F.silu(self.a_proj(x)) * self.b_proj(x))


class AdaptiveLayerNorm(nn.Module):
    """adaLN-Zero: gate*LN(a) + shift, both predicted from the conditioning ``s``."""

    def __init__(self, d_model: int, d_cond: int, eps: float = LAYER_NORM_EPS) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_cond = d_cond
        self.eps = eps
        self.s_scale = nn.Parameter(torch.ones(d_cond))
        self.s_gate = nn.Linear(d_cond, d_model, bias=True)
        self.s_shift = nn.Linear(d_cond, d_model, bias=False)

    def forward(self, a: Tensor, s: Tensor) -> Tensor:
        a_norm = F.layer_norm(a, (self.d_model,), None, None, self.eps)
        s_norm = F.layer_norm(s, (self.d_cond,), self.s_scale, None, self.eps)
        return torch.sigmoid(self.s_gate(s_norm)) * a_norm + self.s_shift(s_norm)


class FourierEmbedding(nn.Module):
    """``cos(2*pi*(t*w + b))`` with fixed random ``w``/``b`` (buffers, so they load)."""

    w: Tensor
    b: Tensor

    def __init__(self, c: int) -> None:
        super().__init__()
        self.c = c
        self.register_buffer("w", torch.randn(c))
        self.register_buffer("b", torch.randn(c))

    def forward(self, t_hat: Tensor) -> Tensor:
        t = torch.as_tensor(t_hat, device=self.w.device, dtype=self.w.dtype).reshape(-1)
        return torch.cos(2.0 * math.pi * (t[:, None] * self.w[None, :] + self.b[None, :]))


class ScalarConditioner(nn.Module):
    """Embed one scalar per batch element into the single representation ``s``.

    Every continuous knob the operator takes -- the flow time, the lag time, the
    thermostat temperature -- enters the network the same way the pretrained noise
    level does: Fourier features, LayerNorm, linear projection to ``c_s``, added to
    ``s``. Keeping them in one class means a new knob is one line, and that they
    all inherit the zero-init trick below.

    ``zero_init`` makes the contribution *exactly* zero at step 0, so a model built
    on pretrained weights starts out reproducing the pretrained function and learns
    the new conditioning from that identity rather than from a perturbed model.
    """

    def __init__(self, c_s: int, fourier_dim: int = 256, eps: float = LAYER_NORM_EPS, zero_init: bool = True) -> None:
        super().__init__()
        self.fourier = FourierEmbedding(fourier_dim)
        self.norm = nn.LayerNorm(fourier_dim, eps=eps)
        self.proj = nn.Linear(fourier_dim, c_s, bias=False)
        if zero_init:
            nn.init.zeros_(self.proj.weight)

    def forward(self, value: Tensor) -> Tensor:
        """``[B]`` scalars -> ``[B, c_s]``."""
        return self.proj(self.norm(self.fourier(value)))


class SpectralMixing(nn.Module):
    """A Fourier neural operator layer over the token (residue) axis.

    Lift to a narrow width, mix channels independently in each retained Fourier
    mode, transform back, and add the result as a residual. Alongside attention
    this contributes a *global* receptive field along the chain at
    ``O(L log L)`` rather than ``O(L^2)``, and it is the one place in the model
    where resolution independence is explicit rather than incidental: a fixed
    number of low modes means the same learned kernel acts on a 40-residue
    domain and a 100-residue one.

    Three details are load-bearing.

    **Width.** The complex weight is ``[modes, width, width]``. At the token
    width of 768 and 16 modes that is 18.9M parameters, 14% of the model, for
    one layer. Lifting to ``width`` first costs 0.7M instead, and lifting is
    standard FNO practice anyway.

    **Padding.** A protein chain is not periodic, but the DFT assumes it is, so
    the N- and C-termini would be treated as neighbours. The sequence is
    zero-padded to twice its length before the transform and cropped after,
    which is the same trick the autocorrelation estimator in
    :mod:`md_operator.kinetics` uses against circular wraparound.

    **Precision.** The transform runs with autocast disabled. Under bf16 cuFFT
    dispatches to ComplexHalf, which PyTorch itself flags as experimental; the
    same reasoning keeps ``kabsch`` out of autocast.
    """

    def __init__(
        self,
        d_model: int,
        *,
        width: int = 128,
        n_modes: int = 16,
        eps: float = LAYER_NORM_EPS,
        zero_init: bool = True,
    ) -> None:
        super().__init__()
        if n_modes < 1:
            raise ValueError(f"n_modes must be at least 1, got {n_modes}")
        if width < 1:
            raise ValueError(f"width must be at least 1, got {width}")
        self.n_modes = n_modes
        self.width = width
        self.norm = nn.LayerNorm(d_model, eps=eps)
        self.lift = nn.Linear(d_model, width, bias=False)
        # complex weights held as a trailing real/imaginary pair so that the
        # tensor is ordinary float32 and loads, saves and clips like any other
        self.spectral_weight = nn.Parameter(torch.zeros(n_modes, width, width, 2))
        self.local = nn.Linear(width, width, bias=False)
        self.project = nn.Linear(width, d_model, bias=False)
        if zero_init:
            # the block contributes exactly nothing at step 0, so a warm-started
            # model still reproduces the pretrained function
            nn.init.zeros_(self.project.weight)
        else:
            nn.init.normal_(self.spectral_weight, std=width**-0.5)

    def forward(self, x: Tensor, mask: Tensor | None = None) -> Tensor:
        """``[B, L, d_model]`` -> ``[B, L, d_model]`` residual update."""
        h = self.norm(x)
        if mask is not None:
            h = h * mask.unsqueeze(-1).to(h.dtype)
        h = self.lift(h)
        local = self.local(h)

        n = h.shape[1]
        with torch.autocast(device_type=h.device.type, enabled=False):
            hf = h.float()
            # pad to 2L so the implied periodicity does not join the two termini
            padded = torch.nn.functional.pad(hf, (0, 0, 0, n))
            freq = torch.fft.rfft(padded, dim=1)
            modes = min(self.n_modes, freq.shape[1])
            weight = torch.view_as_complex(self.spectral_weight.float())[:modes]
            mixed = torch.zeros_like(freq)
            mixed[:, :modes] = torch.einsum("blc,lcd->bld", freq[:, :modes], weight)
            spectral = torch.fft.irfft(mixed, n=2 * n, dim=1)[:, :n]

        out = self.project(local + spectral.to(local.dtype))
        if mask is not None:
            out = out * mask.unsqueeze(-1).to(out.dtype)
        return out


class PointwiseMixing(nn.Module):
    """The capacity-matched control for :class:`SpectralMixing`.

    Same shape, same slots, same parameter count, no token mixing at all: the
    Fourier transform and its per-mode channel weight are replaced by a
    two-layer MLP applied independently at every token. Everything else --
    LayerNorm, the lift to ``width``, the pointwise ``local`` branch, the
    zero-initialized projection back -- is identical.

    This exists to separate two explanations of the bond-geometry improvement
    the Fourier blocks produced on BBA. They added global mixing *and* 0.74M
    parameters of depth; if the same parameters with no mixing do as much, the
    mixing was not the active ingredient.

    The match is exact rather than approximate. The spectral weight holds
    ``n_modes * width * width * 2`` reals; a two-layer MLP of hidden size
    ``n_modes * width`` holds ``2 * width * (n_modes * width)``, which is the
    same number. :func:`matched_hidden` is that arithmetic, and a test asserts
    the two block types agree to the parameter.
    """

    def __init__(
        self,
        d_model: int,
        *,
        width: int = 128,
        n_modes: int = 16,
        eps: float = LAYER_NORM_EPS,
        zero_init: bool = True,
    ) -> None:
        super().__init__()
        if n_modes < 1:
            raise ValueError(f"n_modes must be at least 1, got {n_modes}")
        if width < 1:
            raise ValueError(f"width must be at least 1, got {width}")
        hidden = matched_hidden(width, n_modes)
        self.norm = nn.LayerNorm(d_model, eps=eps)
        self.lift = nn.Linear(d_model, width, bias=False)
        self.up = nn.Linear(width, hidden, bias=False)
        self.down = nn.Linear(hidden, width, bias=False)
        self.local = nn.Linear(width, width, bias=False)
        self.project = nn.Linear(width, d_model, bias=False)
        if zero_init:
            nn.init.zeros_(self.project.weight)

    def forward(self, x: Tensor, mask: Tensor | None = None) -> Tensor:
        h = self.norm(x)
        if mask is not None:
            h = h * mask.unsqueeze(-1).to(h.dtype)
        h = self.lift(h)
        out = self.project(self.local(h) + self.down(F.gelu(self.up(h))))
        if mask is not None:
            out = out * mask.unsqueeze(-1).to(out.dtype)
        return out


def matched_hidden(width: int, n_modes: int) -> int:
    """MLP hidden size that matches a spectral weight's parameter count."""
    return n_modes * width


class SwiGLUFFN(nn.Module):
    """Atom-block FFN; hidden size rounded up to a multiple of 256 as upstream."""

    def __init__(self, d_model: int, expansion_ratio: int = 2) -> None:
        super().__init__()
        hidden_size = ((expansion_ratio * (d_model // 3) * 2) + 255) // 256 * 256
        self.w_up = nn.Linear(d_model, 2 * hidden_size, bias=False)
        self.w_down = nn.Linear(hidden_size, d_model, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        x = x.to(self.w_up.weight.dtype)
        x1, x2 = self.w_up(x).chunk(2, dim=-1)
        return self.w_down(F.silu(x1) * x2)


# ---------------------------------------------------------------------------
# sliding-window atom attention
# ---------------------------------------------------------------------------


class SWA3DRoPEAttention(nn.Module):
    """Gated sliding-window self-attention over atoms, with 3D RoPE.

    The window is measured in *valid-atom rank* rather than raw index, so padding
    never eats window budget, and the diagonal is always attendable so a fully
    isolated atom still has a defined softmax.
    """

    def __init__(self, d_model: int, n_heads: int, half_window: int = 64) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = self.head_dim**-0.5
        self.half_window = half_window

        self.Wqkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.gate_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: Tensor, attention_params: tuple) -> Tensor:
        """``attention_params`` is ``(cos, sin, valid)`` from the RoPE builder."""
        b, n = x.shape[:2]
        cos, sin, valid = attention_params[0], attention_params[1], attention_params[2]

        x_input = x
        qkv = self.Wqkv(x).view(b, n, 3, self.n_heads, self.head_dim).permute(2, 0, 1, 3, 4)
        q, k, v = qkv.unbind(0)
        q, k = qk_norm(q), qk_norm(k)
        q = apply_rotary_emb_3d(q, cos, sin)
        k = apply_rotary_emb_3d(k, cos, sin)

        rank = torch.cumsum(valid, dim=1) - 1
        within = (rank.unsqueeze(2) - rank.unsqueeze(1)).abs() <= self.half_window
        allowed = within & valid.unsqueeze(1).bool() & valid.unsqueeze(2).bool()
        allowed = allowed | torch.eye(n, dtype=torch.bool, device=q.device)

        # pylint: disable-next=not-callable  # astroid cannot see torch's C dispatch
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            attn_mask=allowed.unsqueeze(1),
            scale=self.scale,
        ).transpose(1, 2)
        out = out * valid.unsqueeze(-1).unsqueeze(-1)

        out = out.reshape(b, n, -1)
        out = out * torch.sigmoid(self.gate_proj(x_input))
        return self.out_proj(out)


class SWAAtomBlock(nn.Module):
    """adaLN-Zero + sliding-window attention + SwiGLU FFN, over atoms."""

    def __init__(self, d_atom: int, n_heads: int, half_window: int = 64, expansion_ratio: int = 2) -> None:
        super().__init__()
        self.attn_norm = nn.RMSNorm(d_atom, elementwise_affine=False)
        self.ffn_norm = nn.RMSNorm(d_atom, elementwise_affine=False)
        adaln_linear = nn.Linear(d_atom, 6 * d_atom, bias=False)
        nn.init.zeros_(adaln_linear.weight)
        # Sequential so the parameter key is `adaln_modulation.1.weight`, as upstream.
        self.adaln_modulation = nn.Sequential(nn.SiLU(), adaln_linear)
        self.attn = SWA3DRoPEAttention(d_atom, n_heads, half_window=half_window)
        self.ffn = SwiGLUFFN(d_atom, expansion_ratio)

    @staticmethod
    def _rms_adaln(x: Tensor, scale: Tensor, shift: Tensor) -> Tensor:
        return F.rms_norm(x, (x.shape[-1],)) * (1 + scale) + shift

    def forward(self, x: Tensor, c_l: Tensor, attention_params: tuple) -> Tensor:
        """``c_l`` is the per-atom conditioning that drives the adaLN modulation."""
        mod = self.adaln_modulation(c_l)
        if mod.dim() == 2:
            mod = mod.unsqueeze(1)
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = mod.chunk(6, dim=-1)

        x = x + gate_a * self.attn(self._rms_adaln(x, scale_a, shift_a), attention_params)
        x = x + gate_f * self.ffn(self._rms_adaln(x, scale_f, shift_f))
        return x


class SWAAtomTransformer(nn.Module):
    """Stack of :class:`SWAAtomBlock`, plus the 3D-RoPE builder for its head dim."""

    def __init__(
        self,
        d_atom: int = 128,
        n_blocks: int = 3,
        n_heads: int = 4,
        swa_window_size: int = 128,
        expansion_ratio: int = 2,
        spatial_rope_base_frequency: float = 20.0,
        n_spatial_rope_pairs_per_axis: int = 2,
        n_uid_rope_pairs: int = 10,
        uid_rope_base_frequency: float = 10000.0,
    ) -> None:
        super().__init__()
        self.swa_window_size = swa_window_size
        self.head_dim = d_atom // n_heads
        self.spatial_rope_base_frequency = spatial_rope_base_frequency
        self.n_spatial_rope_pairs_per_axis = n_spatial_rope_pairs_per_axis
        self.n_uid_rope_pairs = n_uid_rope_pairs
        self.uid_rope_base_frequency = uid_rope_base_frequency
        self.blocks = nn.ModuleList(
            [
                SWAAtomBlock(
                    d_atom=d_atom,
                    n_heads=n_heads,
                    half_window=swa_window_size // 2,
                    expansion_ratio=expansion_ratio,
                )
                for _ in range(n_blocks)
            ]
        )

    def build_3d_rope(self, ref_pos: Tensor, ref_space_uid: Tensor) -> tuple[Tensor, Tensor]:
        return build_3d_rope(
            ref_pos=ref_pos,
            ref_space_uid=ref_space_uid,
            head_dim=self.head_dim,
            n_spatial_per_axis=self.n_spatial_rope_pairs_per_axis,
            n_uid_pairs=self.n_uid_rope_pairs,
            spatial_base_freq=self.spatial_rope_base_frequency,
            uid_base_freq=self.uid_rope_base_frequency,
        )

    def forward(self, q_l: Tensor, c_l: Tensor, attention_params: tuple) -> Tensor:
        for block in self.blocks:
            q_l = block(q_l, c_l, attention_params)
        return q_l


# ---------------------------------------------------------------------------
# token transformer (the kernel-integral layer)
# ---------------------------------------------------------------------------


class AttentionPairBias(nn.Module):
    """Gated multi-head attention biased by the pair representation ``z``.

    This is the propagator's learned kernel integral operator: the output at token
    *i* is an integral of ``v(j)`` against a kernel ``k(i, j)`` that is itself a
    learned function of the pair features, so nothing about the layer is tied to a
    particular number of tokens.
    """

    def __init__(
        self,
        d_model: int,
        d_pair: int,
        num_heads: int,
        d_cond: int | None = None,
        use_conditioning: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.scale = self.head_dim**-0.5
        d_cond = d_cond or d_model

        if use_conditioning:
            self.adaln = AdaptiveLayerNorm(d_model, d_cond, eps=LAYER_NORM_EPS)
            self.out_gate = nn.Linear(d_cond, d_model, bias=True)
            nn.init.zeros_(self.out_gate.weight)
            nn.init.constant_(self.out_gate.bias, -2.0)
        else:
            self.pre_norm = nn.LayerNorm(d_model, eps=LAYER_NORM_EPS)

        self.q_proj = nn.Linear(d_model, d_model, bias=True)
        self.kv_proj = nn.Linear(d_model, 2 * d_model, bias=False)
        self.g_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        if d_pair > 0:
            self.pair_norm = nn.LayerNorm(d_pair, eps=LAYER_NORM_EPS)
            self.pair_bias_proj = nn.Linear(d_pair, num_heads, bias=False)

    def forward(self, a: Tensor, s: Tensor | None, z: Tensor, attention_mask: Tensor | None = None) -> Tensor:
        """``a`` tokens, ``s`` single conditioning (``None`` disables adaLN), ``z`` pair features."""
        bsz, n_queries, d_model = a.shape
        x = self.adaln(a, s) if s is not None else self.pre_norm(a)

        n_keys = x.shape[1]
        q = self.q_proj(x).view(bsz, n_queries, self.num_heads, self.head_dim)
        k, v = self.kv_proj(x).chunk(2, dim=-1)
        k = k.view(bsz, n_keys, self.num_heads, self.head_dim)
        v = v.view(bsz, n_keys, self.num_heads, self.head_dim)

        g = torch.sigmoid(self.g_proj(x)).view(bsz, n_queries, self.num_heads, self.head_dim)
        logits = torch.einsum("... i h d, ... j h d -> ... i j h", q, k) * self.scale
        logits = logits + self.pair_bias_proj(self.pair_norm(z)).to(dtype=logits.dtype)

        if attention_mask is not None:
            min_val = torch.finfo(logits.dtype).min
            mask_bias = torch.where(attention_mask.bool()[:, None, :, None], 0.0, min_val)
            logits = logits + mask_bias.to(dtype=logits.dtype)

        # Softmax over keys (dim -2 with the [..., i, j, h] layout).
        attn = torch.softmax(logits, dim=-2).to(dtype=v.dtype)
        ctx = g * torch.einsum("... i j h, ... j h d -> ... i h d", attn, v)
        out = self.out_proj(ctx.reshape(bsz, n_queries, d_model))
        if s is not None:
            out = torch.sigmoid(self.out_gate(s)) * out
        return out


class ConditionedTransitionBlock(nn.Module):
    """SwiGLU transition with adaLN conditioning and a zero-init output gate."""

    def __init__(
        self,
        d_model: int,
        d_cond: int | None = None,
        transition_multiplier: int = 2,
        use_conditioning: bool = True,
    ) -> None:
        super().__init__()
        d_cond = d_cond or d_model
        hidden = transition_multiplier * d_model

        if use_conditioning:
            self.adaln = AdaptiveLayerNorm(d_model, d_cond, eps=LAYER_NORM_EPS)
            self.output_gate = nn.Linear(d_cond, d_model, bias=True)
            nn.init.zeros_(self.output_gate.weight)
            nn.init.constant_(self.output_gate.bias, -2.0)
        else:
            self.pre_norm = nn.LayerNorm(d_model, eps=LAYER_NORM_EPS)

        self.lin_swish = nn.Linear(d_model, 2 * hidden, bias=False)
        self.lin_out = nn.Linear(hidden, d_model, bias=False)

    def forward(self, a: Tensor, s: Tensor | None) -> Tensor:
        """``s`` is the conditioning; ``None`` falls back to an unconditioned LayerNorm."""
        x = self.adaln(a, s) if s is not None else self.pre_norm(a)
        swish_a, swish_b = self.lin_swish(x).chunk(2, dim=-1)
        out = self.lin_out(F.silu(swish_a) * swish_b)
        if s is not None:
            out = torch.sigmoid(self.output_gate(s)) * out
        return out


class DiffusionTransformer(nn.Module):
    """Interleaved pair-biased attention and conditioned transition blocks."""

    def __init__(
        self,
        d_model: int,
        d_pair: int,
        num_heads: int,
        num_blocks: int,
        d_cond: int | None = None,
        transition_multiplier: int = 2,
        use_conditioning: bool = True,
    ) -> None:
        super().__init__()
        d_cond = d_cond or d_model
        self.attn_blocks = nn.ModuleList(
            [
                AttentionPairBias(
                    d_model=d_model,
                    d_pair=d_pair,
                    num_heads=num_heads,
                    d_cond=d_cond,
                    use_conditioning=use_conditioning,
                )
                for _ in range(num_blocks)
            ]
        )
        self.transition_blocks = nn.ModuleList(
            [
                ConditionedTransitionBlock(
                    d_model=d_model,
                    d_cond=d_cond,
                    transition_multiplier=transition_multiplier,
                    use_conditioning=use_conditioning,
                )
                for _ in range(num_blocks)
            ]
        )

    def forward(self, a: Tensor, s: Tensor | None, z: Tensor, attention_mask: Tensor | None = None) -> Tensor:
        """Alternate pair-biased attention and conditioned transitions over the tokens."""
        x = a
        for attn, transition in zip(self.attn_blocks, self.transition_blocks):
            x = x + attn(x, s, z, attention_mask=attention_mask)
            x = x + transition(x, s)
        return x
