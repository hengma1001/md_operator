"""Configuration for the MD neural operator.

One dataclass covers the architecture (which fixes every parameter shape, so a
mismatch shows up as a ``load_state_dict`` error rather than as silent drift) and
the operator semantics (what the network predicts, what it is conditioned on).
Training hyper-parameters live separately in :mod:`md_operator.training.trainer`
so that a checkpoint's config describes the *model* and nothing else.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

__all__ = ["MDOperatorConfig"]

#: Target parameterizations understood by the propagator.
TARGETS = ("displacement", "absolute")

#: Block types that can fill the Fourier slots; see ``MDOperatorConfig.fno_block``.
FNO_BLOCKS = ("spectral", "pointwise")


@dataclass
class MDOperatorConfig:
    """Architecture and operator semantics of :class:`~md_operator.model.MDPropagator`.

    The architecture defaults are the pretrained ``biohub/ESMFold2`` denoiser's, so
    a released checkpoint loads into the backbone unchanged and only the dynamics
    heads start fresh. Change them and you are training from scratch -- which is
    fine, but say so deliberately (see :meth:`small` for the test-sized variant).
    """

    # --- backbone (must match the pretrained denoiser to reuse its weights) ---
    c_atom: int = 128
    c_token: int = 768
    c_z: int = 256
    c_s_inputs: int = 451
    fourier_dim: int = 256
    atom_num_blocks: int = 3
    atom_num_heads: int = 4
    token_num_blocks: int = 12
    token_num_heads: int = 16
    transition_multiplier: int = 2
    swa_window_size: int = 128
    spatial_rope_base_frequency: float = 20.0
    n_spatial_rope_pairs_per_axis: int = 2
    n_uid_rope_pairs: int = 10
    uid_rope_base_frequency: float = 10000.0

    # --- what the operator predicts ------------------------------------------
    #: Insert a Fourier neural operator layer between the token transformer and
    #: the atom decoder. Off by default: it adds parameters the pretrained
    #: denoiser cannot supply, so a checkpoint trained without it will not load
    #: into a model built with it. Zero-initialized when on, so a warm start
    #: still begins as the pretrained function.
    #: Deprecated spelling of ``fno_post_layers=1``. Kept so configs and
    #: checkpoints written before the slot took a count still load.
    fno_layer: bool = False
    #: Fourier layers between the token transformer and the atom decoder.
    fno_post_layers: int = 0
    #: Fourier layers between the atom encoder and the token transformer, as a
    #: stack of residual blocks. Distinct from ``fno_layer``, which is the
    #: single block after the transformer: these see token features before any
    #: attention has run, so they mix globally along the chain first and let
    #: attention refine, rather than the other way round. 0 disables them.
    fno_pre_layers: int = 0
    #: Retained low Fourier modes along the residue axis. Fixed count is what
    #: makes the layer resolution-independent: the same kernel acts on a
    #: 40-residue domain and a 100-residue one.
    fno_modes: int = 16
    #: Which block fills the two Fourier slots. ``"spectral"`` is the real
    #: thing; ``"pointwise"`` is the capacity-matched control -- identical
    #: shape and parameter count, no token mixing -- which exists to say
    #: whether an improvement came from the Fourier structure or from the
    #: parameters it brought with it.
    fno_block: str = "spectral"
    #: Channel width the layer lifts to. The complex weight is
    #: ``[modes, width, width]``, so this is what keeps it at 0.7M parameters
    #: rather than 18.9M at the full token width.
    fno_width: int = 128

    #: ``"displacement"`` predicts ``x(t+tau) - x(t)`` in the canonical frame and
    #: ``"absolute"`` predicts ``x(t+tau)`` itself. Displacement is the right
    #: default: it makes the short-lag limit a near-zero target (so the model does
    #: not have to re-derive the whole structure to take a small step) and keeps
    #: the generative problem at the scale of the motion rather than the scale of
    #: the molecule. Absolute mode is there for very long lags, where the target
    #: has decorrelated from the conditioning frame and predicting a structure is
    #: no harder than predicting the displacement to it.
    target: str = "displacement"

    #: EDM data scale of the *target*, in Angstrom. Displacements are roughly an
    #: Angstrom; whole structures are ~16 A (the pretrained value). ``None`` picks
    #: by ``target``.
    sigma_data: float | None = None

    #: How many past frames condition the step. MD is Markovian in phase space,
    #: not in positions alone, so a single frame under-determines the transition
    #: density; two frames supply a finite-difference velocity and recover most of
    #: the momentum information. Longer histories help for coarse strides.
    history_len: int = 2

    # --- continuous conditioning knobs ---------------------------------------
    #: Condition on the lag ``tau``. This is what turns one network into the
    #: *family* of operators ``{G_tau}`` instead of a single fixed-step integrator.
    lag_conditioning: bool = True
    #: Reference lag in picoseconds; the embedded feature is ``log(tau/lag_ref)``.
    lag_ref_ps: float = 100.0

    #: Condition on thermostat temperature, so one model spans a temperature
    #: series (the mdCATH setup) and temperature becomes a dial at sampling time.
    temperature_conditioning: bool = False
    temperature_ref_k: float = 300.0
    #: Kelvin per unit of the embedded temperature feature ``(T - T_ref)/scale``.
    temperature_scale_k: float = 100.0

    #: Condition on the flow path time in addition to the EDM log-sigma features.
    #: Redundant in principle (sigma determines t) but cheap, and it gives the
    #: network a linear-in-t handle near the data end where log-sigma saturates.
    flow_time_conditioning: bool = True

    #: Feed the previous ODE step's x0 estimate back in through the pretrained
    #: second coordinate slot. Costs nothing at train time (one extra forward on
    #: half the batch) and measurably sharpens few-step sampling.
    self_conditioning: bool = True

    #: Superpose every frame of a window onto the conditioning frame before
    #: forming the target. MD trajectories are stored in lab coordinates, where a
    #: solute tumbles and diffuses freely: on mdCATH a 1 ns step moves heavy atoms
    #: 8.5 A in the raw frame and 1.9 A once superposed, so without this the
    #: target is mostly rigid-body noise and the conformational signal -- the only
    #: part that is predictable -- is buried under it. Turning it off models the
    #: lab-frame transition density instead, which is a different and much less
    #: useful object.
    superpose_window: bool = True

    #: Divisors applied to the history-state channels before the network sees
    #: them. Positions are molecule-scale (tens of Angstrom) while frame-to-frame
    #: deltas are sub-Angstrom; feeding both raw would make the second group
    #: invisible next to the first.
    state_position_scale: float = 16.0
    state_velocity_scale: float = 1.0

    #: Zero-initialize the projections of every head that the pretrained
    #: checkpoint does not contain, so a warm-started model *starts* as the
    #: pretrained denoiser and learns dynamics from that identity.
    zero_init_new_heads: bool = True

    #: Build ``s_inputs``/``z_trunk``/``relative_position_encoding`` from residue
    #: identity in-package instead of reading a cached ESMFold2 trunk forward.
    #: Required when no cache exists; strictly weaker conditioning than the trunk.
    learned_topology_conditioning: bool = False
    num_restypes: int = 32
    relpos_max_offset: int = 32

    extra: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.target not in TARGETS:
            raise ValueError(f"target must be one of {TARGETS}, got {self.target!r}")
        if self.history_len < 1:
            raise ValueError(f"history_len must be >= 1, got {self.history_len}")
        if self.sigma_data is None:
            self.sigma_data = 1.0 if self.target == "displacement" else 16.0
        if self.sigma_data <= 0:
            raise ValueError(f"sigma_data must be positive, got {self.sigma_data}")
        if self.fno_layer:
            if self.fno_post_layers not in (0, 1):
                raise ValueError(
                    f"fno_layer=True is the old spelling of fno_post_layers=1, but fno_post_layers "
                    f"is {self.fno_post_layers}; set only fno_post_layers"
                )
            self.fno_post_layers = 1
            self.fno_layer = False
        if self.fno_block not in FNO_BLOCKS:
            raise ValueError(f"fno_block must be one of {FNO_BLOCKS}, got {self.fno_block!r}")
        for name in ("fno_pre_layers", "fno_post_layers"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} cannot be negative, got {getattr(self, name)}")
        if self.fno_post_layers or self.fno_pre_layers:
            if self.fno_modes < 1:
                raise ValueError(f"fno_modes must be at least 1, got {self.fno_modes}")
            if self.fno_width < 1:
                raise ValueError(f"fno_width must be at least 1, got {self.fno_width}")
        if self.c_token % self.token_num_heads:
            raise ValueError("c_token must be divisible by token_num_heads")
        if self.c_atom % self.atom_num_heads:
            raise ValueError("c_atom must be divisible by atom_num_heads")
        # The 3D rotary embedding writes 3*n_spatial + n_uid frequency pairs into
        # the head's rotary budget of head_dim/2. Overflowing it silently produces
        # a shape error deep inside attention, so catch it at construction.
        rope_budget = (self.c_atom // self.atom_num_heads) // 2
        rope_used = 3 * self.n_spatial_rope_pairs_per_axis + self.n_uid_rope_pairs
        if rope_used > rope_budget:
            raise ValueError(
                f"3D RoPE needs {rope_used} frequency pairs but the atom head has room for "
                f"{rope_budget} (c_atom={self.c_atom}, atom_num_heads={self.atom_num_heads}); "
                "lower n_spatial_rope_pairs_per_axis / n_uid_rope_pairs or widen c_atom"
            )

    @property
    def state_channels(self) -> int:
        """Width of the history-state coordinate channel stack."""
        return 3 * self.history_len

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "MDOperatorConfig":
        """Rebuild from a dict, ignoring keys this version does not know.

        Tolerating unknown keys is what lets a checkpoint written by a newer or
        older revision still load its model.
        """
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in d.items() if k in known})

    @classmethod
    def small(cls, **overrides) -> "MDOperatorConfig":
        """A few-hundred-thousand-parameter variant for tests and smoke runs."""
        base = dict(
            c_atom=32,
            c_token=64,
            c_z=16,
            c_s_inputs=451,
            fourier_dim=32,
            atom_num_blocks=1,
            atom_num_heads=2,
            token_num_blocks=2,
            token_num_heads=4,
            swa_window_size=32,
            n_spatial_rope_pairs_per_axis=1,
            n_uid_rope_pairs=5,
        )
        base.update(overrides)
        return cls(**base)
