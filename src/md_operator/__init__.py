#   ---------------------------------------------------------------------------------
#   Copyright (c) 2026 Heng Ma. All rights reserved.
#   Licensed under the MIT License. See LICENSE in project root for information.
#   ---------------------------------------------------------------------------------
"""md_operator -- a neural operator that emulates molecular dynamics.

The object being learned is the family of Markov propagators of an MD system,

    ``G_tau : p(x_t) -> p(x_{t+tau})``

represented by a conditional flow-matching model of the transition density
``p(x_{t+tau} | x_{t-(K-1)tau..t}, tau, T)``. One network covers every lag,
because the lag is an input rather than a training constant; one network also
covers any atom count, because every layer is either pointwise over atoms or a
learned kernel integral over them.

The backbone is ESMFold2's all-atom diffusion denoiser, reimplemented
name-for-name so its pretrained weights load unchanged and the dynamics heads are
learned as a zero-initialized departure from them. The all-atom stereochemistry
that takes the longest to learn therefore comes for free.

Imports are lazy so that ``import md_operator`` stays torch-free.
"""

from __future__ import annotations

__version__ = "0.1.0"

_EXPORTS = {
    "MDOperatorConfig": "md_operator.config",
    "SystemConditioning": "md_operator.system",
    "MDPropagator": "md_operator.model",
    "FlowOperator": "md_operator.model",
    "load_pretrained_denoiser": "md_operator.model",
    "sample_flow_time": "md_operator.model",
    "encode_window": "md_operator.frames",
    "decode_target": "md_operator.frames",
    "build_state_features": "md_operator.frames",
    "TrajectorySource": "md_operator.data",
    "WindowDataset": "md_operator.data",
    "collate_windows": "md_operator.data",
    "from_pdb": "md_operator.data",
    "synthetic_system": "md_operator.data",
    "LossConfig": "md_operator.training",
    "OperatorFlowLoss": "md_operator.training",
    "TrainConfig": "md_operator.training",
    "Trainer": "md_operator.training",
    "rollout": "md_operator.rollout",
    "Sampler": "md_operator.evaluation",
    "step_size_response": "md_operator.evaluation",
    "lag_response": "md_operator.evaluation",
    "semigroup_consistency": "md_operator.evaluation",
    "integrated_autocorrelation_time": "md_operator.kinetics",
    "matched_length_tau": "md_operator.kinetics",
    "TauEstimate": "md_operator.kinetics",
    "per_atom_mobility": "md_operator.evaluation",
    "bonded_geometry": "md_operator.evaluation",
    "rollout_stability": "md_operator.evaluation",
    "infer_bonds": "md_operator.evaluation",
    "propagate": "md_operator.rollout",
    "seed_history": "md_operator.rollout",
}

__all__ = ["__version__", *sorted(_EXPORTS)]


def __getattr__(name: str):
    module_path = _EXPORTS.get(name)
    if module_path is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    return getattr(importlib.import_module(module_path), name)


def __dir__() -> list[str]:
    return list(__all__)
