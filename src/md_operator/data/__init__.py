"""Data layer: topology featurization and trajectory windowing."""

from __future__ import annotations

from .features import from_mdtraj_topology, from_pdb, synthetic_system
from .mdcath import MDCathTrajectory, list_cached_domains, load_domain, load_domains, select_domains
from .trajectory import (
    GroupedBatchSampler,
    TrajectorySource,
    WindowDataset,
    collate_windows,
    load_coordinates,
    stack_systems,
)

__all__ = [
    "GroupedBatchSampler",
    "MDCathTrajectory",
    "TrajectorySource",
    "WindowDataset",
    "collate_windows",
    "from_mdtraj_topology",
    "from_pdb",
    "list_cached_domains",
    "load_coordinates",
    "load_domain",
    "load_domains",
    "select_domains",
    "stack_systems",
    "synthetic_system",
]
