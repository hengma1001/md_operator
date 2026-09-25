"""The config is the model's shape contract, so its guard rails are worth testing."""

from __future__ import annotations

import pytest

from md_operator.config import MDOperatorConfig

pytestmark = pytest.mark.unit


def test_sigma_data_defaults_follow_the_target():
    # A displacement is Angstrom-scale; a whole structure is 16 A. Getting this
    # wrong silently trains at the wrong noise band.
    assert MDOperatorConfig(target="displacement").sigma_data == 1.0
    assert MDOperatorConfig(target="absolute").sigma_data == 16.0


def test_state_channels_track_history_length():
    assert MDOperatorConfig(history_len=1).state_channels == 3
    assert MDOperatorConfig(history_len=4).state_channels == 12


def test_rejects_unknown_target():
    with pytest.raises(ValueError, match="target must be"):
        MDOperatorConfig(target="velocity")


def test_rejects_rope_budget_overflow():
    # head_dim 16 -> 8 rotary pairs available, but 3*2 + 10 = 16 requested.
    with pytest.raises(ValueError, match="RoPE"):
        MDOperatorConfig(c_atom=32, atom_num_heads=2)


def test_round_trips_through_a_dict():
    cfg = MDOperatorConfig.small(temperature_conditioning=True, lag_ref_ps=5.0)
    assert MDOperatorConfig.from_dict(cfg.to_dict()) == cfg


def test_from_dict_ignores_unknown_keys():
    # Checkpoints written by an older version must still load.
    cfg = MDOperatorConfig.from_dict({**MDOperatorConfig().to_dict(), "a_field_from_the_future": 3})
    assert cfg.c_token == 768
