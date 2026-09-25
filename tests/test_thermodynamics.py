"""The thermodynamic metric, and above all its noise floor.

This exists because its predecessor -- a folded-fraction ratio with no error bar
-- produced three different confident claims (five-fold, three-fold, not
significant) about the same model. The property that matters here is that a
difference is only ever called significant relative to how much MD disagrees
with itself.
"""

from __future__ import annotations

import numpy as np
import pytest

from md_operator.thermodynamics import (
    contact_map_pairs,
    distribution_discrepancy,
    free_energy_profile,
    native_contact_fraction,
    radius_of_gyration,
)


@pytest.mark.unit
def test_radius_of_gyration_is_known_for_a_simple_shape():
    # four atoms on a tetrahedron of circumradius r have Rg = r
    r = 3.0
    v = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=float)
    v = v / np.linalg.norm(v[0]) * r
    assert float(radius_of_gyration(v[None])[0]) == pytest.approx(r, rel=1e-9)
    # and it is invariant to rigid motion
    q, _ = np.linalg.qr(np.random.default_rng(0).normal(size=(3, 3)))
    assert float(radius_of_gyration((v @ q + 17.0)[None])[0]) == pytest.approx(r, rel=1e-9)


@pytest.mark.unit
def test_native_contacts_are_one_on_the_native_and_fall_as_it_expands():
    rng = np.random.default_rng(0)
    native = rng.normal(size=(20, 3)) * 5.0
    pairs = contact_map_pairs(native, cutoff=8.0, min_sep=3)
    assert len(pairs) > 0
    assert (np.abs(pairs[:, 0] - pairs[:, 1]) >= 3).all(), "near-neighbours must be excluded"

    q_native = float(native_contact_fraction(native[None], native, pairs)[0])
    q_expanded = float(native_contact_fraction((native * 2.0)[None], native, pairs)[0])
    assert 0.9 < q_native <= 1.0
    assert q_expanded < 0.2


@pytest.mark.unit
def test_free_energy_is_zero_at_the_mode_and_rises_away():
    x = np.random.default_rng(0).normal(size=200000)
    edges = np.linspace(-4, 4, 41)
    f, p = free_energy_profile(x, edges)
    assert f.min() == pytest.approx(0.0)
    centre = np.argmin(np.abs(0.5 * (edges[1:] + edges[:-1])))
    assert f[centre] < f[0] and f[centre] < f[-1]
    assert p.sum() == pytest.approx(1.0, abs=1e-9)


@pytest.mark.unit
def test_identical_distributions_are_not_significant():
    """Two halves of one sample must never be called a discrepancy."""
    x = np.random.default_rng(0).normal(size=20000)
    out = distribution_discrepancy(x[:10000], x[10000:], n_blocks=8)
    assert not out["significant"]
    assert out["excess_over_noise"] < 3.0


@pytest.mark.unit
def test_a_clearly_shifted_distribution_is_significant():
    rng = np.random.default_rng(0)
    md = rng.normal(size=20000)
    model = rng.normal(size=20000) + 1.5
    out = distribution_discrepancy(md, model, n_blocks=8)
    assert out["significant"]
    assert out["js_model_vs_md"] > out["js_md_self_max"]
    assert out["max_free_energy_gap_kJ"] > 0


@pytest.mark.unit
def test_the_noise_floor_grows_as_md_sampling_shrinks():
    """The verdict must depend on how well MD itself is determined."""
    rng = np.random.default_rng(0)
    model = rng.normal(size=20000) + 0.15
    floors = []
    for n in (400, 4000, 40000):
        out = distribution_discrepancy(rng.normal(size=n), model, n_blocks=8)
        floors.append(out["js_md_self_max"])
    assert floors[0] > floors[1] > floors[2], "less MD data must mean a higher floor"


@pytest.mark.unit
def test_profiles_are_returned_on_a_shared_grid():
    rng = np.random.default_rng(0)
    out = distribution_discrepancy(rng.normal(size=5000), rng.normal(size=5000) + 0.3)
    assert len(out["edges"]) == len(out["f_md"]) + 1
    assert out["f_md"].shape == out["f_model"].shape


@pytest.mark.unit
def test_basin_free_energy_matches_a_known_population():
    """dG = -kT ln(p/(1-p)); check against a constructed population."""
    from md_operator.thermodynamics import KB_KJ, basin_free_energy

    n, p_true = 100000, 0.2
    rng = np.random.default_rng(0)
    x = (rng.random(n) < p_true).astype(float)  # 1 = folded
    out = basin_free_energy(x, threshold=0.5, n_blocks=10)
    expected = -KB_KJ * 325.0 * np.log(p_true / (1 - p_true))
    assert out["population"] == pytest.approx(p_true, abs=0.01)
    assert out["dG_kJ"] == pytest.approx(expected, abs=0.2)
    assert out["dG_sem_kJ"] > 0


@pytest.mark.unit
def test_basin_error_bar_shrinks_with_more_samples():
    """The error bar is the point of this function; it must behave."""
    from md_operator.thermodynamics import basin_free_energy

    rng = np.random.default_rng(0)
    sems = [
        basin_free_energy((rng.random(n) < 0.2).astype(float), threshold=0.5, n_blocks=10)["dG_sem_kJ"]
        for n in (500, 5000, 50000)
    ]
    assert sems[0] > sems[1] > sems[2]


@pytest.mark.unit
def test_basin_handles_an_empty_basin_without_lying():
    from md_operator.thermodynamics import basin_free_energy

    out = basin_free_energy(np.zeros(1000), threshold=0.5, n_blocks=5)
    assert out["population"] == 0.0
    assert np.isnan(out["dG_kJ"]), "an unvisited basin has no finite free energy"
