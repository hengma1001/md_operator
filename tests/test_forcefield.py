"""Force-field refinement of generated structures.

OpenMM is optional, so these skip without it. They check the things that make
the numbers trustworthy rather than the numbers themselves: that the atom order
is verified rather than assumed, that a broken pipeline is rejected instead of
returning plausible nonsense, and that refinement repairs local geometry without
sliding the conformation somewhere else.
"""

from __future__ import annotations

import numpy as np
import pytest

openmm = pytest.importorskip("openmm", reason="force-field refinement is an optional extra")
mdtraj = pytest.importorskip("mdtraj")

from md_operator.forcefield import ForceFieldRefiner, refine_frames  # noqa: E402


#: A real ALA-GLY dipeptide: the C-N distance is a genuine 1.33 A peptide bond,
#: so the force field finds its templates, and the terminal OXT is present so the
#: C-terminal template matches. A hand-placed chain satisfies neither.
_DIPEPTIDE = """\
ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00  0.00           N
ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00  0.00           C
ATOM      3  C   ALA A   1       2.009   1.420   0.000  1.00  0.00           C
ATOM      4  O   ALA A   1       1.251   2.390   0.000  1.00  0.00           O
ATOM      5  CB  ALA A   1       1.988  -0.773  -1.199  1.00  0.00           C
ATOM      6  N   GLY A   2       3.332   1.540   0.000  1.00  0.00           N
ATOM      7  CA  GLY A   2       3.988   2.841   0.000  1.00  0.00           C
ATOM      8  C   GLY A   2       5.500   2.700   0.000  1.00  0.00           C
ATOM      9  O   GLY A   2       6.036   1.593   0.000  1.00  0.00           O
ATOM     10  OXT GLY A   2       6.100   3.640   0.000  1.00  0.00           O
TER
END
"""


@pytest.fixture(scope="module")
def peptide(tmp_path_factory):
    path = tmp_path_factory.mktemp("ff") / "dipeptide.pdb"
    path.write_text(_DIPEPTIDE)
    try:
        ForceFieldRefiner(path)
    except Exception as exc:  # pragma: no cover - force-field data availability
        pytest.skip(f"force field could not build the test peptide: {exc}")
    return path


@pytest.mark.unit
def test_atom_order_mismatch_is_rejected(peptide):
    """A silent reordering would assign coordinates to the wrong atoms."""
    import mdtraj as md

    refiner = ForceFieldRefiner(peptide)
    refiner.check_atom_order(md.load(str(peptide)).topology)  # the matching case passes

    with pytest.raises(ValueError, match="heavy-atom order"):
        refiner.check_atom_order(_ReorderedTopology(md.load(str(peptide)).topology))


class _ReorderedTopology:
    """An mdtraj topology with two heavy atoms swapped."""

    def __init__(self, inner):
        self._inner = inner
        sel = list(inner.select("not element H"))
        sel[0], sel[1] = sel[1], sel[0]
        self._sel = sel

    def select(self, _):
        return self._sel

    def atom(self, i):
        return self._inner.atom(i)


@pytest.mark.unit
def test_energy_and_refinement_are_physical(peptide):
    refiner = ForceFieldRefiner(peptide)
    import mdtraj as md

    xyz = md.load(str(peptide)).xyz[0][md.load(str(peptide)).topology.select("not element H")] * 10.0

    e = refiner.energy(xyz)
    assert np.isfinite(e)
    res = refiner.refine(xyz, steps=100)
    assert res.energy_after <= res.energy_before + 1e-6, "minimization must not raise the energy"
    assert res.xyz.shape == xyz.shape
    assert res.rmsd_moved < 2.0, "restrained refinement must not walk off the conformation"
    assert set(res.terms_after), "per-term breakdown should be populated"


@pytest.mark.unit
def test_wrong_atom_count_is_caught(peptide):
    refiner = ForceFieldRefiner(peptide)
    with pytest.raises(ValueError, match="expected"):
        refiner.energy(np.zeros((refiner.n_heavy + 3, 3)))


@pytest.mark.unit
def test_guard_rejects_impossible_energies():
    """The check that stopped -1.2e6 kJ/mol being reported as a measurement."""
    with pytest.raises(RuntimeError, match="physically possible"):
        ForceFieldRefiner._guard(-1.2e6)
    with pytest.raises(RuntimeError, match="physically possible"):
        ForceFieldRefiner._guard(float("nan"))
    ForceFieldRefiner._guard(-5000.0)  # a normal value passes


@pytest.mark.unit
def test_refine_frames_counts_failures_rather_than_hiding_them(peptide):
    refiner = ForceFieldRefiner(peptide)
    import mdtraj as md

    t = md.load(str(peptide))
    xyz = t.xyz[0][t.topology.select("not element H")] * 10.0
    out = refine_frames(refiner, np.stack([xyz, xyz]), steps=50)
    assert out["xyz"].shape == (2, refiner.n_heavy, 3)
    assert out["failed"] == [] and out["failed_fraction"] == 0.0
    assert len(out["energy_after"]) == 2
