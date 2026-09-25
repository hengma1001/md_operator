"""Real force-field energies, forces and refinement for generated structures.

Stage 1 of energy guidance (:mod:`md_operator.guidance`) uses a hand-built
steric term, which removes atomic overlap and takes the amber14 energy of a BBA
sample from +97,800 to +6,000 kJ/mol against MD's -5,600. What remains is no
longer sterics: decomposed, the residual gap is bonds +6,123 and angles +2,696
against nonbonded +2,338. Those are stiff, local degrees of freedom, and rather
than hand-build bond and angle terms with guessed weights this module hands the
job to the force field itself, which has all of them with the right relative
strengths.

Two things are needed to make that usable, and both are about what the model
emits versus what a force field expects.

**Hydrogens.** The propagator works on heavy atoms; a force field does not. They
are rebuilt geometrically for each structure by ``Modeller``, which is what it is
for. Copying hydrogen positions from a reference conformation instead puts them
inside other atoms and makes the minimizer either diverge or fall into a
singular minimum at -1e6 kJ/mol -- a mistake worth naming, because the resulting
numbers look like data.

**Conformation.** A free minimization would slide the structure downhill and
destroy the thing being evaluated. Heavy atoms are therefore harmonically
restrained to where the model put them, so refinement repairs local geometry
while leaving the conformation the sampler chose. ``restraint_k`` sets how
firmly; the reported energies always exclude the restraint term.

OpenMM is an optional dependency (``pip install 'md-operator[forcefield]'``) and
is imported lazily, so nothing here is required to train or sample.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

__all__ = ["ForceFieldRefiner", "RefinementResult", "refine_frames"]

#: Energies outside this window (kJ/mol, for a small peptide in implicit
#: solvent) mean the pipeline is broken rather than the structure being bad.
_SANE_KJ = (-1.0e5, 1.0e7)

#: Force group reserved for the positional restraint, so it can be excluded
#: from every reported energy.
_RESTRAINT_GROUP = 31


@dataclass
class RefinementResult:
    """What a refinement did, in the units a reader needs to judge it."""

    xyz: np.ndarray  #: refined heavy-atom coordinates, Angstrom
    energy_before: float  #: kJ/mol, restraint excluded
    energy_after: float
    rmsd_moved: float  #: how far the heavy atoms travelled, Angstrom
    terms_after: dict = field(default_factory=dict)  #: per-force-group breakdown


class ForceFieldRefiner:
    """Evaluate and repair generated structures under a real force field.

    ``pdb`` supplies the topology; its heavy-atom order must match the order the
    model emits, which is the case when both come from the same file via
    :func:`md_operator.data.features.from_pdb`. :meth:`check_atom_order` asserts
    it rather than trusting it.
    """

    def __init__(
        self,
        pdb: str | Path,
        *,
        forcefield=("amber14-all.xml", "implicit/obc2.xml"),
        restraint_k: float = 500.0,
        platform: str = "CPU",
        ph: float = 7.0,
    ) -> None:
        import openmm
        from openmm import app, unit

        self._mm, self._app, self._unit = openmm, app, unit
        self.restraint_k = restraint_k
        self.ph = ph

        pdbfile = app.PDBFile(str(pdb))
        self.forcefield = app.ForceField(*forcefield)
        stripped = app.Modeller(pdbfile.topology, pdbfile.positions)
        stripped.delete([a for a in pdbfile.topology.atoms() if a.element.symbol == "H"])
        self.heavy_topology = stripped.topology
        self.heavy_names = [(a.residue.index, a.name) for a in self.heavy_topology.atoms()]
        self.n_heavy = len(self.heavy_names)
        self._platform = openmm.Platform.getPlatformByName(platform)
        self._ctx = None
        self._restraint = None
        self._heavy_index = None
        self._groups: dict[int, str] = {}
        self._all_atom_topology = None

    # ----------------------------------------------------------------- setup --
    def check_atom_order(self, topology) -> None:
        """Raise unless an mdtraj topology's heavy atoms match this one's order.

        A silent reordering would assign coordinates to the wrong atoms and
        produce energies that are wrong without looking wrong.
        """
        other = [
            (topology.atom(int(i)).residue.index, topology.atom(int(i)).name) for i in topology.select("not element H")
        ]
        if other != self.heavy_names:
            n = sum(1 for a, b in zip(other, self.heavy_names) if a != b)
            raise ValueError(
                f"heavy-atom order differs from the refiner's topology "
                f"({len(other)} vs {self.n_heavy} atoms, {n} positions differ)"
            )

    def _build(self, positions):
        app, mm, unit = self._app, self._mm, self._unit
        system = self.forcefield.createSystem(self._all_atom_topology, nonbondedMethod=app.NoCutoff, constraints=None)
        restraint = mm.CustomExternalForce("k*periodicdistance(x,y,z,x0,y0,z0)^2")
        restraint.addGlobalParameter("k", self.restraint_k * unit.kilojoule_per_mole / unit.nanometer**2)
        for p in ("x0", "y0", "z0"):
            restraint.addPerParticleParameter(p)
        for i in self._heavy_index:
            restraint.addParticle(int(i), positions[i].value_in_unit(unit.nanometer))
        restraint.setForceGroup(_RESTRAINT_GROUP)
        system.addForce(restraint)

        # one group per force, so energies can be reported per term and the
        # restraint excluded from all of them
        self._groups = {}
        for f in system.getForces():
            if f.getForceGroup() == _RESTRAINT_GROUP:
                continue
            group = len(self._groups)
            if group >= _RESTRAINT_GROUP:
                raise RuntimeError(f"too many forces to give each its own group below {_RESTRAINT_GROUP}")
            f.setForceGroup(group)
            self._groups[group] = type(f).__name__
        self._restraint = restraint
        self._ctx = mm.Context(system, mm.VerletIntegrator(1.0 * unit.femtosecond), self._platform)

    def _prepare(self, heavy_xyz: np.ndarray):
        """Rebuild hydrogens for this conformation and load it into a context."""
        app, mm, unit = self._app, self._mm, self._unit
        if heavy_xyz.shape != (self.n_heavy, 3):
            raise ValueError(f"expected [{self.n_heavy}, 3] heavy-atom coordinates, got {heavy_xyz.shape}")
        pos = [mm.Vec3(*map(float, r)) for r in np.asarray(heavy_xyz) * 0.1] * unit.nanometer
        modeller = app.Modeller(self.heavy_topology, pos)
        modeller.addHydrogens(self.forcefield, pH=self.ph)
        if self._ctx is None:
            self._all_atom_topology = modeller.topology
            self._heavy_index = np.array(
                [i for i, a in enumerate(modeller.topology.atoms()) if a.element.symbol != "H"]
            )
            self._build(modeller.positions)
        else:
            for n, i in enumerate(self._heavy_index):
                self._restraint.setParticleParameters(n, int(i), modeller.positions[i].value_in_unit(unit.nanometer))
            self._restraint.updateParametersInContext(self._ctx)
        self._ctx.setPositions(modeller.positions)

    # ------------------------------------------------------------- measuring --
    def _energy(self) -> float:
        groups = set(self._groups) - {_RESTRAINT_GROUP}
        state = self._ctx.getState(getEnergy=True, groups=groups)
        return float(state.getPotentialEnergy().value_in_unit(self._unit.kilojoule_per_mole))

    def _terms(self) -> dict:
        out = {}
        for g, name in self._groups.items():
            if g == _RESTRAINT_GROUP:
                continue
            e = self._ctx.getState(getEnergy=True, groups={g}).getPotentialEnergy()
            out[name] = float(e.value_in_unit(self._unit.kilojoule_per_mole))
        return out

    def energy(self, heavy_xyz: np.ndarray, *, terms: bool = False):
        """Single-point energy with hydrogens rebuilt, restraint excluded."""
        self._prepare(np.asarray(heavy_xyz, dtype=np.float64))
        e = self._energy()
        self._guard(e)
        return (e, self._terms()) if terms else e

    def forces(self, heavy_xyz: np.ndarray) -> np.ndarray:
        """``[n_heavy, 3]`` forces in kJ/mol/Angstrom, restraint excluded.

        This is the gradient a guidance step would follow. Hydrogens are rebuilt
        geometrically rather than relaxed, so these are approximate -- good
        enough to point downhill, not a substitute for :meth:`refine`.
        """
        self._prepare(np.asarray(heavy_xyz, dtype=np.float64))
        groups = set(self._groups) - {_RESTRAINT_GROUP}
        f = self._ctx.getState(getForces=True, groups=groups).getForces(asNumpy=True)
        f = f.value_in_unit(self._unit.kilojoule_per_mole / self._unit.nanometer)
        return np.asarray(f)[self._heavy_index] * 0.1  # per nm -> per Angstrom

    # ------------------------------------------------------------- refining --
    def refine(self, heavy_xyz: np.ndarray, *, steps: int = 200, tolerance: float = 5.0) -> RefinementResult:
        """Relax local geometry with heavy atoms restrained to where they were."""
        heavy_xyz = np.asarray(heavy_xyz, dtype=np.float64)
        self._prepare(heavy_xyz)
        before = self._energy()
        self._mm.LocalEnergyMinimizer.minimize(self._ctx, tolerance, steps)
        state = self._ctx.getState(getPositions=True)
        pos = state.getPositions(asNumpy=True).value_in_unit(self._unit.angstrom)
        out = np.asarray(pos)[self._heavy_index]
        after = self._energy()
        self._guard(after)
        return RefinementResult(
            xyz=out,
            energy_before=before,
            energy_after=after,
            rmsd_moved=float(np.sqrt(((out - heavy_xyz) ** 2).sum(-1).mean())),
            terms_after=self._terms(),
        )

    @staticmethod
    def _guard(energy: float) -> None:
        if not np.isfinite(energy) or not _SANE_KJ[0] < energy < _SANE_KJ[1]:
            raise RuntimeError(
                f"energy {energy:.3e} kJ/mol is outside anything physically possible -- "
                "the pipeline is wrong (atom order, units, or hydrogen placement), not the structure"
            )


def refine_frames(
    refiner: ForceFieldRefiner,
    frames,
    *,
    steps: int = 400,
    on_error: str = "keep",
) -> dict:
    """Refine a ``[N, A, 3]`` batch, reporting what succeeded.

    Refinement costs seconds per frame, so this belongs after generation rather
    than inside the sampling loop -- refine the frames you keep, not every ODE
    step.

    A structure can be too broken to recover: the minimizer diverges and the
    sanity guard rejects it. That is a *result*, not an inconvenience, and is
    counted rather than hidden. On unguided samples roughly one frame in six
    fails this way; with steric guidance upstream, none do. ``on_error="keep"``
    passes the original coordinates through so the batch stays aligned with its
    source; ``"raise"`` stops instead.
    """
    out, before, after, moved, failed = [], [], [], [], []
    for i, frame in enumerate(np.asarray(frames)):
        try:
            res = refiner.refine(frame, steps=steps)
        except Exception:  # pylint: disable=broad-exception-caught
            if on_error == "raise":
                raise
            failed.append(i)
            out.append(np.asarray(frame))
            continue
        out.append(res.xyz)
        before.append(res.energy_before)
        after.append(res.energy_after)
        moved.append(res.rmsd_moved)
    return {
        "xyz": np.stack(out),
        "energy_before": np.array(before),
        "energy_after": np.array(after),
        "rmsd_moved": np.array(moved),
        "failed": failed,
        "failed_fraction": len(failed) / max(len(out), 1),
    }
