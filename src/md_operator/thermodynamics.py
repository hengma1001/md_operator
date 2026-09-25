"""Is the sampled ensemble the right ensemble?

The metric this replaces -- the fraction of frames below an RMSD cutoff -- was
too poorly determined to steer anything. On BBA it put the model 1.8 sigma from
MD, on a coordinate where MD itself ranges from 0% to 27% between blocks of the
same trajectory. A difference that cannot be resolved cannot be optimized
against.

What is needed instead is a comparison of *distributions* along a coordinate the
simulation samples densely, judged against the only honest yardstick: **how far
MD disagrees with itself**. Two blocks of the same trajectory differ by some
amount purely from finite sampling; a model is only demonstrably wrong when it
differs by more than that. Every function here reports that floor alongside the
number, because the number alone means nothing.

Two collective variables, both standard for a folder and both computed on
C-alpha atoms so that correspondence with an experimental structure is by
residue order and therefore unambiguous:

* radius of gyration -- compactness, and well-determined per frame.
* fraction of native contacts (Q) -- how much of the fold is formed, using the
  smooth Best-Hummer switching function rather than a hard cutoff.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "basin_free_energy",
    "contact_map_pairs",
    "distribution_discrepancy",
    "free_energy_profile",
    "native_contact_fraction",
    "radius_of_gyration",
]

#: Boltzmann constant in kJ/mol/K, so free energies come out in kJ/mol.
KB_KJ = 0.008314462618


# ---------------------------------------------------------------------------
# collective variables
# ---------------------------------------------------------------------------


def radius_of_gyration(xyz: np.ndarray) -> np.ndarray:
    """``[N, A, 3]`` -> ``[N]`` radius of gyration, unweighted, in Angstrom."""
    xyz = np.asarray(xyz, dtype=np.float64)
    centred = xyz - xyz.mean(axis=-2, keepdims=True)
    return np.sqrt((centred**2).sum(-1).mean(-1))


def contact_map_pairs(native: np.ndarray, *, cutoff: float = 8.0, min_sep: int = 3) -> np.ndarray:
    """Residue pairs in contact in the native structure, as ``[n_pairs, 2]``.

    ``min_sep`` drops near-neighbours along the chain, which are in contact in
    any conformation and so carry no information about whether the fold is
    formed.
    """
    native = np.asarray(native, dtype=np.float64)
    d = np.linalg.norm(native[:, None, :] - native[None, :, :], axis=-1)
    sep = np.abs(np.arange(len(native))[:, None] - np.arange(len(native))[None, :])
    i, j = np.nonzero((d < cutoff) & (sep >= min_sep) & (np.triu(np.ones_like(d), 1) > 0))
    return np.stack([i, j], axis=-1)


def native_contact_fraction(
    xyz: np.ndarray,
    native: np.ndarray,
    pairs: np.ndarray,
    *,
    beta: float = 5.0,
    lam: float = 1.8,
) -> np.ndarray:
    """Best-Hummer Q: ``[N, R, 3]`` C-alpha coordinates -> ``[N]`` in ``[0, 1]``.

    Each native contact contributes a smooth switch that is ~1 when the pair is
    at or below its native separation and decays as it opens, rather than a hard
    cutoff that would make Q jump on thermal noise.
    """
    xyz = np.asarray(xyz, dtype=np.float64)
    native = np.asarray(native, dtype=np.float64)
    i, j = pairs[:, 0], pairs[:, 1]
    r0 = np.linalg.norm(native[i] - native[j], axis=-1)
    r = np.linalg.norm(xyz[:, i, :] - xyz[:, j, :], axis=-1)
    return 1.0 / (1.0 + np.exp(beta * (r - lam * r0[None, :]))).mean(axis=-1) * 1.0


# ---------------------------------------------------------------------------
# distributions
# ---------------------------------------------------------------------------


def free_energy_profile(values, edges, *, temperature: float = 325.0, floor: float = 1e-6):
    """``F(s) = -kT ln p(s)`` in kJ/mol, shifted so its minimum is zero.

    Empty bins would send the free energy to infinity, so the density is floored;
    ``floor`` therefore sets how high an unvisited bin reports, and comparisons
    should not be read in regions where either side is at the floor.
    """
    counts, _ = np.histogram(np.asarray(values), bins=edges)
    p = counts / max(counts.sum(), 1)
    f = -KB_KJ * temperature * np.log(np.maximum(p, floor))
    return f - f.min(), p


def _jensen_shannon(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> float:
    """Symmetric, bounded in [0, 1] with a base-2 log. 0 means identical."""
    p = p / max(p.sum(), eps)
    q = q / max(q.sum(), eps)
    m = 0.5 * (p + q)

    def _kl(a, b):
        mask = a > 0
        return float((a[mask] * np.log2(a[mask] / np.maximum(b[mask], eps))).sum())

    return 0.5 * _kl(p, m) + 0.5 * _kl(q, m)


def distribution_discrepancy(
    md_values,
    model_values,
    *,
    bins: int = 30,
    n_blocks: int = 8,
    temperature: float = 325.0,
    label: str = "",
) -> dict:
    """Compare a model ensemble against MD along one coordinate.

    Returns the Jensen-Shannon divergence between the two distributions, **and
    the divergence MD shows against itself** when split into ``n_blocks``
    contiguous blocks. The second number is the resolution of the experiment: a
    model whose divergence sits inside that spread is not distinguishable from
    MD along this coordinate, however different the two histograms look.

    ``significant`` is the verdict in one field -- the model's divergence
    exceeding the largest MD-against-MD divergence.
    """
    md_values = np.asarray(md_values, dtype=np.float64)
    model_values = np.asarray(model_values, dtype=np.float64)
    lo = min(md_values.min(), model_values.min())
    hi = max(md_values.max(), model_values.max())
    edges = np.linspace(lo, hi, bins + 1)

    f_md, p_md = free_energy_profile(md_values, edges, temperature=temperature)
    f_model, p_model = free_energy_profile(model_values, edges, temperature=temperature)
    js = _jensen_shannon(p_md, p_model)

    # MD against itself: the noise floor of this comparison
    blocks = np.array_split(md_values, n_blocks)
    self_js = []
    for b in range(len(blocks)):
        rest = np.concatenate([blocks[k] for k in range(len(blocks)) if k != b])
        _, p_b = free_energy_profile(blocks[b], edges, temperature=temperature)
        _, p_rest = free_energy_profile(rest, edges, temperature=temperature)
        self_js.append(_jensen_shannon(p_b, p_rest))
    self_js = np.array(self_js)

    # where both sides have real density, how far apart are the free energies
    both = (p_md > 0) & (p_model > 0)
    max_df = float(np.abs(f_md[both] - f_model[both]).max()) if both.any() else float("nan")

    return {
        "label": label,
        "js_model_vs_md": float(js),
        "js_md_self_median": float(np.median(self_js)),
        "js_md_self_max": float(self_js.max()),
        "significant": bool(js > self_js.max()),
        "excess_over_noise": float(js / max(self_js.max(), 1e-12)),
        "max_free_energy_gap_kJ": max_df,
        "md_mean": float(md_values.mean()),
        "model_mean": float(model_values.mean()),
        "edges": edges,
        "f_md": f_md,
        "f_model": f_model,
    }


def basin_free_energy(
    values,
    *,
    threshold: float,
    n_blocks: int = 10,
    temperature: float = 325.0,
    above_is_folded: bool = True,
) -> dict:
    """Free energy of one basin relative to the other, with a block error bar.

    A divergence between two histograms is dominated by wherever the density
    is, which for a marginally stable folder is the unfolded state. The
    quantity of physical interest is the opposite: the population of the rare
    folded basin, and therefore ``dG = -kT ln(P_folded / P_unfolded)``.

    Reported with an error bar from splitting the series into ``n_blocks``
    contiguous blocks, because on this kind of trajectory that error is large
    and quoting the ratio without it is how a three-fold population difference
    gets mistaken for a finding.
    """
    values = np.asarray(values, dtype=np.float64)

    def _dg(sample):
        folded = (sample > threshold) if above_is_folded else (sample < threshold)
        p = folded.mean()
        if p <= 0.0 or p >= 1.0:
            return np.nan
        return -KB_KJ * temperature * np.log(p / (1.0 - p))

    blocks = [b for b in np.array_split(values, n_blocks) if len(b)]
    per_block = np.array([_dg(b) for b in blocks], dtype=np.float64)
    good = per_block[np.isfinite(per_block)]
    folded = (values > threshold) if above_is_folded else (values < threshold)
    return {
        "population": float(folded.mean()),
        "dG_kJ": _dg(values),
        "dG_sem_kJ": float(good.std(ddof=1) / np.sqrt(len(good))) if len(good) > 1 else float("nan"),
        "n_blocks_usable": int(len(good)),
        "n_samples": int(len(values)),
    }
