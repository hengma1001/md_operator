"""The evaluation metrics: do they measure what they claim to?

A scoring function that is quietly wrong is worse than none -- it produces
confident numbers about a broken model. These tests feed each metric cases whose
answer is known by construction: a perfect model, a model that ignores its
conditioning, and structures that are correct or deliberately destroyed.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from md_operator.data.features import synthetic_system
from md_operator.evaluation import _bond_deviation, infer_bonds, lag_response


@pytest.mark.unit
def test_infer_bonds_finds_the_backbone_chain(system):
    """The synthetic system is a chain, so consecutive atoms must come out bonded."""
    inferred = infer_bonds(system, in_place=False)
    assert inferred.bonds is not None
    pairs = {tuple(sorted(p)) for p in inferred.bonds[0].tolist()}
    chain = {(i, i + 1) for i in range(system.num_atoms - 1)}
    # the chain spacing is ~2.3 A in the fixture, so widen the window for it
    wide = infer_bonds(system, max_dist=3.0, in_place=False)
    wide_pairs = {tuple(sorted(p)) for p in wide.bonds[0].tolist()}
    assert chain <= wide_pairs, "consecutive chain atoms should be detected as bonded"
    assert pairs <= wide_pairs


@pytest.mark.unit
def test_infer_bonds_records_the_reference_lengths(system):
    inferred = infer_bonds(system, max_dist=3.0, in_place=False)
    i, j = inferred.bonds[0, :, 0], inferred.bonds[0, :, 1]
    expected = torch.linalg.norm(system.reference_xyz[0][i] - system.reference_xyz[0][j], dim=-1)
    assert torch.allclose(inferred.bond_lengths[0], expected, atol=1e-5)
    assert bool(inferred.bond_mask.all())


@pytest.mark.unit
def test_infer_bonds_excludes_masked_atoms():
    sysc = synthetic_system(6, 4, seed=2)
    sysc.ref_mask = sysc.ref_mask.clone()
    sysc.ref_mask[:, -6:] = False
    inferred = infer_bonds(sysc, max_dist=3.0, in_place=False)
    assert int(inferred.bonds.max()) < sysc.num_atoms - 6


@pytest.mark.unit
def test_infer_bonds_needs_a_reference_structure(system):
    system.reference_xyz = None
    with pytest.raises(ValueError, match="reference_xyz"):
        infer_bonds(system)


@pytest.mark.unit
def test_bond_deviation_is_zero_for_the_reference_and_grows_with_distortion(system):
    inferred = infer_bonds(system, max_dist=3.0, in_place=False)
    ref = inferred.reference_xyz
    assert float(_bond_deviation(inferred, ref)) < 1e-4

    # a rigid motion changes no bond length
    rotated = ref @ torch.linalg.qr(torch.randn(3, 3))[0] + 5.0
    assert float(_bond_deviation(inferred, rotated)) < 1e-3

    # uncorrelated noise does
    torch.manual_seed(0)
    small = float(_bond_deviation(inferred, ref + 0.1 * torch.randn_like(ref)))
    large = float(_bond_deviation(inferred, ref + 1.0 * torch.randn_like(ref)))
    assert 0.0 < small < large


@pytest.mark.unit
def test_bond_deviation_separates_correlated_from_uncorrelated_motion(system):
    """The premise of the isotropic control: a coherent move must score better."""
    inferred = infer_bonds(system, max_dist=3.0, in_place=False)
    ref = inferred.reference_xyz
    torch.manual_seed(0)

    # a smooth, spatially correlated displacement field of ~1 A
    direction = torch.randn(1, 1, 3)
    phase = ref[..., 2:3] * 0.3
    coherent = ref + direction * torch.sin(phase)
    scale = 1.0 / torch.sqrt(((coherent - ref) ** 2).sum(-1).mean())
    coherent = ref + (coherent - ref) * scale

    uncorrelated = ref + (1.0 / np.sqrt(3.0)) * torch.randn_like(ref)
    assert float(_bond_deviation(inferred, coherent)) < float(_bond_deviation(inferred, uncorrelated))


@pytest.mark.unit
def test_coverage_subset_restricts_the_rmsd_coordinate(system):
    """The C-alpha path must ignore atoms outside the subset entirely."""
    from md_operator.model.geometry import rigid_align, rmsd

    subset = torch.arange(0, system.num_atoms, 4)
    frames = system.reference_xyz.clone()
    native = frames[:, subset].clone()

    w = torch.ones(1, subset.numel())
    assert float(rmsd(rigid_align(frames[:, subset], native, w), native, w)) < 1e-4

    # perturbing only non-subset atoms must leave the subset RMSD untouched
    outside = torch.tensor([i for i in range(system.num_atoms) if i not in set(subset.tolist())])
    frames[:, outside] += 5.0
    moved = rigid_align(frames[:, subset], native, w)
    assert float(rmsd(moved, native, w)) < 1e-4


@pytest.mark.unit
def test_folded_threshold_is_applied_as_given():
    """A hard-coded threshold would silently mean something different per system."""
    import inspect

    from md_operator.evaluation import conformational_coverage

    params = inspect.signature(conformational_coverage).parameters
    assert "folded_threshold_A" in params
    assert params["folded_threshold_A"].default == 3.0
    assert "subset" in params


def test_lag_response_reports_interval_covering_the_point_estimate():
    """The response ratio needs an error bar; check it is one, and is honest."""
    rng = np.random.default_rng(0)
    steps = [
        {"lag_ns": 1, "md_step_A": 1.0, "model_step_A": 1.0,
         "md_steps_A": rng.normal(1.0, 0.1, 64), "model_steps_A": rng.normal(1.0, 0.1, 64)},
        {"lag_ns": 100, "md_step_A": 3.0, "model_step_A": 2.0,
         "md_steps_A": rng.normal(3.0, 0.3, 64), "model_steps_A": rng.normal(2.0, 0.2, 64)},
    ]
    for row in steps:
        row["md_step_A"] = float(row["md_steps_A"].mean())
        row["model_step_A"] = float(row["model_steps_A"].mean())

    out = lag_response(steps, n_boot=2000)

    assert out["n_starts"] == 64
    for key in ("model", "md", "fraction"):
        lo, hi = out[f"{key}_ci"]
        assert lo < hi, f"{key} interval is degenerate"
        assert lo <= out[key] <= hi, f"{key} point estimate outside its own interval"


def _synthetic_steps(md_long, model_long, seed=0, n=64):
    rng = np.random.default_rng(seed)
    steps = [
        {"lag_ns": 1, "md_steps_A": rng.normal(1.0, 0.1, n), "model_steps_A": rng.normal(1.0, 0.1, n)},
        {
            "lag_ns": 100,
            "md_steps_A": rng.normal(md_long, 0.1 * md_long, n),
            "model_steps_A": rng.normal(model_long, 0.1 * model_long, n),
        },
    ]
    for row in steps:
        row["md_step_A"] = float(row["md_steps_A"].mean())
        row["model_step_A"] = float(row["model_steps_A"].mean())
    return steps


def test_fraction_interval_blows_up_when_md_barely_responds():
    """``(model - 1) / (md - 1)`` is unmeasurable when MD's own response is weak.

    This is what made an 8-start Chignolin measurement read 8% and a 96-start
    one 65%: the denominator is small and noisy, so the quotient is not
    resolved however confident the point estimate looks.
    """
    width = lambda o: o["fraction_ci"][1] - o["fraction_ci"][0]
    strong = lag_response(_synthetic_steps(3.0, 2.0), n_boot=4000)
    weak = lag_response(_synthetic_steps(1.2, 1.15), n_boot=4000)
    assert width(weak) > 5 * width(strong)


def test_lag_response_needs_two_lags():
    with pytest.raises(ValueError, match="two lags"):
        lag_response([{"lag_ns": 1, "md_steps_A": np.ones(4), "model_steps_A": np.ones(4)}])


def _uniform_disp(hist, mags):
    """A displacement field whose per-frame RMS over atoms is exactly ``mags``."""
    out = torch.zeros(len(mags), hist.shape[-2], 3)
    out[..., 0] = torch.as_tensor(mags, dtype=torch.float32)[:, None]
    return hist[:, -1] + out if hist.shape[0] == len(mags) else out


def _patch_branches(monkeypatch, direct_scale, composed_scale, truth=4.0, start_spread=0.08, seed=0):
    """Fake both branches so only their displacement magnitudes differ.

    ``start_spread`` is how much the *typical* step varies between start points,
    as a fraction of ``truth``. It matters: on the real trajectories that
    across-start variation is large (folded and unfolded regions step very
    differently), and it is what sets the noise floor of the pooled
    distribution test. It must never be zero -- that gives MD no variance at
    all, so its self-divergence floor collapses and every comparison reads as
    significant.
    """
    from md_operator import evaluation as ev

    rng = np.random.default_rng(seed)
    shared = {"base": truth}

    def fake_draw(self, system, history, lag_ps, temperature_k, seed):
        mags = rng.normal(shared["base"] * direct_scale, 0.2, self.n_samples)
        return _uniform_disp(history.expand(self.n_samples, *history.shape[1:]), mags)

    def fake_rollout(flow, system, hist, **kw):
        mags = rng.normal(shared["base"] * composed_scale, 0.2, hist.shape[0])
        final = _uniform_disp(hist, mags)

        class _R:
            frames = final.unsqueeze(1).repeat(1, 2, 1, 1)

        return _R()

    def fake_md_reference(source, system, cfg, start, lag, device):
        # one base per start, reproducible, shared with whichever branch runs next
        base = truth
        if start_spread:
            base = float(np.random.default_rng(1000 + start).normal(truth, truth * start_spread))
            base = max(base, 0.2 * truth)
        shared["base"] = base
        n_at = system.ref_mask.shape[1]
        y = torch.zeros(1, n_at, 3)
        y[..., 0] = base
        return torch.zeros(1, 2, n_at, 3), y

    monkeypatch.setattr(ev.Sampler, "draw", fake_draw)
    monkeypatch.setattr("md_operator.rollout.rollout", fake_rollout)
    monkeypatch.setattr(ev, "_md_reference", fake_md_reference)


def test_semigroup_consistency_separates_a_kernel_fault_from_a_composition_fault(monkeypatch, model, system, source):
    """Three comparisons exist to localize a failure, so check that they do.

    A single divergence cannot say whether the long-lag kernel is wrong or
    whether chaining short steps accumulates error. These two cases differ only
    in which branch is biased, and the verdict has to tell them apart.
    """
    from md_operator import evaluation as ev

    def run(direct_scale, composed_scale):
        _patch_branches(monkeypatch, direct_scale, composed_scale)
        sampler = ev.Sampler(model=model, device="cpu", n_samples=48, ode_steps=2)
        return ev.semigroup_consistency(sampler, system, source, lag=2, n_starts=6, n_md_starts=64)

    drift = run(1.0, 1.6)
    assert drift["composed_vs_md"]["significant"]
    assert not drift["direct_vs_md"]["significant"]
    assert "composition is what drifts" in drift["verdict"]
    assert drift["composed_over_direct"] > 1.3
    assert not drift["second_moment_consistent"]

    kernel = run(1.6, 1.0)
    assert kernel["direct_vs_md"]["significant"]
    assert not kernel["composed_vs_md"]["significant"]
    assert "prefer chaining short steps" in kernel["verdict"]
    assert kernel["composed_over_direct"] < 0.8


def test_semigroup_consistency_passes_when_both_branches_agree(monkeypatch, model, system, source):
    from md_operator import evaluation as ev

    _patch_branches(monkeypatch, 1.0, 1.0)
    sampler = ev.Sampler(model=model, device="cpu", n_samples=48, ode_steps=2)
    out = ev.semigroup_consistency(sampler, system, source, lag=2, n_starts=6, n_md_starts=64)

    assert not out["direct_vs_composed"]["significant"]
    assert "semigroup holds" in out["verdict"]
    assert out["second_moment_consistent"]
    lo, hi = out["composed_over_direct_ci"]
    assert lo <= 1.0 <= hi
    assert out["lag_long_ns"] == 2 * out["lag_short_ns"]


def test_semigroup_consistency_rejects_an_absolute_target(model, system, source):
    from md_operator import evaluation as ev

    model.config.target = "absolute"
    sampler = ev.Sampler(model=model, device="cpu", n_samples=4, ode_steps=2)
    with pytest.raises(ValueError, match="displacement parameterization"):
        ev.semigroup_consistency(sampler, system, source, lag=2)


def test_semigroup_consistency_rejects_a_lag_it_cannot_use(model, system, source):
    from md_operator import evaluation as ev

    sampler = ev.Sampler(model=model, device="cpu", n_samples=4, ode_steps=2)
    with pytest.raises(ValueError, match="at least 1 frame"):
        ev.semigroup_consistency(sampler, system, source, lag=0)
    with pytest.raises(ValueError, match="no usable starts"):
        ev.semigroup_consistency(sampler, system, source, lag=source.num_frames)


def test_semigroup_consistency_runs_against_the_real_sampler(model, system, source):
    """Unmocked, end to end, on the toy model.

    The tests above fake both branches to control the statistics, so none of
    them would notice a wrong keyword reaching ``rollout`` or ``flow.sample``.
    This one is slow and asserts almost nothing about the numbers -- it exists
    to keep the real call path honest.
    """
    from md_operator.evaluation import Sampler, semigroup_consistency

    sampler = Sampler(model=model, device="cpu", n_samples=3, ode_steps=2)
    out = semigroup_consistency(sampler, system, source, lag=2, n_starts=2, n_md_starts=32)

    for key in ("direct_mean_A", "composed_mean_A", "md_mean_A", "composed_over_direct"):
        assert np.isfinite(out[key]), f"{key} is not finite"
    assert out["n_starts"] == 2
    assert out["n_samples"] == 3
    assert out["verdict"]
    for cmp_key in ("direct_vs_md", "composed_vs_md", "direct_vs_composed"):
        c = out[cmp_key]
        assert np.isfinite(c["js"]) and c["js"] >= 0.0
        assert np.isfinite(c["noise_floor"])


def test_semigroup_second_moment_catches_what_the_distribution_test_misses(monkeypatch, model, system, source):
    """Why ``verdict`` reads the second moment first.

    A 10% shift in the mean step is real and consistent, and with a realistic
    across-start spread it sits inside the noise floor of a Jensen-Shannon
    divergence over pooled displacement magnitudes. This is exactly the
    configuration measured on both trained systems -- "distributions agree,
    second moments do not" -- so pin it, because a verdict reading only the
    distribution test would have called that a pass.
    """
    from md_operator import evaluation as ev

    _patch_branches(monkeypatch, 1.0, 1.10, start_spread=0.35)
    sampler = ev.Sampler(model=model, device="cpu", n_samples=48, ode_steps=2)
    out = ev.semigroup_consistency(sampler, system, source, lag=2, n_starts=12, n_md_starts=256)

    assert not out["direct_vs_composed"]["significant"], "the weak test should miss this"
    assert not out["second_moment_consistent"], "the sharp test should catch it"
    assert "semigroup violated" in out["verdict"], "the verdict must follow the sharp test"


def test_metrics_ask_the_model_for_the_lag_they_compare_against(monkeypatch, model, system, source):
    """``lag`` is in frames; the model wants picoseconds. The factor is the source's.

    Four metrics hardcoded ``lag * 1000.0``, which is right only when frames are
    1 ns apart. On the 200 ps folding trajectories that asked the model for a
    step five times longer than the MD displacement it was then compared to,
    which inflated every short-lag model step and flattened the lag response.
    """
    from md_operator import evaluation as ev

    assert source.frame_interval_ps != 1000.0, "the fixture must not hide the bug"
    seen = []

    def spy(self, system, history, lag_ps, temperature_k, seed):
        seen.append(lag_ps)
        return history[:, -1].expand(self.n_samples, *history.shape[2:]).clone()

    monkeypatch.setattr(ev.Sampler, "draw", spy)
    sampler = ev.Sampler(model=model, device="cpu", n_samples=2, ode_steps=2)

    lag = 3
    ev.step_size_response(sampler, system, source, lags=[lag], n_starts=2)
    ev.bonded_geometry(sampler, system, source, lag=lag, n_starts=1)
    ev.per_atom_mobility(sampler, system, source, lag=lag, n_starts=1)

    assert seen, "no sampler calls were made"
    expected = lag * source.frame_interval_ps
    assert all(v == expected for v in seen), f"expected {expected} ps, saw {sorted(set(seen))}"


def test_semigroup_consistency_returns_the_raw_values_for_pooling(monkeypatch, model, system, source):
    """A caller scoring disjoint slices must be able to pool, not average ratios.

    On NuG2 the held-out blocks range from 0% to 90% folded, so a per-block
    ratio carries that block's ensemble; pooling the underlying displacements
    is the only way to get a number for the trajectory.
    """
    from md_operator import evaluation as ev

    _patch_branches(monkeypatch, 1.0, 1.2)
    sampler = ev.Sampler(model=model, device="cpu", n_samples=8, ode_steps=2)
    out = ev.semigroup_consistency(sampler, system, source, lag=2, n_starts=4, n_md_starts=32)

    for key in ("direct_values_A", "composed_values_A", "md_values_A"):
        assert key in out, f"{key} missing"
        assert np.asarray(out[key]).ndim == 1 and len(out[key]) > 0

    assert len(out["direct_values_A"]) == out["n_starts"] * out["n_samples"]
    assert np.isclose(np.mean(out["direct_values_A"]), out["direct_mean_A"])
    assert np.isclose(np.mean(out["composed_values_A"]), out["composed_mean_A"])


def test_per_atom_mobility_returns_profiles_that_reproduce_its_own_summary(monkeypatch, model, system, source):
    """Pooling over blocks needs the profiles *and* the weight behind them.

    An RMS profile is not linear in the starts it averages, so a caller
    combining disjoint slices has to weight by the count. Both travel in the
    result, and both must describe the numbers reported alongside them.
    """
    from md_operator import evaluation as ev

    def fake_draw(self, system, history, lag_ps, temperature_k, seed):
        return history[:, -1].expand(self.n_samples, *history.shape[2:]) + 0.3 * torch.randn(
            self.n_samples, *history.shape[2:], generator=torch.Generator().manual_seed(seed)
        )

    monkeypatch.setattr(ev.Sampler, "draw", fake_draw)
    sampler = ev.Sampler(model=model, device="cpu", n_samples=4, ode_steps=2)
    out = ev.per_atom_mobility(sampler, system, source, lag=2, n_starts=5)

    md_p = np.asarray(out["md_profile_A"])
    model_p = np.asarray(out["model_profile_A"])
    n_real = int(system.ref_mask[0].sum())
    assert md_p.shape == model_p.shape == (n_real,)
    assert out["n_starts_used"] == 5
    assert np.isclose(np.corrcoef(md_p, model_p)[0, 1], out["mobility_pearson"])
    assert np.isclose(md_p.std() / md_p.mean(), out["md_mobility_spread"])
    assert np.isclose(model_p.std() / model_p.mean(), out["model_mobility_spread"])


def test_steric_clashes_returns_the_per_frame_contacts_behind_its_fractions(monkeypatch, model, system, source):
    """Eight small clashing fractions do not average into the pooled one.

    The fraction is over frames, and the blocks hold different numbers of them,
    so the frames themselves have to come back.
    """
    from md_operator import evaluation as ev

    def fake_draw(self, system, history, lag_ps, temperature_k, seed):
        return history[:, -1].expand(self.n_samples, *history.shape[2:]).clone()

    monkeypatch.setattr(ev.Sampler, "draw", fake_draw)
    sampler = ev.Sampler(model=model, device="cpu", n_samples=3, ode_steps=2)
    out = ev.steric_clashes(sampler, system, source, lag=2, n_starts=4)

    md_w = np.asarray(out["md_worst_A"])
    model_w = np.asarray(out["model_worst_A"])
    assert md_w.ndim == model_w.ndim == 1 and len(model_w) == 4 * 3
    assert np.isclose(np.median(md_w), out["md_worst_contact_A"])
    assert np.isclose(np.median(model_w), out["model_worst_contact_A"])
    assert np.isclose((md_w < out["contact_A"]).mean(), out["md_clashing_fraction"])
    assert np.isclose((model_w < out["contact_A"]).mean(), out["model_clashing_fraction"])


def test_conformational_coverage_returns_both_rmsd_populations(monkeypatch, model, system, source):
    """The p1-p99 band is a property of the reference ensemble, not of a slice.

    On NuG2 two held-out blocks never fold at all, so a band taken from one of
    them describes that block rather than the landscape. Pooling needs MD's own
    RMSDs back, not the percentiles already taken from them.
    """
    from md_operator import evaluation as ev

    n_replicas, n_steps = 3, 6

    def fake_rollout(flow, sysc, hist, **kw):
        g = torch.Generator().manual_seed(0)
        frames = hist[:, -1:].repeat(1, n_steps, 1, 1) + 0.2 * torch.randn(
            n_replicas, n_steps, hist.shape[2], 3, generator=g
        )

        class _R:
            pass

        r = _R()
        r.frames = frames
        return r

    monkeypatch.setattr(ev, "rollout", fake_rollout)
    sampler = ev.Sampler(model=model, device="cpu", n_samples=2, ode_steps=2)
    subset = torch.arange(0, system.num_atoms, 4)
    native = torch.from_numpy(np.array(source.coords[0], dtype=np.float32))[subset].unsqueeze(0)
    out = ev.conformational_coverage(
        sampler, system, source, native=native, subset=subset, lag=2,
        n_steps=n_steps, n_replicas=n_replicas, n_md_frames=120, burn_in=2,
    )

    md_r = np.asarray(out["md_rmsd_A"])
    model_r = np.asarray(out["model_rmsd_A"])
    assert len(md_r) == 120
    assert len(model_r) == n_replicas * (n_steps - 2), "burn-in must be reflected in what comes back"
    lo, hi = np.percentile(md_r, [1, 99])
    assert np.isclose(lo, out["md_rmsd_p1_A"]) and np.isclose(hi, out["md_rmsd_p99_A"])
    assert np.isclose(((model_r >= lo) & (model_r <= hi)).mean(), out["overlap_fraction"])
    assert np.isclose((md_r < out["folded_threshold_A"]).mean(), out["md_folded_fraction"])
    assert np.isclose((model_r < out["folded_threshold_A"]).mean(), out["model_folded_fraction"])


@pytest.mark.unit
def test_bootstrap_helpers_are_reproducible_and_cover_the_truth():
    """Two scripts share these now, so a silent change of seed semantics would
    move published intervals without moving any number they describe."""
    from md_operator.evaluation import bootstrap_mean, percentile_ci

    rng = np.random.default_rng(3)
    values = rng.normal(5.0, 2.0, 400)
    a = bootstrap_mean(values, n_boot=4000, seed=11)
    b = bootstrap_mean(values, n_boot=4000, seed=11)
    assert np.array_equal(a, b), "the same seed must give the same interval"
    assert not np.array_equal(a, bootstrap_mean(values, n_boot=4000, seed=12))

    lo, hi = percentile_ci(a)
    assert lo < values.mean() < hi
    # the standard error of a 400-sample mean at sd 2 is 0.1, so a 95% interval
    # is about +-0.2 wide on each side
    assert 0.3 < hi - lo < 0.5
    tight = percentile_ci(a, level=50.0)
    assert hi - lo > tight[1] - tight[0]


@pytest.mark.unit
def test_sampler_forwards_the_solver_choice(monkeypatch, model, system):
    """A CLI flag that reaches nothing is worse than no flag.

    ``--space t`` has to arrive at ``FlowOperator.sample``; if it is dropped on
    the way the evaluation silently scores the sigma-space solver and reports it
    as the flow one.
    """
    from md_operator import evaluation as ev

    seen = {}

    def spy(self, system, state, **kw):
        seen.update(kw)
        return state.new_zeros(state.shape[0], system.ref_pos.shape[1], 3)

    monkeypatch.setattr(ev.FlowOperator, "sample", spy)
    smp = ev.Sampler(model=model, device="cpu", n_samples=2, ode_steps=3,
                     space="t", schedule="shifted")
    history = torch.randn(1, model.config.history_len, system.num_atoms, 3)
    smp.draw(system, history, lag_ps=10.0, temperature_k=300.0, seed=0)

    assert seen.get("space") == "t", f"space was not forwarded: {sorted(seen)}"
    assert seen.get("schedule") == "shifted"
    assert seen.get("steps") == 3


@pytest.mark.unit
def test_every_rollout_endpoint_forwards_the_solver_choice(monkeypatch, model, system, source):
    """Not just ``draw``: the endpoints that roll out must use the same solver.

    They once passed ``steps`` and ``sampler`` but not ``space``, so under the
    ``"auto"`` default an explicit ``--space sigma`` at 4 steps scored coverage
    and rollout drift with t, and semigroup composed a t-space chain against a
    sigma-space direct step.
    """
    from md_operator import evaluation as ev

    spaces, real = [], ev.FlowOperator.sample

    def spy(self, *args, **kw):
        spaces.append((kw.get("space"), kw.get("schedule")))
        return real(self, *args, **kw)

    monkeypatch.setattr(ev.FlowOperator, "sample", spy)
    smp = ev.Sampler(model=model, device="cpu", n_samples=2, ode_steps=2, space="sigma", schedule="shifted")
    ev.semigroup_consistency(smp, system, source, lag=2, n_starts=2, n_md_starts=32)
    ev.rollout_stability(smp, system, source, lag=2, n_steps=2, n_replicas=2)
    native = torch.as_tensor(np.asarray(source.coords[0]), dtype=torch.float32)
    ev.conformational_coverage(smp, system, source, native=native, lag=2, n_steps=3, burn_in=1, n_replicas=2)
    assert spaces and set(spaces) == {("sigma", "shifted")}, f"solver choice lost on the way: {set(spaces)}"


def _eval_atlas():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "examples" / "eval_atlas.py"
    spec = importlib.util.spec_from_file_location("eval_atlas", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.unit
def test_matched_rmsf_pools_one_replica_per_md_run():
    """Model RMSF is pooled in sets of MD's run count, then averaged over sets."""
    import numpy as np

    ev = _eval_atlas()
    rng = np.random.default_rng(0)
    base = rng.normal(size=(12, 3)) * 5
    frames = base + rng.normal(size=(6, 20, 12, 3))  # 6 replicas, 3 MD runs -> 2 sets
    mean, sets = ev.matched_rmsf(frames, 3)
    assert sets.shape == (2, 12)
    np.testing.assert_allclose(sets[0], ev.rmsf(frames[:3].reshape(-1, 12, 3)))
    np.testing.assert_allclose(mean, sets.mean(0))
    with pytest.raises(ValueError, match="multiple"):
        ev.matched_rmsf(frames[:5], 3)


@pytest.mark.unit
def test_pooling_more_trajectories_inflates_rmsf():
    """Why the matching matters: replicas that wander to different places look more
    mobile the more of them are pooled, at fixed per-trajectory motion."""
    import numpy as np

    ev = _eval_atlas()
    rng = np.random.default_rng(1)
    base = rng.normal(size=(12, 3)) * 5
    offsets = rng.normal(size=(9, 1, 12, 3)) * 0.8  # each replica settles somewhere slightly different
    frames = base + offsets + rng.normal(size=(9, 30, 12, 3)) * 0.5
    matched, _ = ev.matched_rmsf(frames, 3)
    pooled_all = ev.rmsf(frames.reshape(-1, 12, 3))
    assert pooled_all.mean() > matched.mean()
