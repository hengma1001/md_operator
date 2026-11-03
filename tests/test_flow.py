"""Flow-matching algebra and the sampler's schedule."""

from __future__ import annotations

import math

import pytest
import torch

from md_operator.model.flow import (
    FlowOperator,
    karras_sigmas,
    sample_flow_time,
    sigma_to_t,
    t_to_sigma,
    velocity_from_y0,
    y0_from_velocity,
)


@pytest.mark.unit
def test_time_and_noise_are_inverses():
    t = torch.linspace(0.01, 0.99, 25)
    assert torch.allclose(sigma_to_t(t_to_sigma(t)), t, atol=1e-6)


@pytest.mark.unit
def test_velocity_and_x0_are_inverses():
    y_t = torch.randn(4, 9, 3)
    y0 = torch.randn(4, 9, 3)
    t = torch.rand(4) * 0.8 + 0.1
    v = velocity_from_y0(y_t, y0, t)
    assert torch.allclose(y0_from_velocity(y_t, v, t), y0, atol=1e-5)


@pytest.mark.unit
def test_logitnormal_times_sit_on_the_edm_noise_band():
    """The ln(sigma_data) shift is load-bearing; this is the test that catches it."""
    sigma_data, p_mean = 4.0, -1.2
    _, sigma = sample_flow_time(20000, sigma_data=sigma_data, p_mean=p_mean, p_std=1.5)
    # EDM draws sigma = sigma_data * exp(N(p_mean, p_std)), so the median is
    # sigma_data * exp(p_mean). Without the shift it would be exp(p_mean) alone.
    assert math.isclose(float(sigma.median()), sigma_data * math.exp(p_mean), rel_tol=0.1)


@pytest.mark.unit
def test_uniform_time_distribution_covers_the_path():
    t, _ = sample_flow_time(5000, time_dist="uniform")
    assert 0.45 < float(t.mean()) < 0.55
    assert float(t.min()) < 0.05 and float(t.max()) > 0.95


@pytest.mark.unit
def test_unknown_time_distribution_is_rejected():
    with pytest.raises(ValueError, match="unknown time_dist"):
        sample_flow_time(4, time_dist="cosine")


@pytest.mark.unit
def test_karras_schedule_spans_its_endpoints_monotonically():
    sig = karras_sigmas(20, sigma_max=16.0, sigma_min=1e-3)
    assert sig.shape == (21,)
    assert math.isclose(float(sig[0]), 16.0, rel_tol=1e-5)
    assert math.isclose(float(sig[-1]), 1e-3, rel_tol=1e-5)
    assert bool((sig[1:] < sig[:-1]).all())
    # geometric-ish: more than half the steps land above the midpoint in log sigma
    log_mid = 0.5 * (math.log(16.0) + math.log(1e-3))
    assert int((sig.log() > log_mid).sum()) >= 9


@pytest.mark.unit
def test_predict_y0_applies_the_one_minus_t_rescaling(model, system):
    """``D`` consumes ``y_t/(1-t)``; forgetting that is a silent factor error."""
    seen = {}
    flow = FlowOperator(model)

    def spy(y, sigma, **kw):
        seen["y"] = y
        seen["sigma"] = sigma
        seen["kw"] = kw
        return torch.zeros_like(y)

    flow.module = type("Spy", (), {"__call__": staticmethod(spy), "sigma_data": 1.0})()
    y_t = torch.randn(1, system.num_atoms, 3)
    guess = torch.randn_like(y_t)
    t = torch.tensor([0.25])
    flow.predict_y0(y_t, t, system=system, state=None, lag_ps=torch.tensor([1.0]), self_cond=guess)
    assert torch.allclose(seen["y"], y_t / 0.75, atol=1e-6)
    assert torch.allclose(seen["sigma"], torch.tensor([1.0 / 3.0]), atol=1e-6)
    # y0 is the same tensor in both parameterizations, so the self-conditioning
    # estimate must pass through untouched -- rescaling it would be a real bug
    assert torch.equal(seen["kw"]["self_cond"], guess)


@pytest.mark.unit
@pytest.mark.parametrize("sampler", ["euler", "heun"])
def test_sampler_is_reproducible_from_its_seed(model, system, sampler):
    flow = FlowOperator(model)
    state = torch.randn(1, system.num_atoms, 6)
    kw = dict(lag_ps=torch.tensor([10.0]), steps=4, sampler=sampler)
    a = flow.sample(system, state, generator=torch.Generator().manual_seed(3), **kw)
    b = flow.sample(system, state, generator=torch.Generator().manual_seed(3), **kw)
    c = flow.sample(system, state, generator=torch.Generator().manual_seed(4), **kw)
    assert torch.allclose(a, b, atol=1e-6)
    assert not torch.allclose(a, c, atol=1e-3)


@pytest.mark.unit
def test_sampler_rejects_a_state_of_the_wrong_batch(model, system):
    flow = FlowOperator(model)
    with pytest.raises(ValueError, match="call system.expand"):
        flow.sample(system, torch.randn(4, system.num_atoms, 6), lag_ps=torch.tensor([1.0]), steps=2)


@pytest.mark.unit
def test_expanding_a_system_draws_independent_samples(model, system):
    flow = FlowOperator(model)
    many = system.expand(5)
    state = torch.randn(1, system.num_atoms, 6).expand(5, -1, -1)
    out = flow.sample(many, state, lag_ps=torch.full((5,), 10.0), steps=4)
    assert out.shape == (5, system.num_atoms, 3)
    spread = out.std(dim=0).mean()
    assert float(spread) > 1e-3


@pytest.mark.unit
@pytest.mark.parametrize("space", ["sigma", "t"])
def test_churn_adds_diversity_without_breaking_the_sample(model, system, space):
    """Karras churn is the opt-in stochastic mode; it must stay finite and differ.

    In t space the step back up the path is not the same arithmetic -- the state
    is rescaled by ``(1-t_up)/(1-t)`` before the variance is added -- so it needs
    checking separately rather than by analogy.
    """
    flow = FlowOperator(model)
    state = torch.randn(1, system.num_atoms, 6)
    kw = dict(lag_ps=torch.tensor([10.0]), steps=4, sampler="euler", space=space)
    clean = flow.sample(system, state, generator=torch.Generator().manual_seed(0), churn=0.0, **kw)
    noisy = flow.sample(system, state, generator=torch.Generator().manual_seed(0), churn=0.3, **kw)
    assert torch.isfinite(noisy).all()
    assert not torch.allclose(clean, noisy, atol=1e-4)


@pytest.mark.unit
def test_unknown_sampler_is_rejected(model, system):
    flow = FlowOperator(model)
    with pytest.raises(ValueError, match="unknown sampler"):
        flow.sample(system, torch.randn(1, system.num_atoms, 6), lag_ps=torch.tensor([1.0]), sampler="dpm")


@pytest.mark.unit
@pytest.mark.parametrize("space", ["sigma", "t"])
def test_return_trace_reports_one_estimate_per_step(model, system, space):
    flow = FlowOperator(model)
    _, trace = flow.sample(
        system, torch.randn(1, system.num_atoms, 6), lag_ps=torch.tensor([1.0]), steps=5,
        return_trace=True, space=space,
    )
    assert len(trace) == 5
    assert all(t.shape == (1, system.num_atoms, 3) for t in trace)


# ---------------------------------------------------------------------------
# the flow-matching core
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize("sigma_data", [1.0, 4.0, 16.0])
def test_velocity_preconditioning_is_edm_with_the_branch_negated(sigma_data):
    """The claim the whole flow core rests on, checked rather than asserted.

    If this holds, switching the network from predicting ``x0`` to predicting
    the velocity cannot change what it can represent or where it trains to --
    only a sign of its output weights. Any benefit of the change therefore has
    to come from the solver or the objective, never from the parameterization.
    """
    from md_operator.model.flow import velocity_preconditioning

    t = torch.linspace(1e-3, 1 - 1e-3, 64, dtype=torch.float64)
    sigma = t_to_sigma(t)
    _, c_skip_v, c_out_v = velocity_preconditioning(t, sigma_data)
    c_skip_v, c_out_v = c_skip_v.to(torch.float64), c_out_v.to(torch.float64)

    # EDM, as propagator.forward applies it, expressed as coefficients on y_t
    c_in_edm = torch.rsqrt(sigma**2 + sigma_data**2) / (1 - t)
    c_skip_edm = (sigma_data**2 / (sigma_data**2 + sigma**2)) / (1 - t)
    c_out_edm = (sigma_data * sigma) / torch.sqrt(sigma_data**2 + sigma**2)

    c_in_v = (t**2 + sigma_data**2 * (1 - t) ** 2).rsqrt()
    assert torch.allclose(c_in_edm, c_in_v, atol=1e-10), "input preconditioning must already coincide"
    # y0_hat = y_t - t*v_hat, so compare its coefficients against EDM's
    assert torch.allclose(1 - t * c_skip_v, c_skip_edm, atol=1e-10)
    assert torch.allclose(-t * c_out_v, -c_out_edm, atol=1e-10)


@pytest.mark.unit
def test_velocity_preconditioning_gives_the_network_a_unit_variance_target():
    """``c_out`` is chosen so ``Var[F*] = 1`` at every t; that is what makes it
    the *optimal* velocity preconditioning rather than an arbitrary one."""
    from md_operator.model.flow import velocity_preconditioning

    sd = 4.0
    t = torch.linspace(1e-3, 1 - 1e-3, 33, dtype=torch.float64)
    _, c_skip, c_out = velocity_preconditioning(t, sd)
    c_skip, c_out = c_skip.to(torch.float64), c_out.to(torch.float64)
    # F* = (v - c_skip*y_t)/c_out with v = eps - y0 and y_t = (1-t)y0 + t*eps
    a = 1 - c_skip * t  # coefficient on eps
    b = 1 + c_skip * (1 - t)  # coefficient on -y0
    assert torch.allclose((a**2 + sd**2 * b**2) / c_out**2, torch.ones_like(t), atol=1e-9)


@pytest.mark.unit
def test_direct_velocity_matches_the_division_route_and_outlives_it(model, system):
    """Both reach the same velocity; only one survives small ``t``.

    ``(y_t - y0_hat)/t`` divides a difference that is itself vanishing, so its
    relative error grows like ``1/t`` -- and the last steps of a flow ODE are
    exactly where ``t`` is smallest.
    """
    flow = FlowOperator(model)
    state = torch.randn(1, system.num_atoms, 6)
    cond = dict(system=system, state=state, lag_ps=torch.tensor([10.0]))

    errors = {}
    for t_val in (0.5, 1e-4):
        t = torch.tensor([t_val])
        y_t = torch.randn(1, system.num_atoms, 3)
        with torch.no_grad():
            direct = flow.velocity(y_t, t, direct=True, **cond)
            divided = flow.velocity(y_t, t, direct=False, **cond)
        errors[t_val] = float((direct - divided).abs().max() / divided.abs().max())

    assert errors[0.5] < 1e-5, "at moderate t the two must agree to float32 roundoff"
    assert errors[1e-4] > 10 * errors[0.5], "the division route must visibly degrade as t falls"


@pytest.mark.unit
def test_the_two_solver_spaces_converge_to_each_other(model, system):
    """Sigma-space and t-space integrate one ODE, so refining must close the gap.

    This is the test that would catch a sign, a factor of ``(1-t)`` or a
    reversed grid in the flow solver: such a bug leaves a gap that *does not*
    shrink with the step count.
    """
    flow = FlowOperator(model)
    many = system.expand(2)
    state = torch.randn(2, system.num_atoms, 6)
    kw = dict(lag_ps=torch.tensor([10.0]), sampler="heun")

    def gap(steps):
        a = flow.sample(many, state, steps=steps, space="sigma",
                        generator=torch.Generator().manual_seed(0), **kw)
        b = flow.sample(many, state, steps=steps, space="t", schedule="karras",
                        generator=torch.Generator().manual_seed(0), **kw)
        return float((a - b).norm() / a.norm())

    coarse, fine = gap(4), gap(32)
    assert fine < coarse / 4, f"gap did not shrink with refinement: {coarse:.3e} -> {fine:.3e}"


@pytest.mark.unit
@pytest.mark.parametrize("schedule", ["karras", "linear", "shifted"])
def test_flow_time_grids_run_from_noise_to_data_monotonically(schedule):
    from md_operator.model.flow import flow_time_grid

    g = flow_time_grid(16, t_max=0.99, t_min=1e-3, schedule=schedule)
    assert g.numel() == 17
    assert torch.all(g[1:] <= g[:-1]), "a schedule must descend from noise to data"
    assert g[0] <= 0.9999 and g[-1] >= 0.0


@pytest.mark.unit
def test_karras_flow_grid_is_the_sigma_grid_in_disguise():
    """The default schedule exists to be the control: same steps, other variable."""
    from md_operator.model.flow import flow_time_grid

    t_max, t_min = 0.99, 1e-3
    g = flow_time_grid(8, t_max=t_max, t_min=t_min, schedule="karras")
    sigmas = karras_sigmas(8, t_to_sigma(torch.tensor(t_max)), t_to_sigma(torch.tensor(t_min)))
    assert torch.allclose(g, sigma_to_t(sigmas), atol=1e-6)


@pytest.mark.unit
def test_unknown_schedule_and_space_are_rejected(model, system):
    from md_operator.model.flow import flow_time_grid

    with pytest.raises(ValueError, match="schedule"):
        flow_time_grid(4, t_max=0.9, t_min=0.1, schedule="cosine")
    flow = FlowOperator(model)
    with pytest.raises(ValueError, match="space"):
        flow.sample(system, torch.randn(1, system.num_atoms, 6),
                    lag_ps=torch.tensor([1.0]), steps=2, space="angstrom")


@pytest.mark.unit
def test_flow_time_distribution_drops_the_sigma_data_shift():
    """``logitnormal`` is EDM-matched; ``logitnormal_t`` is flow matching's own.

    The difference is one ``ln sigma_data``, and it is the reason the two train
    at different noise levels rather than a cosmetic renaming.
    """
    g = torch.Generator().manual_seed(0)
    edm, _ = sample_flow_time(60000, time_dist="logitnormal", sigma_data=4.0, generator=g)
    g = torch.Generator().manual_seed(0)
    flow, _ = sample_flow_time(60000, time_dist="logitnormal_t", sigma_data=4.0, generator=g)
    g = torch.Generator().manual_seed(0)
    unit, _ = sample_flow_time(60000, time_dist="logitnormal", sigma_data=1.0, generator=g)

    assert torch.allclose(flow, unit, atol=1e-6), "at sigma_data=1 the shift vanishes and they coincide"
    assert float(edm.median()) > float(flow.median()) + 0.2
    assert abs(float(flow.median()) - torch.sigmoid(torch.tensor(-1.2))) < 0.01


@pytest.mark.unit
def test_velocity_weighting_is_literally_the_flow_matching_loss():
    """``weighting="velocity"`` has to equal ``||v_hat - v||^2``, or the name lies."""
    from md_operator.config import MDOperatorConfig
    from md_operator.training.loss import LossConfig, OperatorFlowLoss

    cfg = MDOperatorConfig.small(learned_topology_conditioning=True, sigma_data=4.0)
    loss = OperatorFlowLoss(cfg, LossConfig(weighting="velocity"))

    t = torch.linspace(0.05, 0.95, 16)
    sigma = t_to_sigma(t)
    y0 = torch.randn(16, 5, 3)
    y0_hat = y0 + 0.1 * torch.randn_like(y0)
    eps = torch.randn_like(y0)
    y_t = (1 - t)[:, None, None] * y0 + t[:, None, None] * eps

    v = eps - y0
    v_hat = velocity_from_y0(y_t, y0_hat, t)
    weighted_y0 = loss.noise_weight(sigma, t) * (y0_hat - y0).pow(2).mean(dim=(1, 2))
    assert torch.allclose(weighted_y0, (v_hat - v).pow(2).mean(dim=(1, 2)), atol=1e-4)


@pytest.mark.unit
@pytest.mark.parametrize("schedule", ["karras", "linear", "shifted"])
def test_every_schedule_actually_reaches_both_ends(schedule):
    """A grid that stops short of ``t_min`` returns a sample that is still noisy.

    ``shifted`` did exactly that: the shift was applied to the times rather than
    to a unit interval, so its last step sat at ``3*t_min/(1+2*t_min)``. The
    symptom was an error that stopped falling as steps were added -- 0.445 A at
    16 steps and 0.518 A at 32, against 0.041 A for the Karras grid.
    """
    from md_operator.model.flow import flow_time_grid

    t_max, t_min = 0.985, 4e-3
    g = flow_time_grid(24, t_max=t_max, t_min=t_min, schedule=schedule)
    assert abs(float(g[0]) - t_max) < 1e-5, "a schedule must start at the noise end it was given"
    assert abs(float(g[-1]) - t_min) < 1e-5, "and must finish at the data end"


@pytest.mark.unit
def test_auto_space_picks_t_at_few_steps_and_sigma_above():
    from md_operator.model.flow import AUTO_T_MAX_STEPS, resolve_space

    assert resolve_space("auto", 4) == "t"
    assert resolve_space("auto", AUTO_T_MAX_STEPS) == "t"
    assert resolve_space("auto", AUTO_T_MAX_STEPS + 1) == "sigma"
    assert resolve_space("sigma", 4) == "sigma" and resolve_space("t", 32) == "t"
    with pytest.raises(ValueError, match="space"):
        resolve_space("angstrom", 4)


@pytest.mark.unit
@pytest.mark.parametrize("steps,space", [(4, "t"), (16, "sigma")])
def test_the_default_space_is_the_resolved_one_exactly(model, system, steps, space):
    """The default must *be* the explicit solver, not merely close to it."""
    flow = FlowOperator(model)
    state = torch.randn(1, system.num_atoms, 6)
    kw = dict(lag_ps=torch.tensor([10.0]), steps=steps)
    default = flow.sample(system, state, generator=torch.Generator().manual_seed(0), **kw)
    explicit = flow.sample(system, state, generator=torch.Generator().manual_seed(0), space=space, **kw)
    assert torch.equal(default, explicit)


class _ExactGaussianDenoiser(torch.nn.Module):
    """The ideal denoiser for ``y0 ~ N(mu, s^2)`` per coordinate.

    With it the probability-flow ODE has a known answer, so any spread left in
    the output belongs to the solver, not the network.
    """

    def __init__(self, mu: float, s: float, sigma_data: float):
        super().__init__()
        self.mu, self.s, self.sigma_data = mu, s, sigma_data
        self.config = type("Cfg", (), {"self_conditioning": False})()

    def forward(self, x, sig, self_cond=None, flow_t=None, return_velocity=False, **kw):
        sig, x = sig.view(-1, 1, 1).double(), x.double()
        y0 = self.mu + self.s**2 / (self.s**2 + sig**2) * (x - self.mu)
        if not return_velocity:
            return y0.float()
        t = flow_t.view(-1, 1, 1).double()
        return (((1 - t) * x - y0) / t).float()  # x arrives as y_t / (1 - t)


def _solved_std(system, space, steps, s=3.0):
    flow = FlowOperator(_ExactGaussianDenoiser(mu=0.0, s=s, sigma_data=6.0))
    many = system.expand(1024)
    y = flow.sample(many, torch.zeros(1024, system.num_atoms, 6), lag_ps=torch.tensor([1.0]), steps=steps,
                    space=space, generator=torch.Generator().manual_seed(0))
    return float(y[:, system.ref_mask[0].bool()].double().std()) / s


@pytest.mark.unit
@pytest.mark.parametrize("space", ["sigma", "t"])
def test_both_solvers_reach_the_exact_gaussian_at_convergence(system, space):
    """Agreeing with each other is not enough: both could be wrong the same way."""
    assert abs(_solved_std(system, space, 64) - 1.0) < 0.02


@pytest.mark.unit
def test_few_step_solves_are_biased_in_opposite_directions(system):
    """The 4-step bias behind the rollout over-folding, pinned with an exact denoiser.

    The ``t`` solve under-disperses and the ``sigma`` solve over-disperses. If
    either flips or the gap closes, ``few_step_warning`` and architecture §6.3 are
    out of date.
    """
    from md_operator.model.flow import few_step_warning

    t4, sigma4 = _solved_std(system, "t", 4), _solved_std(system, "sigma", 4)
    assert 0.70 < t4 < 0.90, t4
    assert 1.40 < sigma4 < 2.00, sigma4
    assert "under" in few_step_warning(4) and "over" in few_step_warning(4, "sigma")
    assert few_step_warning(16) is None
