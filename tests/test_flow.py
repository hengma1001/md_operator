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
def test_churn_adds_diversity_without_breaking_the_sample(model, system):
    """Karras churn is the opt-in stochastic mode; it must stay finite and differ."""
    flow = FlowOperator(model)
    state = torch.randn(1, system.num_atoms, 6)
    kw = dict(lag_ps=torch.tensor([10.0]), steps=4, sampler="euler")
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
def test_return_trace_reports_one_estimate_per_step(model, system):
    flow = FlowOperator(model)
    _, trace = flow.sample(
        system, torch.randn(1, system.num_atoms, 6), lag_ps=torch.tensor([1.0]), steps=5, return_trace=True
    )
    assert len(trace) == 5
    assert all(t.shape == (1, system.num_atoms, 3) for t in trace)
