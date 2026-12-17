"""The objective, and that it actually trains."""

from __future__ import annotations

import pytest
import torch
import numpy as np

from md_operator.config import MDOperatorConfig
from md_operator.data.trajectory import WindowDataset, collate_windows
from md_operator.model import MDPropagator
from md_operator.training import LossConfig, OperatorFlowLoss, TrainConfig, Trainer
from md_operator.training.loss import SemigroupPenalty


def _batch(source, n: int = 4, **ds_kwargs):
    ds = WindowDataset([source], lag_frames_max=20, seed=0, **ds_kwargs)
    return collate_windows([ds[i] for i in range(n)], [source])


@pytest.mark.unit
def test_loss_is_finite_and_reports_its_parts(config, source):
    model = MDPropagator(config)
    loss_fn = OperatorFlowLoss(config, LossConfig(bond_weight=0.1))
    loss, metrics = loss_fn(model, _batch(source))
    assert torch.isfinite(loss)
    assert metrics["loss_flow"] > 0 and "loss_bond" in metrics
    # the reported target scale is the displacement magnitude, which must be
    # in the same ballpark as sigma_data or the noise band is mistuned
    assert 0.05 < metrics["target_scale_A"] < 50.0


@pytest.mark.unit
@pytest.mark.parametrize("weighting", ["edm", "velocity", "uniform"])
def test_every_weighting_produces_a_gradient(config, source, weighting):
    model = MDPropagator(config)
    loss_fn = OperatorFlowLoss(config, LossConfig(weighting=weighting))
    loss, _ = loss_fn(model, _batch(source))
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None and p.grad.abs().sum() > 0]
    assert grads, f"{weighting} weighting produced no gradient anywhere"


@pytest.mark.unit
def test_unknown_weighting_is_rejected():
    with pytest.raises(ValueError, match="weighting must be"):
        LossConfig(weighting="karras")


@pytest.mark.unit
def test_the_history_head_receives_gradient(config, source):
    """If ``state_linear`` never learns, the model is not conditioned on the past."""
    model = MDPropagator(config)
    loss, _ = OperatorFlowLoss(config)(model, _batch(source))
    loss.backward()
    assert model.atom_encoder.state_linear.weight.grad.abs().sum() > 0
    assert model.conditioning.scalars["lag"].proj.weight.grad.abs().sum() > 0


@pytest.mark.unit
def test_loss_falls_when_overfitting_a_single_window(config, source):
    model = MDPropagator(config)
    loss_fn = OperatorFlowLoss(config, LossConfig(self_cond_prob=0.0))
    batch = _batch(source, n=2)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)

    gen = torch.Generator().manual_seed(0)
    before = float(
        torch.stack(
            [loss_fn(model, batch, generator=torch.Generator().manual_seed(k))[0].detach() for k in range(8)]
        ).mean()
    )
    for _ in range(60):
        loss, _ = loss_fn(model, batch, generator=gen)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    after = float(
        torch.stack(
            [loss_fn(model, batch, generator=torch.Generator().manual_seed(k))[0].detach() for k in range(8)]
        ).mean()
    )
    assert after < 0.8 * before, f"loss did not fall: {before:.4f} -> {after:.4f}"


@pytest.mark.unit
def test_trainer_runs_and_its_checkpoint_round_trips(config, source, tmp_path):
    model = MDPropagator(config)
    cfg = TrainConfig(
        steps=6,
        batch_size=2,
        warmup_steps=2,
        log_every=3,
        val_every=1000,
        ckpt_every=1000,
        ema_decay=0.99,
        device="cpu",
        amp_dtype="none",
        out_dir=str(tmp_path),
    )
    ds = WindowDataset([source], lag_frames_max=20, seed=0, samples_per_epoch=32)
    trainer = Trainer(model, ds, cfg, val_dataset=ds)
    summary = trainer.train()
    assert summary["steps"] == 6
    assert (tmp_path / "final.pt").exists()

    restored = Trainer.load_model(tmp_path / "final.pt", device="cpu")
    assert restored.config == config
    assert restored.num_parameters() == model.num_parameters()


@pytest.mark.unit
def test_new_heads_get_their_own_learning_rate(config, source, tmp_path):
    model = MDPropagator(config)
    cfg = TrainConfig(
        steps=1,
        batch_size=2,
        device="cpu",
        amp_dtype="none",
        out_dir=str(tmp_path),
        new_head_lr_multiplier=10.0,
        lr=1e-4,
    )
    trainer = Trainer(model, WindowDataset([source], lag_frames_max=20), cfg)
    assert len(trainer.optimizer.param_groups) == 2
    assert trainer.optimizer.param_groups[1]["lr"] == pytest.approx(1e-3)


@pytest.mark.unit
def test_validation_is_reproducible(config, source, tmp_path):
    model = MDPropagator(config)
    cfg = TrainConfig(steps=1, batch_size=2, val_batches=2, device="cpu", amp_dtype="none", out_dir=str(tmp_path))
    ds = WindowDataset([source], lag_frames_max=20, seed=0, samples_per_epoch=16)
    trainer = Trainer(model, ds, cfg, val_dataset=ds)
    assert trainer.validate() == trainer.validate()


@pytest.mark.unit
def test_named_validation_sets_are_scored_and_logged_apart(config, source, tmp_path):
    """The production mixture folds fast-folder relatives into the validation
    list, where they are ~10% of the draws and are mutants of two proteins. The
    pooled loss alone cannot be read, so they are also scored on their own."""
    model = MDPropagator(config)
    cfg = TrainConfig(steps=1, batch_size=2, val_batches=2, device="cpu", amp_dtype="none", out_dir=str(tmp_path))
    ds = WindowDataset([source], lag_frames_max=20, seed=0, samples_per_epoch=16)
    other = WindowDataset([source], lag_frames_max=5, seed=7, samples_per_epoch=16)
    scores = Trainer(model, ds, cfg, val_dataset=ds, extra_val={"relatives": other}).validate()
    assert "loss" in scores and "relatives/loss" in scores
    # a different lag band and seed: the extra set is really its own pass, not
    # the main one copied under a second name
    assert scores["relatives/loss"] != scores["loss"]
    # and it stays off unless asked for
    assert not any("/" in k for k in Trainer(model, ds, cfg, val_dataset=ds).validate())


@pytest.mark.unit
def test_wandb_is_off_unless_a_project_is_named(config, source, tmp_path, monkeypatch):
    """No project means wandb is never imported, let alone contacted."""
    import builtins

    real_import = builtins.__import__

    def no_wandb(name, *a, **kw):
        if name == "wandb":
            raise AssertionError("wandb was imported with no wandb_project set")
        return real_import(name, *a, **kw)

    monkeypatch.setattr(builtins, "__import__", no_wandb)
    cfg = TrainConfig(steps=1, batch_size=2, device="cpu", amp_dtype="none", out_dir=str(tmp_path))
    trainer = Trainer(MDPropagator(config), WindowDataset([source], lag_frames_max=20), cfg)
    assert trainer._wandb is None


@pytest.mark.unit
def test_a_failing_wandb_never_takes_the_training_run_down(config, source, tmp_path, monkeypatch):
    """A 200k-step job must survive a logging outage, so init and log both swallow."""
    wandb = pytest.importorskip("wandb")
    monkeypatch.setattr(wandb, "init", lambda **kw: (_ for _ in ()).throw(RuntimeError("no network")))
    cfg = TrainConfig(steps=2, batch_size=2, log_every=1, val_every=1000, ckpt_every=1000,
                      device="cpu", amp_dtype="none", out_dir=str(tmp_path),
                      wandb_project="md-operator-test", wandb_mode="offline")
    ds = WindowDataset([source], lag_frames_max=20, seed=0, samples_per_epoch=8)
    trainer = Trainer(MDPropagator(config), ds, cfg)
    assert trainer._wandb is None
    assert trainer.train()["steps"] == 2


@pytest.mark.unit
def test_semigroup_penalty_is_finite_and_differentiable(source):
    cfg = MDOperatorConfig.small(learned_topology_conditioning=True)
    model = MDPropagator(cfg)
    loss_fn = OperatorFlowLoss(cfg, LossConfig(semigroup_weight=1.0, semigroup_steps=2, self_cond_prob=0.0))
    loss, metrics = loss_fn(model, _batch(source, n=2))
    assert torch.isfinite(loss) and "loss_semigroup" in metrics
    loss.backward()
    assert model.atom_encoder.state_linear.weight.grad is not None


@pytest.mark.unit
def test_min_snr_caps_the_low_noise_blow_up(config):
    """EDM's weight diverges as sigma -> 0; min-SNR must not."""
    loss_fn = OperatorFlowLoss(config, LossConfig(weighting="min_snr", min_snr_gamma=5.0))
    edm_fn = OperatorFlowLoss(config, LossConfig(weighting="edm"))
    sigma = torch.tensor([1e-3, 0.1, 1.0, 10.0]) * config.sigma_data
    t = sigma / (1 + sigma)

    capped = loss_fn.noise_weight(sigma, t)
    edm = edm_fn.noise_weight(sigma, t)
    assert float(capped.max()) == pytest.approx(6.0 / config.sigma_data**2, rel=1e-5)
    assert float(edm[0]) > 100 * float(capped[0]), "min-SNR should be far smaller at tiny sigma"
    # and it must still agree with EDM wherever the cap is not active
    assert torch.allclose(capped[-1], edm[-1], rtol=1e-5)


@pytest.mark.unit
def test_min_snr_moves_gradient_mass_to_high_noise(config, source):
    """The point of the change: conditioning is only learnable at high sigma."""
    from md_operator.model.flow import sample_flow_time

    _, sigma = sample_flow_time(20000, sigma_data=config.sigma_data, p_mean=0.0, p_std=1.5)
    t = sigma / (1 + sigma)
    high = sigma > config.sigma_data

    def mass(weighting, **kw):
        w = OperatorFlowLoss(config, LossConfig(weighting=weighting, **kw)).noise_weight(sigma, t)
        return float(w[high].sum() / w.sum())

    assert mass("edm") < 0.05
    assert mass("min_snr", min_snr_gamma=5.0) > 10 * mass("edm")
    assert mass("min_snr", min_snr_gamma=1.0) > mass("min_snr", min_snr_gamma=10.0)


@pytest.mark.unit
def test_min_snr_gamma_must_be_positive():
    with pytest.raises(ValueError, match="min_snr_gamma"):
        LossConfig(weighting="min_snr", min_snr_gamma=0.0)


@pytest.mark.unit
def test_every_weight_receives_gradient(config, source):
    """No parameter may silently stop learning.

    Written after an autocast weight-cast cache froze 100% of the model for four
    training runs: the self-conditioning ``no_grad`` pass filled the cache with
    detached copies, the real forward reused them, and every ``nn.Linear`` weight
    left the graph. The loss kept falling the whole time, because renormalizing a
    warm-started network goes a long way -- so only a direct check like this one
    can catch it. ``grad is None`` is the signature: not a small gradient, no
    gradient at all.
    """
    model = MDPropagator(config)
    loss_fn = OperatorFlowLoss(config, LossConfig(self_cond_prob=1.0))
    loss, _ = loss_fn(model, _batch(source, n=2))
    loss.backward()

    dead = [n for n, p in model.named_parameters() if p.grad is None]
    assert not dead, f"{len(dead)} parameters received no gradient, e.g. {dead[:5]}"


@pytest.mark.unit
def test_trainer_disables_the_autocast_weight_cache(config, source, tmp_path):
    """The actual fix: the cast cache must be off, or the above regresses on GPU.

    The failure is CUDA-specific and far too slow to reproduce through CPU
    autocast, so pin the flag the fix sets rather than the behaviour it prevents.
    """
    trainer = Trainer(
        MDPropagator(config),
        WindowDataset([source], lag_frames_max=20),
        TrainConfig(steps=1, batch_size=2, device="cpu", amp_dtype="none", out_dir=str(tmp_path)),
    )
    trainer.cfg.device = "cuda"  # the branch that builds a real autocast region
    trainer.cfg.amp_dtype = "bfloat16"
    assert trainer._autocast()._cache_enabled is False


@pytest.mark.unit
def test_clash_penalty_is_zero_on_real_geometry_and_positive_on_overlaps(system):
    """Calibration property: the term must not fight the main loss on real data."""
    from md_operator.evaluation import infer_bonds
    from md_operator.training.loss import _clash_exclusion, steric_clash_error

    sysc = infer_bonds(system, max_dist=3.0, in_place=False)
    excluded = _clash_exclusion(sysc, 2)
    ref = sysc.reference_xyz

    # the reference structure itself must score ~0 at a threshold below its floor
    d = torch.cdist(ref, ref).masked_fill(excluded.unsqueeze(0), float("inf"))
    floor = float(d.min())
    assert float(steric_clash_error(sysc, ref, floor - 0.05, excluded)) == pytest.approx(0.0, abs=1e-8)

    # collapsing two distant atoms onto each other must be penalized
    clashed = ref.clone()
    far = int(torch.cdist(ref, ref).masked_fill(excluded.unsqueeze(0), -1.0).argmax()) % sysc.num_atoms
    clashed[0, far] = clashed[0, 0]
    assert float(steric_clash_error(sysc, clashed, floor + 0.5, excluded)) > 0.0


@pytest.mark.unit
def test_clash_exclusion_covers_bonded_and_angle_pairs(system):
    """1-2 and 1-3 pairs are legitimately close and must never be penalized."""
    from md_operator.evaluation import infer_bonds
    from md_operator.training.loss import _clash_exclusion

    sysc = infer_bonds(system, max_dist=3.0, in_place=False)
    b = sysc.bonds[0]
    ex1 = _clash_exclusion(sysc, 1)[0]
    ex2 = _clash_exclusion(sysc, 2)[0]
    assert bool(ex1[b[:, 0], b[:, 1]].all()), "bonded pairs must be excluded"
    assert ex2.sum() > ex1.sum(), "separation 2 must exclude strictly more"
    # a 1-3 pair: two atoms sharing a bonded neighbour
    i, j = int(b[0, 0]), int(b[0, 1])
    third = [int(x) for x in b[(b[:, 0] == j) & (b[:, 1] != i)][:, 1]]
    if third:
        assert bool(ex2[i, third[0]]), "1-3 pairs must be excluded at separation 2"


@pytest.mark.unit
def test_clash_term_enters_the_loss_and_is_reported(config, source):
    model = MDPropagator(config)
    loss_fn = OperatorFlowLoss(config, LossConfig(clash_weight=1.0, clash_distance_A=4.0))
    loss, metrics = loss_fn(model, _batch(source, n=2))
    assert "loss_clash" in metrics and metrics["loss_clash"] > 0
    loss.backward()
    assert model.atom_encoder.state_linear.weight.grad is not None


@pytest.mark.unit
def test_scale_normalisation_equalises_across_lags(config, source):
    """Windows at different lags must contribute comparably once normalised."""
    from md_operator.training.loss import LossConfig as LC

    lc = LC(scale_normalize=True, target_scale_a=4.0, target_scale_exponent=0.5)
    fn = OperatorFlowLoss(config, lc)
    lag = torch.tensor([1000.0, 16000.0])  # 1 ns and 16 ns
    scale = lc.target_scale_a * (lag / 1000.0) ** lc.target_scale_exponent
    assert float(scale[1] / scale[0]) == pytest.approx(4.0)  # sqrt(16)
    # err is a *squared* error, so a window whose target is 4x larger carries 16x
    # the error; dividing by scale^2 must bring the two to the same weight
    err = torch.tensor([1.0, 16.0])
    normalised = err / scale**2
    assert float(normalised[1] / normalised[0]) == pytest.approx(1.0, abs=1e-6)


@pytest.mark.unit
def test_scale_normalisation_changes_the_loss_and_keeps_gradients(config, source):
    model = MDPropagator(config)
    batch = _batch(source, n=4)
    plain = OperatorFlowLoss(config, LossConfig())
    scaled = OperatorFlowLoss(config, LossConfig(scale_normalize=True, target_scale_exponent=0.3))
    a, _ = plain(model, batch, generator=torch.Generator().manual_seed(0))
    b, _ = scaled(model, batch, generator=torch.Generator().manual_seed(0))
    assert not torch.isclose(a, b)
    b.backward()
    assert model.atom_encoder.state_linear.weight.grad.abs().sum() > 0


@pytest.mark.unit
def test_target_scale_must_be_positive():
    with pytest.raises(ValueError, match="target_scale_a"):
        LossConfig(scale_normalize=True, target_scale_a=0.0)


def test_semigroup_gap_is_scale_free():
    """The penalty must mean the same thing at every displacement scale.

    The first version returned ``(msd_direct - msd_composed)**2`` in A^4. Early
    in training the crude Euler solve emits tens of Angstrom, so the penalty
    reached ~2e6 and saturated grad_clip at any useful weight -- loss 37,855,
    gradient norm 324,382 at step 50 against a clip of 1.0. A fractional gap
    cannot do that.
    """
    gap = SemigroupPenalty.relative_gap
    for scale in (0.1, 1.0, 10.0, 100.0):
        direct = torch.full((8,), 1.10 * scale)
        composed = torch.full((8,), 1.00 * scale)
        assert float(gap(direct, composed)) == pytest.approx(0.01, rel=1e-4), f"scale {scale} changed the gap"

    # agreement is exactly zero, and the sign of the gap does not matter
    same = torch.full((4,), 3.0)
    assert float(gap(same, same)) == pytest.approx(0.0, abs=1e-12)
    assert float(gap(torch.full((4,), 2.7), same)) == pytest.approx(float(gap(torch.full((4,), 3.3), same)), rel=1e-6)

    # a degenerate composed branch is floored rather than dividing by zero
    assert np.isfinite(float(gap(torch.full((4,), 1.0), torch.zeros(4))))


def test_semigroup_penalty_stays_small_on_a_plausible_violation(source, config):
    """Sanity-check the magnitude the trainer will actually see."""
    gap = SemigroupPenalty.relative_gap
    # the 6-13% range measured on both trained systems
    for frac in (0.06, 0.13):
        value = float(gap(torch.full((16,), 1.0 + frac), torch.ones(16)))
        assert 1e-4 < value < 2e-2, f"{frac:.0%} violation gave {value}"


def test_semigroup_warmup_keeps_the_penalty_off_until_its_step(source):
    """The gap is meaningless from an untrained model, so it must be delayable."""
    cfg = MDOperatorConfig.small(learned_topology_conditioning=True)
    model = MDPropagator(cfg)
    loss_fn = OperatorFlowLoss(
        cfg,
        LossConfig(semigroup_weight=1.0, semigroup_steps=2, semigroup_warmup_steps=10, self_cond_prob=0.0),
    )
    batch = _batch(source, n=2)

    loss_fn.step = 0
    _, before = loss_fn(model, batch)
    assert "loss_semigroup" not in before, "penalty fired before its warmup elapsed"

    loss_fn.step = 10
    _, after = loss_fn(model, batch)
    assert "loss_semigroup" in after, "penalty never switched on"


def test_trainer_hands_the_step_to_the_loss(config, source, tmp_path):
    """The warmup is useless if the trainer never reports the step."""
    model = MDPropagator(config)
    cfg = TrainConfig(
        steps=3,
        batch_size=2,
        device="cpu",
        amp_dtype="none",
        out_dir=str(tmp_path),
        log_every=100,
        val_every=0,
        loss=LossConfig(self_cond_prob=0.0),
    )
    ds = WindowDataset([source], lag_frames_max=20, seed=0, samples_per_epoch=8)
    trainer = Trainer(model, ds, cfg)
    assert trainer.loss_fn.step == 0
    trainer.train()
    assert trainer.loss_fn.step == cfg.steps - 1, "the loss never saw the final step"


@pytest.mark.unit
def test_differentiating_both_branches_changes_the_gradient(source):
    """The composed branch must actually contribute, not just cost more.

    Holding it under ``no_grad`` makes the penalty chase a target built from the
    same weights it is updating, which diverged in practice. This asserts the
    flag does what its name says: the gradient is different, and it is different
    because the composed path now carries one.
    """
    cfg = MDOperatorConfig.small(learned_topology_conditioning=True)
    batch = _batch(source, n=2)

    def grad_for(differentiate_both):
        torch.manual_seed(0)
        model = MDPropagator(cfg)
        torch.manual_seed(0)
        pen = SemigroupPenalty(cfg, steps=2, differentiate_both=differentiate_both)
        value = pen(model, batch)
        value.backward()
        return value, torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])

    v_fixed, g_fixed = grad_for(False)
    v_both, g_both = grad_for(True)

    # the forward value is the same quantity either way
    assert torch.isfinite(v_fixed) and torch.isfinite(v_both)
    assert g_fixed.numel() == g_both.numel()
    # but the gradients are not, because one of them includes the composed path
    assert not torch.allclose(g_fixed, g_both, rtol=1e-3, atol=1e-6), "the flag changed nothing"
    cosine = float(
        torch.dot(g_fixed, g_both) / (g_fixed.norm() * g_both.norm()).clamp(min=1e-12)
    )
    assert cosine < 0.999, f"gradients are nearly identical (cosine {cosine:.5f})"


@pytest.mark.unit
def test_a_fixed_sigma_scores_every_weighting_on_the_same_scale(config, source):
    """The A/B between weightings needs one number both arms report alike.

    ``loss_flow`` is not it: the same predictions score differently under each
    weighting. The unweighted error at a pinned noise level must not move.
    """
    model = MDPropagator(config).eval()
    batch = _batch(source)
    sigma = 0.5 * config.sigma_data
    seen = {}
    for weighting in ("edm", "velocity"):
        loss_fn = OperatorFlowLoss(config, LossConfig(weighting=weighting))
        gen = torch.Generator().manual_seed(7)
        with torch.no_grad():
            _, seen[weighting] = loss_fn(model, batch, generator=gen, sigma=sigma)
    assert seen["edm"]["sigma_median"] == pytest.approx(sigma)
    assert seen["edm"]["target_rmse_A"] == pytest.approx(seen["velocity"]["target_rmse_A"], rel=1e-6)
    assert seen["edm"]["loss_flow"] != pytest.approx(seen["velocity"]["loss_flow"], rel=1e-3)


@pytest.mark.unit
def test_fixed_grid_validation_does_not_depend_on_the_training_seed(config, source, tmp_path):
    """Seed-to-seed spread is the error bar of the A/B; it must not include validation noise."""
    model = MDPropagator(config)
    ds = WindowDataset([source], lag_frames_max=20, seed=0, samples_per_epoch=16)
    grid = (0.1, 1.0, 10.0)
    scores = []
    for seed in (0, 5):
        cfg = TrainConfig(
            steps=1, batch_size=2, val_batches=2, device="cpu", amp_dtype="none",
            out_dir=str(tmp_path), seed=seed, val_sigma_grid=grid,
        )
        scores.append(Trainer(model, ds, cfg, val_dataset=ds).validate())
    keys = [f"rmse_A@{r:.3g}sd" for r in grid]
    assert all(k in scores[0] for k in keys)
    assert [scores[0][k] for k in keys] == [scores[1][k] for k in keys]
    # error falls as the input carries more of the answer
    assert scores[0][keys[0]] < scores[0][keys[-1]]


@pytest.mark.unit
def test_clash_exclusion_is_per_example_in_a_mixed_batch():
    """Each protein in a batch must be excluded by its own bonds, not row 0's."""
    from md_operator.data.features import synthetic_system
    from md_operator.data.trajectory import stack_systems
    from md_operator.evaluation import infer_bonds
    from md_operator.training.loss import _clash_exclusion

    small = infer_bonds(synthetic_system(4, 4, seed=1), max_dist=3.0, in_place=False)
    large = infer_bonds(synthetic_system(7, 4, seed=2), max_dist=3.0, in_place=False)
    batch = stack_systems([small, large])
    ex = _clash_exclusion(batch, 2)
    n_small = small.num_atoms
    assert ex.shape == (2, large.num_atoms, large.num_atoms)
    # each row equals that protein's own exclusion
    assert torch.equal(ex[0, :n_small, :n_small], _clash_exclusion(small, 2)[0])
    assert torch.equal(ex[1], _clash_exclusion(large, 2)[0])
    # padded bonds (index 0-0, masked) add nothing to the padded atoms of row 0
    assert not ex[0, :n_small, n_small:].any()


@pytest.mark.unit
def test_disulfides_are_bonded_from_geometry():
    """SG-SG at bonding distance joins the bond graph even without CONECT records."""
    import numpy as np

    from md_operator.data.features import _disulfides

    class Res:
        def __init__(self, name):
            self.name = name

    class Atom:
        def __init__(self, name, res):
            self.name, self.residue = name, Res(res)

    atoms = [Atom("SG", "CYS"), Atom("SG", "CYS"), Atom("SG", "CYS"), Atom("OG", "SER")]
    xyz = np.array([[0, 0, 0], [2.04, 0, 0], [6.0, 0, 0], [0, 2.0, 0]], dtype=np.float32)
    assert _disulfides(atoms, xyz, []) == [(0, 1)]
    assert _disulfides(atoms, xyz, [(1, 0)]) == [], "already bonded pairs are not duplicated"
