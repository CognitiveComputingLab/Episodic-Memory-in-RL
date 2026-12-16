"""Tests for the cuts between windows: what is injected, what the predictor is trained on, and which rows take part.
tests/test_parity.py checks the same code against the pre-refactor implementation."""
import dataclasses

import pytest
import torch

from configs import SyntheticGradientConfig
from datahandling.WindowBatch import WindowBatch
from tests.builders import ACT_DIM, CONTEXT_LEN, DTI, ENV, OBS_DIM, make_trainer
from trainers.synthetic_gradients import SyntheticGradientExtension
from trainers.synthetic_gradients.CutManager import centre_per_position

B = 6
PROBE = SyntheticGradientConfig(predictor="probe", n_probes=4, probe_d_model=8, probe_context=True,
                                probe_memory_conditioning=True)
FULL = SyntheticGradientConfig(predictor="full", full_centre_input=True)
CONFIGS = {"probe": PROBE, "full": FULL, "probe_bal": dataclasses.replace(PROBE, inject_balanced=True),
           "full_bal": dataclasses.replace(FULL, inject_balanced=True)}


def window(seed: int, position=0, starts=False, ends=False, chunks: int = 1) -> WindowBatch:
    """position, starts and ends: one value for every row, or a list."""
    g = torch.Generator().manual_seed(seed)
    L = chunks * CONTEXT_LEN

    def rows(x):
        return torch.tensor(x if isinstance(x, list) else [x] * B)

    return WindowBatch(
        states=torch.randn(B, L, OBS_DIM, generator=g), actions=torch.randint(0, ACT_DIM, (B, L, 1), generator=g),
        returns=torch.randn(B, L, 1, generator=g), timesteps=rows(position)[:, None] * CONTEXT_LEN + torch.arange(L),
        mask=torch.ones(B, L), starts=rows(starts), ends=rows(ends))


def make(config: SyntheticGradientConfig, **train):
    """A trainer whose predictor already gives a non-zero ghat."""
    torch.manual_seed(0)
    extension = SyntheticGradientExtension(config)
    trainer = make_trainer(DTI, batch_size=B, extensions=[extension], **train)
    manager, = extension.managers
    with torch.no_grad():
        for p in manager.predictor.parameters():
            p.add_(0.1 * torch.randn_like(p))
        manager.g_scale.fill_(1e-2)
        manager.rho.fill_(0.4)
    return trainer, extension, manager


def injected(trainer, batch: WindowBatch) -> dict[str, torch.Tensor]:
    """The gradient the surrogate gives the state leaving the window, with each state tensor taken as independent."""
    extension, = trainer.extensions
    manager, = extension.managers
    trainer.model.reset_states_where(batch.starts)
    trainer.model.unroll(batch.returns, batch.states, batch.actions, batch.timesteps)
    context = manager.tracked.sg_context()
    trainer.model.detach_states()
    manager.tracked._sg_context = [context]                     # the detach dropped it
    state = {n: t.requires_grad_() for n, t in manager.tracked.sg_state().items()}
    return dict(zip(state, torch.autograd.grad(extension.auxiliary_loss(batch), list(state.values()))))


@pytest.mark.parametrize("name", list(CONFIGS))
def test_target_is_the_gradient_of_the_window_loss_plus_the_injected_future(name):
    """dL_i/dS_i + (dS_{i+1}/dS_i)^T P(S_{i+1}), checked against a direct computation."""
    trainer, extension, manager = make(CONFIGS[name])
    trainer.train_step(window(0, starts=True))
    entering = {n: t.clone() for n, t in manager.tracked.sg_state().items()}
    captured = {}
    update = manager.update_statistics
    manager.update_statistics = lambda p, t: (captured.update(target=t, scale=manager.g_scale.clone()), update(p, t))
    weights = {n: p.detach().clone() for n, p in trainer.model.named_parameters()}
    predictor = {n: p.detach().clone() for n, p in manager.predictor.state_dict().items()}
    second = window(1, position=1)
    trainer.train_step(second)

    # Again by hand, from the same weights and entering state
    trainer2, extension2, manager2 = make(CONFIGS[name])
    trainer2.model.load_state_dict({**trainer2.model.state_dict(), **weights})
    manager2.predictor.load_state_dict(predictor)
    leaves = {n: t.requires_grad_() for n, t in entering.items()}
    memory = manager2.tracked
    for part, td in (("memory", memory.memory_state), ("momentum", memory.momentum_state)):
        for key in list(td.keys()):
            td[key] = leaves[f"{part}.{key}"]
    pred = trainer2.model.unroll(second.returns, second.states, second.actions, second.timesteps)
    loss = trainer2.model.loss(second.actions, pred, second.mask) + extension2.auxiliary_loss(second)
    for n, g in zip(leaves, torch.autograd.grad(loss, list(leaves.values()))):
        torch.testing.assert_close(captured["target"][n] * captured["scale"][1], g, rtol=1e-4, atol=1e-8)


def test_ended_rows_get_no_injection_and_do_not_affect_the_others():
    ends = [False, True, False, False, True, False]
    for config in CONFIGS.values():
        batch = window(0, starts=True, ends=ends)
        ended = torch.tensor(ends)
        base = injected(make(config)[0], batch)
        assert all((g[ended] == 0).all() and (g[~ended].flatten(1).norm(dim=1) > 0).all()
                   for n, g in base.items() if "weight" in n)
        states = batch.states.clone()
        states[ended] += 10                                             # e.g. the batch means must not see them
        changed = injected(make(config)[0], dataclasses.replace(batch, states=states))
        for n in base:
            torch.testing.assert_close(changed[n], base[n], rtol=1e-5, atol=1e-10)


@pytest.mark.parametrize("name", list(CONFIGS))
def test_rows_that_did_not_cross_the_cut_do_not_train_the_predictor(name):
    """Rows 1 and 4 end in the first window and start a new episode in the second."""
    crossed_no_cut = [False, True, False, False, True, False]

    def predictor_after(shift: float) -> torch.Tensor:
        trainer, _, manager = make(CONFIGS[name])
        for p in trainer.model.parameters():
            p.requires_grad_(True)
        trainer.optim.param_groups[0]["lr"] = 0.0                       # only the predictor moves
        first = window(0, starts=True, ends=crossed_no_cut)
        second = window(1, position=[0 if x else 1 for x in crossed_no_cut], starts=crossed_no_cut)
        rows = torch.tensor(crossed_no_cut)
        first.states[rows] += shift
        second.states[rows] += shift
        trainer.train_step(first)
        trainer.train_step(second)
        return torch.cat([p.flatten() for p in manager.predictor.parameters()] + [manager.g_scale, manager.rho])

    torch.testing.assert_close(predictor_after(0.0), predictor_after(5.0), rtol=1e-4, atol=1e-6)


def test_full_episodes_never_train_or_use_the_predictor():
    trainer, _, manager = make(dataclasses.replace(PROBE, inject_balanced=True))
    plain = make_trainer(DTI, weights=trainer.model.state_dict(), batch_size=B)
    before = [p.detach().clone() for p in manager.predictor.parameters()]
    for seed in range(3):
        batch = window(seed, starts=True, ends=True, chunks=2)
        assert trainer.train_step(batch) == pytest.approx(plain.train_step(batch), rel=1e-6)
    assert all(torch.equal(a, b) for a, b in zip(before, manager.predictor.parameters()))


@pytest.mark.parametrize("name", list(CONFIGS))
def test_training_the_predictor_leaves_the_model_gradients_alone(name):
    """It happens before the model's optimiser steps, so anything it added would be applied to the model."""
    trainer, extension, manager = make(CONFIGS[name])
    trainer.train_step(window(0, starts=True))
    original, checked = extension._train_predictors, []

    def train_predictors():
        before = {n: None if p.grad is None else p.grad.clone() for n, p in trainer.model.named_parameters()}
        original()
        for n, p in trainer.model.named_parameters():
            assert (p.grad is None) if before[n] is None else torch.equal(p.grad, before[n]), n
        checked.append(all(p.grad is not None and p.grad.abs().sum() > 0 for p in manager.predictor.parameters()))

    extension._train_predictors = train_predictors
    trainer.train_step(window(1, position=1))
    assert checked == [True]


def test_positions_and_context_follow_each_row():
    trainer, extension, manager = make(PROBE)
    written = []
    write = manager.tracked.write
    manager.tracked.write = lambda x, *a: (written.append(x.detach()), write(x, *a))
    trainer.train_step(window(0, position=[0, 2, 4, 0, 6, 2], starts=[True, False, False, True, False, False], chunks=2))
    assert manager.cut.position.tolist() == [2, 4, 6, 2, 8, 4]
    assert len(written) == 2 and torch.equal(manager.cut.context, written[1])       # the last chunk's tokens only


def test_evaluation_between_batches_does_not_change_training():
    from tests.test_token_contract import ScriptedEnv
    from trainers.evaluation import evaluate

    def losses(evaluating: bool) -> list[float]:
        trainer, _, _ = make(CONFIGS["probe_bal"], lr=1e-2)
        out = []
        for i in range(4):
            out.append(trainer.train_step(window(i, position=i, starts=i == 0)))
            if evaluating:
                evaluate(trainer.model, ScriptedEnv(5), 1, episodes=1)
        return out

    assert losses(True) == losses(False)


def test_balanced_injection_scales_only_the_shared_part():
    """Per position: rho = 1 injects ghat as it is, rho = 0 only what differs between the rows."""
    position = [0, 0, 0, 2, 2, 2]
    batch = window(0, position=position, starts=True)

    def inject(config, rho):
        trainer, _, manager = make(config)
        manager.rho.fill_(rho)
        return injected(trainer, batch)

    balanced = dataclasses.replace(PROBE, inject_balanced=True)
    plain, at = inject(PROBE, 0.0), {rho: inject(balanced, rho) for rho in (0.0, 0.25, 1.0)}
    for n, g in plain.items():
        tolerance = dict(rtol=1e-4, atol=float(1e-5 * g.abs().max()))
        specific = centre_per_position(g, torch.tensor(position), torch.ones(B), 10)
        torch.testing.assert_close(at[1.0][n], g, **tolerance)
        torch.testing.assert_close(at[0.0][n], specific, **tolerance)
        torch.testing.assert_close(at[0.25][n], specific + 0.25 * (g - specific), **tolerance)


def test_rho_is_the_captured_share_of_the_episode_specific_target():
    trainer, _, manager = make(CONFIGS["probe_bal"])
    trainer.train_step(window(0, position=1, starts=True))
    manager.begin_window()
    shapes = manager.tracked.sg_shapes()
    shared = {n: torch.randn(1, *s).expand(B, *s) for n, s in shapes.items()}
    specific = {n: torch.randn(B, *s) for n, s in shapes.items()}
    target = {n: shared[n] + specific[n] for n in shapes}
    for share in (1.0, 0.3, 0.0):
        manager.rho.zero_()
        manager.update_statistics({n: shared[n] + share * specific[n] for n in shapes}, target)
        assert manager.rho[2].item() / 0.05 == pytest.approx(share, abs=1e-4)      # one EMA step from 0
        assert manager.rho.count_nonzero() <= 1


def test_g_scale_starts_at_the_targets_rms_then_moves_slowly():
    trainer, _, manager = make(PROBE)
    manager.g_scale.zero_()
    trainer.train_step(window(0, starts=True))
    trainer.train_step(window(1, position=1))
    assert manager.g_scale.nonzero().flatten().tolist() == [1]          # only where a row entered
    first = manager.g_scale[1].item()
    spike = window(2, position=1)
    manager._leaf_grads = lambda: {n: torch.full_like(t, 1000 * first) for n, t in manager.leaves.items()}
    manager.cut.position.fill_(1)
    trainer.train_step(spike)
    assert first < manager.g_scale[1].item() <= 1.0101 * first


def test_predictor_steps_refit_the_same_targets():
    trainer, extension, manager = make(dataclasses.replace(PROBE, predictor_steps=4))
    trainer.train_step(window(0, starts=True))
    trainer.train_step(window(1, position=1))
    assert all(state["step"] == 4 for state in extension.optimizer.state.values())
    metrics = extension.log_step()
    assert 0 < metrics["sg/refit_loss"] < metrics["sg/loss"]
    assert metrics["sg/rows_per_position"] == B


def test_extension_checkpoint_round_trip():
    _, source, source_manager = make(CONFIGS["probe_bal"])
    _, restored, manager = make(CONFIGS["probe_bal"])
    with torch.no_grad():
        source_manager.g_scale.uniform_()
        source_manager.rho.uniform_()
        for p in source_manager.predictor.parameters():
            p.uniform_()
    restored.restore_checkpoint(source.checkpoint_state())
    assert torch.equal(manager.g_scale, source_manager.g_scale) and torch.equal(manager.rho, source_manager.rho)
    for a, b in zip(source_manager.predictor.parameters(), manager.predictor.parameters()):
        assert torch.equal(a, b)


def test_a_model_without_tracked_memory_is_rejected():
    from tests.builders import MODEL_CONFIGS
    with pytest.raises(ValueError, match="sg_track"):
        make_trainer(MODEL_CONFIGS["DT"], extensions=[SyntheticGradientExtension(PROBE)], env_config=ENV)
