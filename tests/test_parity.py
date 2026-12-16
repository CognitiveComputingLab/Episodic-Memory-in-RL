"""The new trainer against values recorded from the old one (git tag pre-training-refactor; see tests/golden/generate.py).

The old trainer ran whole episode batches: every window in turn, one optimiser step at the end. With nothing stepping
in between, the new trainer's windows must add up to the same gradients. One factor differs: the old loss was the sum over
steps / (the episode batch's unpadded steps), the new one is the sum over steps / (B x L) with L the window's length.
"""
from pathlib import Path

import pytest
import torch

from configs import SyntheticGradientConfig
from datahandling.WindowBatch import WindowBatch
from tests.builders import CONTEXT_LEN, DTI, make_trainer
from trainers.synthetic_gradients import SyntheticGradientExtension

GOLDEN = torch.load(Path(__file__).parent / "golden" / "pre_refactor.pt", weights_only=True)
STATES, ACTIONS, RETURNS, TIMESTEPS, FULL_MASK = GOLDEN["batch"]
B, T = FULL_MASK.shape

PREDICTORS = {
    "full": SyntheticGradientConfig(predictor="full", full_centre_input=True, inject_balanced=True),
    "probe": SyntheticGradientConfig(predictor="probe", n_probes=4, probe_d_model=8, probe_context=True,
                                     probe_memory_conditioning=True, inject_balanced=True),
}


def episode_batch() -> WindowBatch:
    flags = torch.ones(B, dtype=torch.bool)
    return WindowBatch(STATES, ACTIONS, RETURNS, TIMESTEPS, FULL_MASK, flags, flags)


def aligned_windows(window_len: int, mask: torch.Tensor) -> list[WindowBatch]:
    """The episodes cut into windows, every row at the same position. The last window is padded to full length."""
    windows, lens = [], mask.sum(1)
    for lo in range(0, T, window_len):
        n = min(window_len, T - lo)

        def cut(x):
            return torch.cat([x[:, lo:lo + n], x.new_zeros(B, window_len - n, *x.shape[2:])], dim=1)

        windows.append(WindowBatch(cut(STATES), cut(ACTIONS), cut(RETURNS),
                                   (lo + torch.arange(window_len)).repeat(B, 1), cut(mask),
                                   starts=torch.full((B,), lo == 0), ends=lens <= lo + window_len))
    return windows


def assert_grads(module, expected, factor=1.0):
    for name, p in module.named_parameters():
        got = torch.zeros_like(p) if p.grad is None else p.grad
        want = expected[name] * factor
        error = (got - want).abs().max() / want.abs().max().clamp(min=1e-12)        # relative to the tensor's largest entry
        assert error < 1e-4, f"{name}: {error:.1e}"     # float32 itself is off by up to 4e-3 on the retention gates


def test_unroll_predicts_the_same():
    trainer = make_trainer(DTI, weights=GOLDEN["model"], batch_size=B)
    trainer.model.reset_states(B)
    with torch.no_grad():
        torch.testing.assert_close(trainer.model.unroll(RETURNS, STATES, ACTIONS, TIMESTEPS), GOLDEN["predictions"])


def test_whole_episodes_are_full_bptt():
    """Same losses and same weights over 5 optimiser steps."""
    trainer = make_trainer(DTI, weights=GOLDEN["model"], batch_size=B, lr=1e-2)
    losses = [trainer.train_step(episode_batch()) for _ in range(5)]
    assert losses == pytest.approx(GOLDEN["bptt"]["losses"], rel=1e-5)
    for name, t in trainer.model.state_dict().items():
        torch.testing.assert_close(t, GOLDEN["bptt"]["model"][name], rtol=1e-4, atol=1e-6)


@pytest.fixture
def accumulate(monkeypatch):
    """Train on the windows with no update: the gradients add up instead."""
    def run(trainer, windows):
        monkeypatch.setattr(trainer.optim, "step", lambda: None)
        monkeypatch.setattr(trainer.optim, "zero_grad", lambda: None)
        return [trainer.train_step(window) for window in windows]
    return run


@pytest.mark.parametrize("window_chunks", [1, 2])
def test_windows_add_up_to_the_old_truncated_gradient(accumulate, window_chunks):
    """Episodes of different lengths, no synthetic gradients."""
    mask, window_len = GOLDEN["short_mask"], window_chunks * CONTEXT_LEN
    trainer = make_trainer(DTI, weights=GOLDEN["model"], batch_size=B)
    accumulate(trainer, aligned_windows(window_len, mask))
    assert_grads(trainer.model, GOLDEN["truncated"][window_chunks], mask.sum() / (B * window_len))


@pytest.mark.parametrize("window_chunks", [1, 2])
@pytest.mark.parametrize("name", list(PREDICTORS))
def test_synthetic_gradients_add_up_to_the_old_ones(accumulate, monkeypatch, name, window_chunks):
    """Both the model's gradients (task + injected) and the predictor's, with the predictor and its statistics frozen."""
    golden, window_len = GOLDEN["sg"][name, window_chunks], window_chunks * CONTEXT_LEN
    factor = FULL_MASK.sum() / (B * window_len)
    extension = SyntheticGradientExtension(PREDICTORS[name])
    trainer = make_trainer(DTI, weights=GOLDEN["model"], batch_size=B, extensions=[extension])
    manager, = extension.managers
    manager.predictor.load_state_dict(golden["predictor"])
    manager.g_scale.copy_(golden["g_scale"] * factor)       # the targets' unit changes with the loss's
    manager.rho.fill_(golden["rho"])
    monkeypatch.setattr(manager, "update_statistics", lambda *_: None)
    monkeypatch.setattr(extension.optimizer, "step", lambda: None)
    monkeypatch.setattr(extension.optimizer, "zero_grad", lambda: None)
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", lambda *_: None)

    accumulate(trainer, aligned_windows(window_len, FULL_MASK))
    assert_grads(trainer.model, golden["model_grads"], factor)
    assert_grads(manager.predictor, golden["predictor_grads"])
