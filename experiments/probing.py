"""Measure a model in the middle of training without changing the run: shared by sg_ground_truth.py and retention_trace.py.

A training batch holds windows from different places in different episodes, so anything that follows whole episodes needs
its own data: fixed held-out episodes, played from start to end with the current weights.
"""
from contextlib import contextmanager
from typing import Callable, Iterator

import torch

from datahandling.datasets.configs import EpisodeDatasetConfig
from datahandling.WindowBatch import WindowBatch
from trainers import Trainer, TrainingExtension
from trainers.checkpointing import get_rng_state, set_rng_state
from trainers.synthetic_gradients import SyntheticGradientExtension

HELD_OUT_SEED = 12345


def held_out_episodes(trainer: Trainer, n: int, batch_size: int = 64) -> list[WindowBatch]:
    """n batches of whole episodes, the same in every run."""
    batches = EpisodeDatasetConfig(workers=0).get_batches(
        trainer.env_config.get_datasource(), trainer.env_config.reward_scaling, batch_size,
        trainer.model_config.context_len, HELD_OUT_SEED)
    episodes = [next(batches).to(trainer.train_config.device) for _ in range(n)]
    states = torch.cat([b.states for b in episodes])
    print(f"held-out: {len(states)} episodes, cue balance {cues(states).float().mean():.2f}, "
          f"cue-channel spread after t=0: {states[:, 1:, :2].std(0).max():.3g} (0 = cue only at t=0)")
    return episodes


def cues(states: torch.Tensor) -> torch.Tensor:
    """[B]: which of the two T-maze cues each episode shows at t = 0."""
    return states[:, 0, :2].argmax(-1)


def windows_of(episodes: WindowBatch, window_len: int) -> list[WindowBatch]:
    """Whole episodes cut into windows, every row at the same position. The last window is padded, as in a WindowStream."""
    B, T = episodes.mask.shape
    lens = episodes.mask.sum(1)
    windows = []
    for lo in range(0, T, window_len):
        def cut(x: torch.Tensor) -> torch.Tensor:
            x = x[:, lo:lo + window_len]
            return torch.cat([x, x.new_zeros(B, window_len - x.shape[1], *x.shape[2:])], dim=1)

        timesteps = (lo + torch.arange(window_len, device=lens.device)).repeat(B, 1)
        windows.append(WindowBatch(cut(episodes.states), cut(episodes.actions), cut(episodes.returns), timesteps,
                                   cut(episodes.mask), starts=torch.full_like(lens, lo == 0, dtype=torch.bool),
                                   ends=lens <= lo + window_len))
    return windows


@contextmanager
def paused(trainer: Trainer) -> Iterator[None]:
    """Whatever happens inside leaves the run as it was: random streams, carried states and pending cuts. Gradients are
    cleared, which training does anyway before its next backward."""
    rng = get_rng_state()
    managers = [m for e in trainer.extensions if isinstance(e, SyntheticGradientExtension) for m in e.managers]
    pending = [(m.cut, m.next_cut, m.leaves) for m in managers]
    try:
        with trainer.model.preserved_state():
            yield
    finally:
        for m, saved in zip(managers, pending):
            m.cut, m.next_cut, m.leaves = saved
        trainer.model.zero_grad(set_to_none=True)
        set_rng_state(rng)


class PauseAt(TrainingExtension):
    """Calls measure(batch index), with the run paused, before each training batch for which when(batch index) is True."""

    def __init__(self, trainer: Trainer, when: Callable[[int], bool], measure: Callable[[int], None]) -> None:
        self.trainer, self.when, self.measure = trainer, when, measure
        self.batch = -1

    def begin_window(self, batch: WindowBatch) -> None:
        self.batch += 1
        if self.when(self.batch):
            with paused(self.trainer):
                self.measure(self.batch)
