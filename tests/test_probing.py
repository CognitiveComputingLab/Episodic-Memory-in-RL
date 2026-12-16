"""experiments/probing.py: measuring in the middle of a run must not change the run."""
import dataclasses

import pytest
import torch

from experiments.probing import PauseAt, windows_of
from tests.builders import CONTEXT_LEN
from tests.test_synthetic_gradients import CONFIGS, make, window


@pytest.mark.parametrize("name", list(CONFIGS))
def test_playing_episodes_during_a_pause_does_not_change_training(name):
    episodes = window(99, starts=True, ends=True, chunks=3)
    episodes = dataclasses.replace(episodes, **{f: getattr(episodes, f)[:4] for f in (       # another number of rows
        "states", "actions", "returns", "timesteps", "mask", "starts", "ends")})

    def losses(pausing: bool) -> list[float]:
        trainer, extension, manager = make(CONFIGS[name], lr=1e-2)
        paused_at = []

        def measure(batch: int) -> None:
            paused_at.append(batch)
            torch.rand(7)
            trainer.model.reset_states(4)
            for w in windows_of(episodes, CONTEXT_LEN):
                pred = trainer.model.unroll(w.returns, w.states, w.actions, w.timesteps)
                (pred.pow(2).mean() + extension.auxiliary_loss(w)).backward()
                trainer.model.detach_states()
            trainer.model.unroll(episodes.returns, episodes.states, episodes.actions, episodes.timesteps)     # no detach

        if pausing:
            trainer.extensions.insert(0, PauseAt(trainer, lambda i: i in (0, 2), measure))
        out = [trainer.train_step(window(i, position=i, starts=i == 0)) for i in range(5)]
        assert paused_at == ([0, 2] if pausing else [])
        return out

    assert losses(True) == losses(False)


def test_windows_of_episodes_cover_them_once():
    episodes = window(0, starts=True, ends=True, chunks=3)
    episodes.mask[1, 4:] = 0
    episodes = dataclasses.replace(episodes, **{f: getattr(episodes, f)[:, :7] for f in (
        "states", "actions", "returns", "timesteps", "mask")})
    windows = windows_of(episodes, CONTEXT_LEN)
    assert torch.equal(torch.cat([w.states for w in windows], 1)[:, :7], episodes.states)
    assert torch.equal(torch.cat([w.mask for w in windows], 1)[:, :7], episodes.mask)
    assert [w.starts.all().item() for w in windows] == [True, False, False]
    assert [w.ends.tolist()[:2] for w in windows] == [[False, False], [False, True], [True, True]]
    assert [w.timesteps[0, 0].item() for w in windows] == [0, 3, 6]
