"""The WindowBatch contract, for every dataset config."""
from collections import Counter

import numpy as np
import pytest
import torch

from datahandling.datasets.configs import EpisodeDatasetConfig, EpisodeStreamConfig, SubsequenceDatasetConfig
from datahandling.sources.DataSource import DataSource, EpisodeData
from datahandling.WindowBatch import WindowBatch

C, OBS = 3, 2


class ToySource(DataSource):
    """Episode i has observations 1000 i + t, so every step is recognisable."""

    def __init__(self, lens: list[int]) -> None:
        self.lens = np.array(lens)

    def __len__(self): return len(self.lens)
    def episode_lens(self): return self.lens
    def obs_mean(self): return np.zeros(OBS, dtype=np.float32)
    def obs_std(self): return np.ones(OBS, dtype=np.float32)

    def get_episode(self, idx):
        T = self.lens[idx]
        step = 1000 * idx + np.arange(T)
        return EpisodeData(observations=np.repeat(step[:, None], OBS, 1).astype(np.float32),
                           actions=(step % 3)[:, None].astype(np.int32), rewards=np.ones(T, dtype=np.float32))


def take(config, source, batch_size: int, n: int, seed: int = 0) -> list[WindowBatch]:
    batches = config.get_batches(source, 1.0, batch_size, C, seed)
    return [next(batches) for _ in range(n)]


def played_episodes(batches: list[WindowBatch], row: int) -> list[torch.Tensor]:
    """The row's complete episodes, stitched back together. Checks the flags on the way."""
    episodes, current = [], None
    for i, batch in enumerate(batches):
        if i == 0 or batches[i - 1].ends[row]:
            assert batch.starts[row]
        if batch.starts[row]:
            assert current is None                                      # never restarted before its end
            current = []
        steps = batch.mask[row].bool()
        assert steps.any() or (batch.starts[row] and batch.ends[row])   # an empty row is an empty episode
        assert (steps.int().diff() <= 0).all()                          # padding only at the end
        if steps.any():
            t = batch.timesteps[row]
            assert t[0] % C == 0 and t[0] == sum(map(len, current)) and (t.diff() == 1).all()
            current.append(batch.states[row, steps, 0])
        if batch.ends[row]:
            if current:
                episodes.append(torch.cat(current))
            current = None
    return episodes


@pytest.mark.parametrize("workers", [0, 1, 4])
@pytest.mark.parametrize("window_chunks", [1, 2])
def test_stream_rows_play_whole_episodes_in_order(workers, window_chunks):
    lens = [7, 6, 1, 12, 3]         # 6, 12 and 3 end exactly at a window edge
    batches = take(EpisodeStreamConfig(workers, window_chunks), ToySource(lens), batch_size=5, n=40)
    seen = Counter()
    for row in range(5):
        for episode in played_episodes(batches, row):
            idx = int(episode[0]) // 1000
            assert torch.equal(episode, 1000 * idx + torch.arange(lens[idx], dtype=torch.float32))
            seen[idx] += 1
    assert set(seen) == set(range(len(lens)))


def test_stream_spreads_rows_evenly_and_idle_rows_are_empty_episodes():
    batches = take(EpisodeStreamConfig(0, 1), ToySource([11] * 3), batch_size=8, n=14)      # 4 windows per episode
    for i, batch in enumerate(batches):
        idle = batch.mask.sum(1) == 0
        assert idle.sum() == max(0, 6 - 2 * i)
        assert batch.starts[idle].all() and batch.ends[idle].all()
        if i >= 3:
            assert Counter((batch.timesteps[:, 0] // C).tolist()) == {0: 2, 1: 2, 2: 2, 3: 2}
            assert batch.starts.sum() == 2 and batch.ends.sum() == 2


def test_stream_samples_steps_uniformly():
    """Long episodes already give more windows: they must not also be drawn more often."""
    batches = take(EpisodeStreamConfig(0, 1), ToySource([3, 27]), batch_size=10, n=2000)
    idx = torch.cat([b.states[b.mask.bool()][:, 0] for b in batches[20:]]) // 1000
    assert idx.mean().item() == pytest.approx(0.9, abs=0.02)


def test_full_episodes_are_single_windows():
    for batch in take(EpisodeDatasetConfig(0), ToySource([7, 4]), batch_size=6, n=5):
        assert batch.starts.all() and batch.ends.all()
        idx = (batch.states[:, 0, 0] // 1000).long()
        lens = torch.tensor([7, 4])[idx]
        assert torch.equal(batch.mask.sum(1).long(), lens) and batch.mask.shape[1] == lens.max()
        assert torch.equal(batch.returns[:, 0, 0], lens.float())


def test_subsequences_are_independent_windows():
    batch = take(SubsequenceDatasetConfig(0, sequence_len=4), ToySource([7, 4]), batch_size=6, n=1)[0]
    assert batch.starts.all() and batch.ends.all() and batch.states.shape == (6, 4, OBS)
    assert batch.returns.shape == (6, 4, 1) and batch.actions.shape == (6, 4, 1)


@pytest.mark.parametrize("workers", [0, 2])
@pytest.mark.parametrize("config", [lambda w: EpisodeStreamConfig(w, 1), EpisodeDatasetConfig])
def test_the_seed_decides_the_data(config, workers):
    first, again, other = (torch.cat([b.states.sum((1, 2)) for b in take(config(workers), ToySource([6] * 50), 4, 10, seed)])
                           for seed in (1, 1, 2))
    assert torch.equal(first, again) and not torch.equal(first, other)
