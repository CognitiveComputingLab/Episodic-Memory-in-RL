from dataclasses import dataclass
from typing import Any, Iterator

import numpy as np

from configs import DatasetConfig
from datahandling.datasets import EpisodeDataset, WindowStream
from datahandling.sources.DataSource import DataSource
from datahandling.utils import make_loader
from datahandling.WindowBatch import WindowBatch

def _unchanged(episode: Any) -> Any:
    return episode

@dataclass
class EpisodeStreamConfig(DatasetConfig):
    """Episodes cut into windows, one window per row per batch: truncated BPTT, with the state carried between batches.
    The rows are spread evenly over the episode. Prefer a batch_size divisible by the number of windows per episode, so
    that every batch holds the same number of rows at each position."""

    window_chunks: int      # window length, in chunks of the model's context_len. Gradients are cut between windows.

    def get_batches(self, source: DataSource, reward_scale: float, batch_size: int, context_len: int,
                    seed: int) -> Iterator[WindowBatch]:
        if self.window_chunks < 1:
            raise ValueError("window_chunks must be >= 1. For full BPTT use EpisodeDatasetConfig")
        window_len = self.window_chunks * context_len
        windows_per_episode = float(np.ceil(source.episode_lens() / window_len).mean())
        dataset = EpisodeDataset(source, reward_scale, length_weighted=False, seed=seed)
        episodes = iter(make_loader(dataset, self.workers, seed, None, _unchanged))
        return WindowStream(episodes, batch_size, window_len, windows_per_episode)
