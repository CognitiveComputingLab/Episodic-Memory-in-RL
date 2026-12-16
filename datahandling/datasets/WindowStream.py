from dataclasses import dataclass
from math import floor
from typing import Iterator, Optional

import numpy as np
import torch

from datahandling.WindowBatch import WindowBatch

Episode = tuple[np.ndarray, np.ndarray, np.ndarray]     # observations [T, ...], actions [T, ...], returns-to-go [T]


@dataclass
class _Row:
    idle: int                               # batches left before the row's first episode
    episode: Optional[Episode] = None
    offset: int = 0                         # first step of the episode not yet given out


class WindowStream(Iterator[WindowBatch]):
    """Plays episodes through the rows of a batch, one window per row per batch, spread evenly over the episode.

    Each row plays an episode from its first to its last window, then takes the next episode from the iterator.

    The rows are spread by starting them one after the other: row b idles for the first floor(b * n / B) batches, where
    n is the mean number of windows per episode. With episodes of equal length, every later batch then holds B / n rows
    at each position. Starting the first episodes part-way through would spread them at once, but those rows would carry
    a memory that never saw the beginning of their episode.

    This must run in the main process. DataLoader workers may supply the episodes, but not the windows: consecutive
    batches come from different workers, so a row would jump between episodes.
    """

    def __init__(self, episodes: Iterator[Episode], batch_size: int, window_len: int, windows_per_episode: float) -> None:
        self.episodes = episodes
        self.window_len = window_len
        self.rows = [_Row(idle=floor(b * windows_per_episode / batch_size)) for b in range(batch_size)]

    def __next__(self) -> WindowBatch:
        for row in self.rows:
            if row.episode is None and row.idle == 0:
                row.episode, row.offset = next(self.episodes), 0
        template = next(row.episode for row in self.rows if row.episode is not None)

        B, L = len(self.rows), self.window_len
        states = np.zeros((B, L, *template[0].shape[1:]), dtype=np.float32)
        actions = np.zeros((B, L, *template[1].shape[1:]), dtype=template[1].dtype)
        returns = np.zeros((B, L, 1), dtype=np.float32)
        timesteps = np.tile(np.arange(L, dtype=np.int64), (B, 1))
        mask = np.zeros((B, L), dtype=np.float32)
        starts, ends = np.ones(B, dtype=bool), np.ones(B, dtype=bool)

        for b, row in enumerate(self.rows):
            if row.episode is None:
                row.idle -= 1
                continue
            (obs, act, rtg), lo = row.episode, row.offset
            n = min(L, len(act) - lo)
            states[b, :n], actions[b, :n], returns[b, :n, 0] = obs[lo:lo + n], act[lo:lo + n], rtg[lo:lo + n]
            returns[b, n:, 0] = rtg[-1]
            timesteps[b] += lo
            mask[b, :n] = 1
            starts[b], ends[b] = lo == 0, lo + n == len(act)
            row.offset += n
            if ends[b]:
                row.episode = None

        return WindowBatch(*(torch.from_numpy(x) for x in (states, actions, returns, timesteps, mask, starts, ends)))
