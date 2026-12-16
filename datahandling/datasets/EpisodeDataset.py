import numpy as np
import torch
from torch.utils.data import IterableDataset

from datahandling.sources.DataSource import DataSource
from datahandling.utils import pad_along_axis, sampling_rng
from datahandling.WindowBatch import WindowBatch

class EpisodeDataset(IterableDataset):
    """
    Samples full episodes from any DataSource, forever.
    Yields (states, actions, returns) as numpy arrays.

    - states:  (T, obs_dim)  normalised
    - actions: (T, act_dim)
    - returns: (T,)          returns-to-go

    length_weighted: sample an episode in proportion to its length, not uniformly. Use False when the episodes are cut
    into windows: a long episode already gives more windows, so weighting it would count it twice.
    """

    def __init__(self, source: DataSource, reward_scale: float = 1.0, length_weighted: bool = True, seed: int = 0):
        super().__init__()
        self.source = source
        self.reward_scale = reward_scale
        self.seed = seed

        lens = source.episode_lens()
        self.sample_prob = lens / lens.sum() if length_weighted else np.full(len(lens), 1 / len(lens))

    def _process(self, idx: int):
        ep = self.source.get_episode(idx)

        steps = ep.actions.shape[0]                                                            # obs may have one more
        obs = (ep.observations[:steps] - self.source.obs_mean()) / self.source.obs_std()       # z-normalisation
        rtg = np.flip(np.cumsum(np.flip(ep.rewards))).copy() * self.reward_scale                # reward scaling
        return obs, ep.actions, rtg

    def __iter__(self):
        rng = sampling_rng(self.seed)
        episode_indices = np.arange(len(self.source))
        while True:
            yield self._process(int(rng.choice(episode_indices, p=self.sample_prob)))

    @staticmethod
    def collate(batch) -> WindowBatch:
        """One window per episode, holding all of it. Padded to the longest episode in the batch."""
        states, actions, returns = zip(*batch)
        lens = [a.shape[0] for a in actions]
        max_len = max(lens)

        def stack(arrays) -> torch.Tensor:
            return torch.stack([torch.from_numpy(pad_along_axis(x, max_len)) for x in arrays])

        everywhere = torch.ones(len(batch), dtype=torch.bool)
        return WindowBatch(
            states=stack(states).float(),
            actions=stack(actions),
            returns=torch.stack([torch.from_numpy(pad_along_axis(r, max_len, pad_value=float(r[-1])))
                                 for r in returns]).float().unsqueeze(-1),
            timesteps=torch.arange(max_len, dtype=torch.long).repeat(len(batch), 1),
            mask=(torch.arange(max_len) < torch.tensor(lens)[:, None]).float(),
            starts=everywhere,
            ends=everywhere,
        )
