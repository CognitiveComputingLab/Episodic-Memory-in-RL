import numpy as np
import torch
from torch.utils.data import IterableDataset

from datahandling.sources.DataSource import DataSource
from datahandling.utils import pad_along_axis, sampling_rng
from datahandling.WindowBatch import WindowBatch


class SubsequenceDataset(IterableDataset):
    """
    Samples fixed-length windows from any EpisodeSource, weighted by episode length.
    Yields (states, actions, returns, timesteps, mask) as numpy arrays. Windows start anywhere in an episode, so this is
    for models without memory: each window is treated as an episode of its own.

    - states:    (seq_len, obs_dim)  normalised, padded
    - actions:   (seq_len, act_dim)  padded with zeros
    - returns:   (seq_len, 1)        returns-to-go, padded with last RTG value
    - timesteps: (seq_len,)          absolute timestep indices, padded with increasing ints
    - mask:      (seq_len,)          1 for real steps, 0 for padding
    """

    def __init__(self, source: DataSource, seq_len: int = 20, reward_scale: float = 1.0, seed: int = 0):
        super().__init__()
        self.source = source
        self.seq_len = seq_len
        self.reward_scale = reward_scale
        self.seed = seed

        lens = source.episode_lens()
        self.num_episodes = len(source)
        self.sample_prob = lens / lens.sum()

    def _process(self, idx: int, start: int):
        ep = self.source.get_episode(idx)

        rtg     = np.flip(np.cumsum(np.flip(ep.rewards))).copy() * self.reward_scale   # Reward scaling

        end = start + self.seq_len
        s_obs     = ep.observations[start:end]
        s_actions = ep.actions[start:end]
        s_rtg     = rtg[start:end]
        timesteps = np.arange(start, end, dtype=np.int64)

        s_obs = (s_obs - self.source.obs_mean()) / self.source.obs_std()        # z-normalisation

        real_len = s_actions.shape[0]
        mask = np.zeros(self.seq_len, dtype=np.float32)
        mask[:real_len] = 1.0

        if real_len < self.seq_len:
            s_obs     = pad_along_axis(s_obs,     self.seq_len)
            s_actions = pad_along_axis(s_actions, self.seq_len)
            s_rtg     = pad_along_axis(s_rtg.reshape(-1, 1), self.seq_len,
                                       pad_value=float(s_rtg[-1]) if real_len > 0 else 0.0).squeeze(-1)

        return s_obs, s_actions, s_rtg, timesteps, mask

    def __iter__(self):
        rng = sampling_rng(self.seed)
        while True:
            idx = int(rng.choice(self.num_episodes, p=self.sample_prob))
            ep_len = int(self.source.episode_lens()[idx])
            start = int(rng.integers(0, max(ep_len, 1)))
            yield self._process(idx, start)

    @staticmethod
    def collate(batch) -> WindowBatch:
        """Stacks fixed-length windows: no padding needed."""
        states, actions, returns, timesteps, masks = (np.stack(x) for x in zip(*batch))
        everywhere = torch.ones(len(batch), dtype=torch.bool)
        return WindowBatch(
            states=torch.from_numpy(states).float(),
            actions=torch.from_numpy(actions),
            returns=torch.from_numpy(returns).float().unsqueeze(-1),
            timesteps=torch.from_numpy(timesteps),
            mask=torch.from_numpy(masks),
            starts=everywhere,
            ends=everywhere,
        )
