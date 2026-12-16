from dataclasses import dataclass
from typing import Iterator

from configs import DatasetConfig
from datahandling.datasets import EpisodeDataset
from datahandling.sources.DataSource import DataSource
from datahandling.utils import make_loader
from datahandling.WindowBatch import WindowBatch

@dataclass
class EpisodeDatasetConfig(DatasetConfig):
    """Whole episodes: every batch is a batch of complete episodes, so training is full BPTT."""

    def get_batches(self, source: DataSource, reward_scale: float, batch_size: int, context_len: int,
                    seed: int) -> Iterator[WindowBatch]:
        dataset = EpisodeDataset(source, reward_scale, seed=seed)
        return iter(make_loader(dataset, self.workers, seed, batch_size, EpisodeDataset.collate))
