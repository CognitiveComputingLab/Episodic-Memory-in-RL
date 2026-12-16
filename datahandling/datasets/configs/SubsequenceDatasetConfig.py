from dataclasses import dataclass
from typing import Iterator

from configs import DatasetConfig
from datahandling.datasets import SubsequenceDataset
from datahandling.sources.DataSource import DataSource
from datahandling.utils import make_loader
from datahandling.WindowBatch import WindowBatch

@dataclass
class SubsequenceDatasetConfig(DatasetConfig):
    """Independent windows from random places in random episodes, for models without memory."""

    sequence_len: int

    def get_batches(self, source: DataSource, reward_scale: float, batch_size: int, context_len: int,
                    seed: int) -> Iterator[WindowBatch]:
        dataset = SubsequenceDataset(source, self.sequence_len, reward_scale, seed)
        return iter(make_loader(dataset, self.workers, seed, batch_size, SubsequenceDataset.collate))
