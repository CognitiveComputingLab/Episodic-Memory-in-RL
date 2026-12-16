from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Iterator

from datahandling.sources.DataSource import DataSource
from datahandling.WindowBatch import WindowBatch

@dataclass
class DatasetConfig(ABC):
    """Decides what a training batch is. The trainer makes one update per batch and knows nothing else about the data."""

    workers: int

    @abstractmethod
    def get_batches(self, source: DataSource, reward_scale: float, batch_size: int, context_len: int,
                    seed: int) -> Iterator[WindowBatch]:
        """An endless stream of batches. context_len is the model's chunk length in steps."""
        pass
