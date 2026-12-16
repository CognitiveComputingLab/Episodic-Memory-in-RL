from typing import Callable, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from reproducibility import seed_worker

def pad_along_axis(array: np.ndarray, pad_to: int, axis: int = 0, pad_value: float = 0.0) -> np.ndarray:
    pad_size = [(0, 0)] * array.ndim
    pad_size[axis] = (0, pad_to - array.shape[axis])
    return np.pad(array, pad_size, mode="constant", constant_values=pad_value)


def compute_obs_stats(observations: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-feature mean and std across a list of observation arrays."""
    all_obs = np.concatenate(observations, axis=0)
    mean = all_obs.mean(axis=0)
    std  = all_obs.std(axis=0) + 1e-6
    return mean, std


def sampling_rng(seed: int) -> np.random.Generator:
    """The generator a dataset samples episodes with. A DataLoader worker has its own seed, derived from the loader's
    generator; without workers the dataset runs in the main process, so it must be given one."""
    return np.random.default_rng(seed if get_worker_info() is None else torch.initial_seed())


def make_loader(dataset: IterableDataset, workers: int, seed: int, batch_size: Optional[int],
                collate_fn: Callable) -> DataLoader:
    """batch_size None: no batching, collate_fn gets one item at a time."""
    return DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        num_workers=workers,
        collate_fn=collate_fn,
        worker_init_fn=seed_worker,
        generator=torch.Generator().manual_seed(seed),
        pin_memory=batch_size is not None and torch.cuda.is_available(),
        prefetch_factor=4 if workers > 0 else None,
        persistent_workers=workers > 0,
    )
