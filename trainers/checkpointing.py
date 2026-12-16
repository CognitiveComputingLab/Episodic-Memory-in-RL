"""Checkpoint files and random-number state. What goes into a checkpoint is the Trainer's business."""
import os
import random
import shutil
from typing import Any

import numpy as np
import torch

# v2: one window per batch. The carried memory states are no longer saved: the data streams restart on resume, so a
# saved state would belong to an episode that is not being played any more.
CHECKPOINT_FORMAT = "episodic-memory-in-rl-v2"


def save_checkpoint(checkpoint: dict[str, Any], directory: str, batch: int) -> None:
    """Writes checkpoint_{batch}.pt and checkpoint_latest.pt. Each is written to a temporary file and then renamed, so an
    interrupted save never corrupts an existing checkpoint."""
    os.makedirs(directory, exist_ok=True)
    numbered = os.path.join(directory, f"checkpoint_{batch}.pt")
    latest = os.path.join(directory, "checkpoint_latest.pt")
    torch.save({**checkpoint, "format": CHECKPOINT_FORMAT}, numbered + ".tmp")
    os.replace(numbered + ".tmp", numbered)
    shutil.copyfile(numbered, latest + ".tmp")
    os.replace(latest + ".tmp", latest)


def load_checkpoint(path: str, device: str) -> dict[str, Any]:
    # weights_only=False: the checkpoint is our own file and holds RNG state (numpy arrays) and config dicts
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    found = checkpoint.get("format", checkpoint.get("runtime_state_format"))
    if found != CHECKPOINT_FORMAT:
        raise ValueError(f"Cannot resume from {path}: its format is {found!r}, not {CHECKPOINT_FORMAT!r}. "
                         "Checkpoints from before the training refactor resume on git tag pre-training-refactor.")
    return checkpoint


def get_rng_state() -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def set_rng_state(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    cuda = state["cuda"]
    if cuda is not None and torch.cuda.is_available() and len(cuda) == torch.cuda.device_count():
        torch.cuda.set_rng_state_all([s.cpu() for s in cuda])
