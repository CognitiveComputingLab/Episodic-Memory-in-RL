from dataclasses import dataclass, fields

import torch
from torch import Tensor


@dataclass(frozen=True)
class WindowBatch:
    """One training batch: a window of L steps from each of B episodes. The trainer makes one update per batch.

    Row b of the next batch continues the same episode, unless its `starts` is True there. `ends` in one batch implies
    `starts` in the next. A row with nothing to train on (see WindowStream) is an empty episode: it starts and ends in
    the window, and its mask is 0.
    """
    states: Tensor      # [B, L, *obs_shape] normalised
    actions: Tensor     # [B, L, *act_shape]
    returns: Tensor     # [B, L, 1] returns-to-go
    timesteps: Tensor   # [B, L] steps since the start of the episode; they keep counting through the padding
    mask: Tensor        # [B, L] 1 for real steps, 0 for padding (always at the end)
    starts: Tensor      # [B] bool: the episode begins here, so the row's state must be reset first
    ends: Tensor        # [B] bool: the episode finishes here, so no later loss depends on the row's state

    def _map(self, fn) -> "WindowBatch":
        return WindowBatch(**{f.name: fn(getattr(self, f.name)) for f in fields(self)})

    def to(self, device: torch.device | str) -> "WindowBatch":
        return self._map(lambda t: t.to(device, non_blocking=True))

    def pin_memory(self) -> "WindowBatch":
        """Called by a DataLoader with pin_memory=True."""
        return self._map(lambda t: t.pin_memory())
