from abc import ABC, abstractmethod
from contextlib import contextmanager
from typing import Any, Iterator

from gymnasium import Env
import torch
import torch.nn as nn
from torch import Tensor

from models import Cacheful, Stateful

class BaseModel(nn.Module, ABC):
    """forward(r, s, a, t) takes at most one chunk (context_len steps) and advances the carried state.
    Use unroll for anything longer."""

    tokens_per_step: int = 1        # tokens each environment step becomes inside the model

    def __init__(self, context_len: int) -> None:
        super().__init__()
        self.context_len = context_len

    @abstractmethod
    def sample(self, env: Env, target: int) -> float:
        """Play one episode and return its return. Leaves the carried state in an undefined condition: see preserved_state."""
        pass

    @abstractmethod
    def loss(self, y: Tensor, pred_y: Tensor, mask: Tensor) -> Tensor:
        """Mean loss over the steps where mask is 1."""
        pass

    def unroll(self, *inputs: Tensor) -> Tensor:
        """Run forward over a window of any length, one chunk at a time, carrying the state. Inputs are [batch, steps, ...],
        in forward's order, and must start on a chunk boundary. Gradients flow through the whole window."""
        steps = inputs[0].shape[1]
        return torch.cat([self(*(x[:, i:i + self.context_len] for x in inputs))
                          for i in range(0, steps, self.context_len)], dim=1)

    def reset_caches(self, batch: int) -> None:
        for module in self.modules():
            if isinstance(module, Cacheful):
                module.reset_cache(batch)

    def wipe_caches(self) -> None:
        for module in self.modules():
            if isinstance(module, Cacheful):
                module.wipe_cache()

    def enable_caches(self, use_cache: bool) -> None:
        for module in self.modules():
            if isinstance(module, Cacheful):
                module.enable_cache(use_cache)

    def reset_states(self, batch: int) -> None:
        for module in self.modules():
            if isinstance(module, Stateful):
                module.reset_state(batch)

    def reset_states_where(self, mask: Tensor) -> None:
        for module in self.modules():
            if isinstance(module, Stateful):
                module.reset_state_where(mask)

    def get_states(self) -> dict[str, Any]:
        return {
            name: module.get_state()
            for name, module in self.named_modules()
            if isinstance(module, Stateful)
        }

    def set_states(self, state: dict[str, Any]) -> None:
        stateful = {
            name: module for name, module in self.named_modules()
            if isinstance(module, Stateful)
        }
        missing = stateful.keys() - state.keys()
        extra = state.keys() - stateful.keys()
        if missing or extra:
            raise ValueError(
                f"State/model mismatch — missing: {missing}, unexpected: {extra}"
            )
        for name, module in stateful.items():
            module.set_state(state[name])

    @contextmanager
    def preserved_state(self) -> Iterator[None]:
        """Restore the carried state on exit, e.g. around evaluation in the middle of training."""
        state = self.get_states()
        try:
            yield
        finally:
            self.set_states(state)

    def detach_states(self) -> None:
        for module in self.modules():
            if isinstance(module, Stateful):
                module.detach_state()
