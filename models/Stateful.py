from abc import ABC, abstractmethod
from typing import TypeVar, Generic

import torch
from torch import Tensor

T = TypeVar('T')

class Stateful(ABC, Generic[T]):
    """Interface for modules that carry a per-row state from chunk to chunk, and between training batches.

    The state is never modified in place: every operation rebinds it. So a snapshot (get_state) stays valid, and no
    tensor saved for a backward pass is overwritten. Caches that only speed up sampling are Cacheful, not Stateful.
    """

    @abstractmethod
    def reset_state(self, batch: int) -> None:
        """Start every row afresh. The new state stays attached to its learnt initial value (W_0), if it has one."""
        pass

    @abstractmethod
    def reset_state_where(self, mask: Tensor) -> None:
        """reset_state for the rows where mask ([batch], bool) is True. The other rows keep their state, and no gradient
        reaches the initial value from them. The state must already have `batch` rows."""
        pass

    @abstractmethod
    def get_state(self) -> T:
        pass

    @abstractmethod
    def set_state(self, state: T) -> None:
        pass

    @abstractmethod
    def detach_state(self) -> None:
        """Cut the graph here. Don't call it between a reset and the forward pass: the initial state would not train."""
        pass


def where_rows(mask: Tensor, new: Tensor, old: Tensor) -> Tensor:
    """new's rows where mask ([batch], bool) is True, old's elsewhere."""
    return torch.where(mask.view(-1, *[1] * (old.dim() - 1)), new, old)
