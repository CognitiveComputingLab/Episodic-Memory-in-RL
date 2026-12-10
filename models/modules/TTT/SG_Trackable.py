from abc import ABC, abstractmethod
from typing import Optional

import torch
from torch import Tensor


class SG_Trackable(ABC):
    """Mixin for modules whose carried state can be trained with synthetic gradients.

    The state is a dict of named [b, ...] tensors. No __init__ here: nn.Module.__init__ does not call
    super().__init__(), so a mixin constructor would never run. Implementers set `sg_track` themselves.
    """

    sg_track: bool      # whether the SyntheticGradientExtension should attach a predictor to this module

    @abstractmethod
    def sg_shapes(self) -> dict[str, torch.Size]:
        """Per-sample shape of each tensor of the carried state, by name."""
        pass

    @abstractmethod
    def sg_state(self) -> dict[str, Tensor]:
        """The current carried state, graph kept: what the synthetic gradient is injected into."""
        pass

    @abstractmethod
    def get_trackable(self) -> dict[str, Tensor]:
        """Call at chunk start: the carried state, set up so each tensor's .grad is its SG target after backward."""
        pass

    def sg_gate_parameters(self) -> list[torch.nn.Parameter]:
        """Parameters that scale every write alike (e.g. retention gates). Empty if there are none."""
        return []

    def peek_sg_context(self) -> Optional[Tensor]:
        """Detached tokens [b, T, d] of the chunk whose writes produced the current state (None if unknown)."""
        return None

    def take_sg_context(self) -> Optional[Tensor]:
        """peek_sg_context(), then forget it, so the next state is paired with the next chunk's tokens."""
        return None
