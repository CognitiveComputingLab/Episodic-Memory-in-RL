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
        """The carried state: the very tensors the module will use next, graph kept. After a detach they are leaves, so
        with requires_grad_() their .grad becomes the gradient through everything the module does with them."""
        pass

    def sg_context(self) -> Optional[Tensor]:
        """Detached tokens [b, T, d] written since the state was last detached, reset or
        replaced, oldest first (None if there are none)."""
        return None
