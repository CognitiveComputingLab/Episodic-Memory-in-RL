from abc import ABC, abstractmethod

from torch import Tensor


class SG_Trackable(ABC):
    """Mixin for modules whose carried state can be trained with synthetic gradients.

    No __init__ here: nn.Module.__init__ does not call super().__init__(), so a mixin
    constructor would never run. Implementers set `sg_track` themselves in their own __init__.
    """

    sg_track: bool      # whether the SyntheticGradientExtension should attach a predictor to this module

    @abstractmethod
    def get_trackable(self) -> list[Tensor]:
        """Call at chunk start; returns the state tensors whose .grad is the SG target after backward."""
        pass
