from abc import ABC, abstractmethod

from torch import Tensor


class ProbeableMemory(ABC):
    """A memory that can be read functionally at any state: what the probe synthetic-gradient predictor needs.

    The predictor sees the state only through reads at learnt probe queries p, and builds its gradient from the
    read's Jacobian. Convention for the SG state (SG_Trackable.sg_state): "memory.<param>" entries are the weights
    `read_state` reads; optional "momentum.<param>" entries have the same shapes and their gradient is predicted
    through the same Jacobian.
    """

    @abstractmethod
    def query_dim(self) -> int:
        """Dimension of a read query (and of a read)."""
        pass

    @abstractmethod
    def read_state(self, params: dict[str, Tensor], q: Tensor, detach_norms: bool = False, out_norm: bool = True) -> Tensor:
        """The memory's read for ONE sample's weights `params` (keyed by parameter name). The real read path.

        detach_norms: use detached norm gains, so nothing reaches a model parameter. The predictor is trained
            before the main optimiser steps, so any gradient it leaves on a model parameter would be applied.
        out_norm: apply the read's output normalisation.
        """
        pass
