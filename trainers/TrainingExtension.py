from typing import TYPE_CHECKING, Any, Optional

from torch import Tensor

from datahandling.WindowBatch import WindowBatch

if TYPE_CHECKING:
    from trainers.Trainer import Trainer


class TrainingExtension:
    """An optional feature added to Trainer.train_step. Override what it needs. Per batch, in order:

        begin_window -> (reset of starting rows, forward, loss) -> auxiliary_loss -> (backward) -> after_backward
        -> (optimiser step, detach) -> log_step
    """

    def attach(self, trainer: "Trainer") -> None:
        """Called once, before training."""

    def begin_window(self, batch: WindowBatch) -> None:
        """The model holds the states carried from the previous batch, detached. Starting rows are not yet reset."""

    def auxiliary_loss(self, batch: WindowBatch) -> Optional[Tensor]:
        """A term to add to the loss. The model holds the states at the end of the window, graph attached."""

    def after_backward(self, batch: WindowBatch) -> None:
        """All gradients of this batch are in place. The model's optimiser has not stepped, so leave no gradient on the
        model's parameters."""

    def log_step(self) -> dict[str, float]:
        return {}

    def checkpoint_state(self) -> dict[str, Any]:
        """Everything needed to resume this extension."""
        return {}

    def restore_checkpoint(self, state: dict[str, Any]) -> None:
        pass
