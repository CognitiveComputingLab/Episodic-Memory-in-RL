from models.DTi import MAL_Block
from trainers.BaseTrainer import BaseTrainer
from trainers.TrainingContracts import TrainingExtension

class StatePrinterExtension(TrainingExtension):

    def __init__(self) -> None:
        super().__init__()
        state_modules = []

    def attach(self, trainer: BaseTrainer) -> None:
        for module in trainer.model.modules():
            if isinstance(module, MAL_Block):
                

    def log_step(self, trainer: BaseTrainer) -> dict[str, float] | None:
        