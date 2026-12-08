from dataclasses import dataclass
from typing import Optional

from configs import TrainConfig, SyntheticGradientConfig
from configs.DatasetConfig import DatasetConfig
from configs.EnvConfig import EnvConfig
from configs.ModelConfig import ModelConfig
from models.BaseModel import BaseModel
from trainers import BaseTrainer
from trainers.EpisodeTrainer import SyntheticGradientExtension


@dataclass
class EpisodeTrainConfig(TrainConfig):

    detach_every: Optional[int]     # Detach the memory state every n chunks
    synthetic_grads: Optional[SyntheticGradientConfig]     # None -> no synthetic gradients across the cuts

    def get_trainer(
            self,
            model: BaseModel,
            model_config: ModelConfig,
            env_config: EnvConfig,
            dataset_config: DatasetConfig
            ) -> BaseTrainer:
        from trainers.EpisodeTrainer import EpisodeTrainer
        extensions = ()
        if self.synthetic_grads is not None:
            self.synthetic_grads.validate()
            extensions = (SyntheticGradientExtension(self.synthetic_grads),)
        return EpisodeTrainer(model, model_config, env_config, dataset_config, self, extensions)
