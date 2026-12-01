from dataclasses import dataclass
from typing import Optional

from configs import TrainConfig
from configs.DatasetConfig import DatasetConfig
from configs.EnvConfig import EnvConfig
from configs.ModelConfig import ModelConfig
from models.BaseModel import BaseModel
from trainers import BaseTrainer
from trainers.EpisodeTrainer import SyntheticGradientExtension


@dataclass
class EpisodeTrainConfig(TrainConfig):

    detach_every: Optional[int]     # Detach the memory state every n chunks
    synthetic_grads: bool

    def get_trainer(
            self, 
            model: BaseModel, 
            model_config: ModelConfig, 
            env_config: EnvConfig, 
            dataset_config: DatasetConfig
            ) -> BaseTrainer:
        from trainers.EpisodeTrainer import EpisodeTrainer
        extensions = ()
        if self.synthetic_grads:
            extensions = (SyntheticGradientExtension(),)
        return EpisodeTrainer(model, model_config, env_config, dataset_config, self, extensions)
      
        if self.synthetic_grads:
            from trainers.EpisodeTrainer import EpisodeSyntheticGradientTrainer
            return EpisodeSyntheticGradientTrainer(self)
        from trainers.EpisodeTrainer import EpisodeTrainer
        return EpisodeTrainer(self)