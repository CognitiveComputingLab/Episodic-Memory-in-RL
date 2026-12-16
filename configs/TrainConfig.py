from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

from configs import DatasetConfig, EnvConfig, ModelConfig, SyntheticGradientConfig
from models import BaseModel

if TYPE_CHECKING:
    from trainers import Trainer

@dataclass
class TrainConfig:
    lr: float
    batches: int            # one update each. With an EpisodeStreamConfig a batch is one window per row, not an episode
    batch_size: int

    seed: int
    eval_seed: int
    eval_every: int
    eval_eps: int
    target_return: int

    grad_clip: Optional[float]
    device: str

    do_wandb: bool
    project_name: str
    group_name: Optional[str]
    run_name: str

    checkpoint_every: int
    checkpoint_path: Optional[str]
    resume_from: Optional[str]

    synthetic_grads: Optional[SyntheticGradientConfig] = None      # None: nothing carries credit between windows

    def get_trainer(self, model: BaseModel, model_config: ModelConfig, env_config: EnvConfig,
                    dataset_config: DatasetConfig) -> "Trainer":
        from trainers import Trainer
        from trainers.synthetic_gradients import SyntheticGradientExtension
        extensions = [] if self.synthetic_grads is None else [SyntheticGradientExtension(self.synthetic_grads)]
        return Trainer(model, model_config, env_config, dataset_config, self, extensions)
