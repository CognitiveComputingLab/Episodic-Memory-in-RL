from typing import Callable, Optional

import torch
from tqdm import tqdm

from configs import RunConfig
from models import BaseModel
from reproducibility import seed_everything
from trainers import Trainer

def train(config: RunConfig, on_trainer: Optional[Callable[[Trainer], None]] = None) -> BaseModel:
    """on_trainer: called with the trainer before it starts, e.g. to add a diagnostic extension."""
    train_config = config.trainer

    seed_everything(train_config.seed)

    tqdm.write("Loading model...")

    model: BaseModel = config.model.get_model(config.environment).to(train_config.device)
    if config.model.torch_compile:
        torch._dynamo.config.allow_unspec_int_on_nn_module = True
        model.compile()

    trainer = train_config.get_trainer(model, config.model, config.environment, config.dataset)
    if on_trainer is not None:
        on_trainer(trainer)
    return trainer.train()
