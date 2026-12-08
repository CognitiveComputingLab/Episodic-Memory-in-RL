from abc import ABC, abstractmethod
import os
import random
import shutil
from dataclasses import asdict
from typing import Any, Generic, TypeVar

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader

from tqdm import tqdm
import wandb

from configs import DatasetConfig, EnvConfig, ModelConfig, TrainConfig
from environments.wrappers.ObsNormalise import ObsNormaliseWrapper
from environments.wrappers.RewardScale import RewardScaleWrapper
from models import BaseModel
from reproducibility import seed_worker
from trainers.TrainingContracts import OptimizationPolicy, TrainingExtension

T = TypeVar('T', bound=TrainConfig)

CHECKPOINT_FORMAT = "episodic-memory-in-rl-v1"

class BaseTrainer(ABC, Generic[T]):
    
    def __init__(
            self,
            model: BaseModel,
            model_config: ModelConfig,
            env_config: EnvConfig,
            dataset_config: DatasetConfig,
            train_config: T,
            extensions: tuple[TrainingExtension, ...] = ()) -> None:
        super().__init__()
        self.model = model
        self.model_config = model_config
        self.env_config = env_config
        self.dataset_config = dataset_config
        self.train_config: T = train_config

        self.training_extensions: list[TrainingExtension] = []
        for extension in extensions:
            self.add_training_extension(extension)

    def add_training_extension(self, extension: TrainingExtension) -> None:
        """Attach an optional feature without changing the base training pipeline."""
        extension.attach(self)
        self.training_extensions.append(extension)

    def remove_training_extension(self, extension: TrainingExtension) -> None:
        self.training_extensions.remove(extension)

    def _init_training(self):
        
        if self.train_config.checkpoint_path is not None:
            tqdm.write("Preparing checkpointing...")
            if not os.path.isdir(self.train_config.checkpoint_path):
                os.makedirs(self.train_config.checkpoint_path, exist_ok=True)

        checkpoint = None
        if self.train_config.resume_from is not None:
            tqdm.write(f"Resuming from {self.train_config.resume_from}...")
            checkpoint = self._read_checkpoint(self.train_config.resume_from)
        self.start_batch = checkpoint["batch"] + 1 if checkpoint is not None else 0

        tqdm.write("Loading data...")
        data_source = self.env_config.get_datasource()
        dataset = self.dataset_config.get_dataset(data_source, self.env_config.reward_scaling)
        data_generator = torch.Generator()
        data_generator.manual_seed(self._data_seed())
        dataloader = DataLoader(
            dataset=dataset,
            batch_size=self.train_config.batch_size,
            num_workers=self.dataset_config.workers,
            collate_fn=self.dataset_config.get_collate_fn(),
            worker_init_fn=seed_worker,
            generator=data_generator,
            pin_memory=True,
            prefetch_factor=4 if self.dataset_config.workers > 0 else None,
            persistent_workers=True if self.dataset_config.workers > 0 else False
        )
        self.iter_data = iter(dataloader)

        tqdm.write("Getting eval environment...")
        eval_env = self.env_config.get_env()
        eval_env = ObsNormaliseWrapper(eval_env, data_source.obs_mean(), data_source.obs_std())
        eval_env = RewardScaleWrapper(eval_env, self.env_config.reward_scaling)
        eval_env.reset(seed=self.train_config.eval_seed)
        self.eval_env = eval_env

        tqdm.write("Initialising Optimiser...")
        self.optim = torch.optim.AdamW(self.model.parameters(), lr=self.train_config.lr)
        self.optimization = OptimizationPolicy(self.optim, self.train_config.grad_clip)

        resume_from = None
        if checkpoint is not None:
            self._apply_checkpoint(checkpoint)
            #resume_from = f"{checkpoint["wandb_id"]}?_step={self.start_batch}"      # Email wandb to enable

        tqdm.write("Initialising wandb...")
        wandb.init(
            mode = 'online' if self.train_config.do_wandb else 'disabled',
            project=self.train_config.project_name,
            group=self.train_config.group_name,
            name=self.train_config.run_name,
            config={
                "model": self.model_config.__dict__,
                "env": self.env_config.__dict__,
                "train": asdict(self.train_config),          # asdict: nested configs (e.g. SG) log as dicts
                "dataset": self.dataset_config.__dict__,
            },
            resume_from=resume_from
        )

        # Last, so nothing in setup consumes the restored random streams
        if checkpoint is not None:
            if "rng_state" in checkpoint:
                self._set_rng_state(checkpoint["rng_state"])
            else:
                tqdm.write("Warning: checkpoint has no RNG state; resumed run will not match an uninterrupted one.")

    
    def _data_seed(self) -> int:
        """Seed for the dataloader. A resumed run gets a fresh, deterministic stream rather than
        replaying the batches the original run saw from the start."""
        if self.start_batch == 0:
            return self.train_config.seed
        return (self.train_config.seed * 1_000_003 + self.start_batch) % (2**63)

    def _read_checkpoint(self, path: str) -> dict[str, Any]:
        # weights_only=False: the checkpoint is our own file and holds RNG state (numpy arrays) and config dicts
        checkpoint = torch.load(path, map_location=self.train_config.device, weights_only=False)
        format_version = checkpoint.get("runtime_state_format")
        if format_version not in (None, CHECKPOINT_FORMAT):
            raise ValueError(f"Incompatible runtime-state format: {format_version!r}")
        if "extension_state" in checkpoint:
            saved, current = set(checkpoint["extension_state"]), {type(e).__name__ for e in self.training_extensions}
            if saved != current:
                raise ValueError(
                    f"Checkpoint/trainer extension mismatch -- only in checkpoint: {saved - current}, "
                    f"only in trainer: {current - saved}"
                )
        else:
            tqdm.write("Warning: checkpoint has no extension state; extensions start fresh.")
        return checkpoint

    def _apply_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        self.model.load_state_dict(checkpoint["model_state"])
        self.optim.load_state_dict(checkpoint["optim_state"])
        if "runtime_state" in checkpoint:
            self.model.set_states(checkpoint["runtime_state"])
        extension_state = checkpoint.get("extension_state", {})
        for extension in self.training_extensions:
            name = type(extension).__name__
            if name in extension_state:
                extension.restore_checkpoint(extension_state[name])

    @staticmethod
    def _get_rng_state() -> dict[str, Any]:
        return {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        }

    @staticmethod
    def _set_rng_state(state: dict[str, Any]) -> None:
        random.setstate(state["python"])
        np.random.set_state(state["numpy"])
        torch.set_rng_state(state["torch"].cpu())
        cuda = state.get("cuda")
        if cuda is not None and torch.cuda.is_available() and len(cuda) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all([s.cpu() for s in cuda])

    def _save_checkpoint(self, batch: int) -> None:
        assert wandb.run is not None
        checkpoint = {
            "batch": batch,
            "model_state": self.model.state_dict(),
            "optim_state": self.optim.state_dict(),
            "wandb_id": wandb.run.id,
            "runtime_state": self.model.get_states(),
            "runtime_state_format": CHECKPOINT_FORMAT,
            "extension_state": {
                type(extension).__name__: extension.checkpoint_state()
                for extension in self.training_extensions
            },
            "rng_state": self._get_rng_state(),
            "seed": self.train_config.seed,
            "config": {
                "model": self.model_config.__dict__,
                "env": self.env_config.__dict__,
                "train": self.train_config.__dict__,
                "dataset": self.dataset_config.__dict__,
            },
        }
        directory = self.train_config.checkpoint_path
        assert directory is not None
        numbered = os.path.join(directory, f"checkpoint_{batch}.pt")
        latest = os.path.join(directory, "checkpoint_latest.pt")
        # Write to a temp file then rename, so an interrupted save never corrupts an existing checkpoint
        torch.save(checkpoint, numbered + ".tmp")
        os.replace(numbered + ".tmp", numbered)
        shutil.copyfile(numbered, latest + ".tmp")
        os.replace(latest + ".tmp", latest)

    def train(self):

        self._init_training()

        tqdm.write("Training...")
        with tqdm(range(self.start_batch, self.train_config.batches), 
                  unit="batch",
                  initial=self.start_batch,
                  total=self.train_config.batches) as pbar:
            for i in pbar:
                for extension in self.training_extensions:
                    extension.before_batch(self)
                loss = self.iter()
                for extension in self.training_extensions:
                    extension.after_batch(self, loss)

                pbar.set_postfix(loss=f"{loss:.4f}")

                step_log = {"train/loss": loss}
                for extension in self.training_extensions:
                    log = extension.log_step(self)
                    if log:
                        step_log.update(log)
                wandb.log(step_log, step=i)

                paused = False      # eval/checkpointing should not count towards the training batch/s rate

                if i % self.train_config.eval_every == 0:
                    paused = True
                    state = self.model.get_states()

                    returns = [
                        self.model.sample(self.eval_env, self.train_config.target_return)
                        for _ in tqdm(range(self.train_config.eval_eps), desc="Eval", unit="ep",
                                      position=1, leave=False)
                    ]
                    mean_return = sum(returns) / len(returns)

                    pbar.write(f"Batch {i}: mean return = {mean_return:.2f}")
                    wandb.log({
                        "eval/mean_return": mean_return,
                        "eval/max_return": max(returns),
                        "eval/min_return": min(returns),
                    }, step=i)

                    self.model.set_states(state)

                if self.train_config.checkpoint_path is not None and (
                        i % self.train_config.checkpoint_every == 0 or i == self.train_config.batches - 1):
                    paused = True
                    self._save_checkpoint(i)

                if paused:
                    pbar.unpause()  # restart tqdm's timer so the pause isn't averaged into the rate/elapsed

        wandb.finish()
        return self.model

    @abstractmethod
    def iter(self) -> float:
        pass