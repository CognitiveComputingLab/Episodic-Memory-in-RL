from dataclasses import asdict
from typing import Any, Iterable

import torch
from tqdm import tqdm
import wandb

from configs import DatasetConfig, EnvConfig, ModelConfig, TrainConfig
from datahandling.WindowBatch import WindowBatch
from models import BaseModel
from trainers.checkpointing import get_rng_state, load_checkpoint, save_checkpoint, set_rng_state
from trainers.evaluation import evaluate, make_eval_env
from trainers.TrainingExtension import TrainingExtension


class Trainer:
    """Trains on one window per row per batch, with one update per batch. See docs/training_contracts.md.

    The model carries a state per row from batch to batch. A row is reset when its episode starts, and all gradients are
    cut between batches. How long the windows are, and which rows start or end, is up to the dataset config: with whole
    episodes as windows this is full BPTT.
    """

    def __init__(
            self,
            model: BaseModel,
            model_config: ModelConfig,
            env_config: EnvConfig,
            dataset_config: DatasetConfig,
            train_config: TrainConfig,
            extensions: Iterable[TrainingExtension] = ()) -> None:
        self.model = model
        self.model_config = model_config
        self.env_config = env_config
        self.dataset_config = dataset_config
        self.train_config = train_config

        self.optim = torch.optim.AdamW(self.model.parameters(), lr=train_config.lr)

        # Allocates the states. Their values are never used: every row starts an episode in the first batch.
        self.model.reset_states(train_config.batch_size)
        self.model.detach_states()

        self.extensions = list(extensions)
        for extension in self.extensions:
            extension.attach(self)

    def train_step(self, batch: WindowBatch) -> float:
        """One update. Returns the mean loss per (unpadded) step."""
        for extension in self.extensions:
            extension.begin_window(batch)

        # After the previous batch's detach, and with no detach before the forward pass: this is the one place where the
        # learnt initial state enters the graph
        self.model.reset_states_where(batch.starts)
        pred = self.model.unroll(batch.returns, batch.states, batch.actions, batch.timesteps)
        step_loss = self.model.loss(batch.actions, pred, batch.mask)

        # Sum over steps / (B x L), not a mean over the unpadded steps: the weight of a step must not depend on how much
        # padding its batch happens to have. Synthetic gradients rely on it, because the gradient injected in one batch
        # stands in for the next batch's loss.
        loss = step_loss * batch.mask.mean()
        for extension in self.extensions:
            extra = extension.auxiliary_loss(batch)
            if extra is not None:
                loss = loss + extra
        if not torch.isfinite(loss):
            raise FloatingPointError("Loss is non-finite")

        self.optim.zero_grad()
        loss.backward()
        for extension in self.extensions:
            extension.after_backward(batch)

        if self.train_config.grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.train_config.grad_clip)
        self.optim.step()
        self.model.detach_states()
        return step_loss.item()

    def train(self) -> BaseModel:
        config = self.train_config
        start_batch = 0
        checkpoint = None
        if config.resume_from is not None:
            tqdm.write(f"Resuming from {config.resume_from}...")
            checkpoint = load_checkpoint(config.resume_from, config.device)
            start_batch = checkpoint["batch"] + 1

        tqdm.write("Loading data...")
        source = self.env_config.get_datasource()
        batches = self.dataset_config.get_batches(source, self.env_config.reward_scaling, config.batch_size,
                                                  self.model_config.context_len, self._data_seed(start_batch))
        eval_env = make_eval_env(self.env_config, source, config.eval_seed)

        tqdm.write("Initialising wandb...")
        wandb.init(
            mode='online' if config.do_wandb else 'disabled',
            project=config.project_name,
            group=config.group_name,
            name=config.run_name,
            config=self._configs(),
        )
        if checkpoint is not None:
            self._restore(checkpoint)       # last, so nothing in the setup consumes the restored random streams

        tqdm.write("Training...")
        with tqdm(range(start_batch, config.batches), unit="batch", initial=start_batch, total=config.batches) as pbar:
            for i in pbar:
                loss = self.train_step(next(batches).to(config.device))
                pbar.set_postfix(loss=f"{loss:.4f}")
                log = {"train/loss": loss}
                for extension in self.extensions:
                    log.update(extension.log_step())

                evaluating = i % config.eval_every == 0
                saving = config.checkpoint_path is not None and (
                    i % config.checkpoint_every == 0 or i == config.batches - 1)
                if evaluating:
                    log.update(evaluate(self.model, eval_env, config.target_return, config.eval_eps))
                    pbar.write(f"Batch {i}: mean return = {log['eval/mean_return']:.2f}")
                wandb.log(log, step=i)
                if saving:
                    assert config.checkpoint_path is not None
                    save_checkpoint(self._checkpoint(i), config.checkpoint_path, i)
                if evaluating or saving:
                    pbar.unpause()      # restart tqdm's timer, so the pause doesn't count towards the batch/s rate

        wandb.finish()
        return self.model

    def _data_seed(self, start_batch: int) -> int:
        """A resumed run gets a fresh, deterministic stream rather than replaying the batches seen from the start."""
        seed = self.train_config.seed
        return seed if start_batch == 0 else (seed * 1_000_003 + start_batch) % (2**63)

    def _configs(self) -> dict[str, dict[str, Any]]:
        return {
            "model": self.model_config.__dict__,
            "env": self.env_config.__dict__,
            "train": asdict(self.train_config),         # asdict: nested configs (synthetic_grads) log as dicts
            "dataset": self.dataset_config.__dict__,
        }

    def _checkpoint(self, batch: int) -> dict[str, Any]:
        return {
            "batch": batch,
            "seed": self.train_config.seed,
            "wandb_id": wandb.run.id if wandb.run is not None else None,
            "model_state": self.model.state_dict(),
            "optim_state": self.optim.state_dict(),
            "extension_state": {type(e).__name__: e.checkpoint_state() for e in self.extensions},
            "rng_state": get_rng_state(),
            "config": self._configs(),
        }

    def _restore(self, checkpoint: dict[str, Any]) -> None:
        extensions = {type(e).__name__: e for e in self.extensions}
        saved = checkpoint["extension_state"]
        if saved.keys() != extensions.keys():
            raise ValueError(f"Checkpoint/trainer extension mismatch -- only in checkpoint: {saved.keys() - extensions.keys()}, "
                             f"only in trainer: {extensions.keys() - saved.keys()}")
        self.model.load_state_dict(checkpoint["model_state"])
        self.optim.load_state_dict(checkpoint["optim_state"])
        for name, extension in extensions.items():
            extension.restore_checkpoint(saved[name])
        set_rng_state(checkpoint["rng_state"])
