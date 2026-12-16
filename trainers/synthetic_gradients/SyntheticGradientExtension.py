from math import ceil
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.nn as nn
from torch import Tensor

from configs import SyntheticGradientConfig
from datahandling.WindowBatch import WindowBatch
from models.modules.TTT import SG_Trackable
from trainers.synthetic_gradients.CutManager import CutManager
from trainers.synthetic_gradients.MetricSums import MetricSums
from trainers.TrainingExtension import TrainingExtension

if TYPE_CHECKING:
    from trainers import Trainer


class SyntheticGradientExtension(TrainingExtension):
    """Carries credit across the cuts between windows: one predictor per tracked module (see CutManager), and the
    optimiser that trains them all."""

    def __init__(self, config: SyntheticGradientConfig) -> None:
        config.validate()
        self.config = config
        self.metrics = MetricSums()

    def attach(self, trainer: "Trainer") -> None:
        model = trainer.model
        tracked = [m for m in model.modules() if isinstance(m, SG_Trackable) and m.sg_track]
        if not tracked:
            raise ValueError("synthetic_grads is set, but no module of the model has sg_track=True (layout sg_blocks)")
        self.context_len = model.context_len
        max_positions = ceil(trainer.env_config.max_ep_len / model.context_len) + 1
        self._managers = nn.ModuleList(
            CutManager(m, self.config, max_positions, model.context_len * model.tokens_per_step) for m in tracked
        ).to(trainer.train_config.device)
        # Predictors only: the managers' own parameters() would include the tracked modules' weights
        self.predictor_params = [p for m in self.managers for p in m.predictor.parameters()]
        self.optimizer = torch.optim.AdamW(
            self.predictor_params,
            lr=self.config.predictor_lr,
            betas=(0.9, 0.99),                  # 100-step second-momentum memory
            weight_decay=0,                     # Do not bias towards 0
            fused=True
        )

    @property
    def managers(self) -> list[CutManager]:
        return cast(list[CutManager], list(self._managers))

    def begin_window(self, batch: WindowBatch) -> None:
        for manager in self.managers:
            manager.begin_window()

    def auxiliary_loss(self, batch: WindowBatch) -> Tensor:
        chunks = ceil(batch.timesteps.shape[1] / self.context_len)
        next_position = batch.timesteps[:, 0] // self.context_len + chunks
        return torch.stack([m.surrogate(next_position, batch.ends) for m in self.managers]).sum()

    def after_backward(self, batch: WindowBatch) -> None:
        if self.managers[0].cut is not None:        # nothing has crossed a cut before the first batch
            self._train_predictors()
        for manager in self.managers:
            manager.end_batch()

    def _train_predictors(self) -> None:
        """predictor_steps optimiser steps, all on this batch's targets (they are not recomputed)."""
        targets = [m.targets() for m in self.managers]
        before = []
        for step in range(self.config.predictor_steps):
            preds = [m.predict() for m in self.managers]
            loss = torch.stack([m.loss(p, t) for m, p, t in zip(self.managers, preds, targets)]).sum()
            if step == 0:
                before = [{name: g.detach() for name, g in pred.items()} for pred in preds]
                for m, p, t in zip(self.managers, before, targets):
                    m.add_metrics(self.metrics, p, t)
            elif step == self.config.predictor_steps - 1:
                self.metrics.add("refit_loss", loss, 1)     # before the last step: how far the refit got
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.predictor_params, 1.0)
            self.optimizer.step()
        for m, p, t in zip(self.managers, before, targets):
            m.update_statistics(p, t)

    def log_step(self) -> dict[str, float]:
        return self.metrics.read(prefix="sg/")

    def checkpoint_state(self) -> dict[str, Any]:
        return {
            # g_scale is part of the predictor's target definition, so it must travel with the weights
            "managers": [{"predictor": m.predictor.state_dict(), "g_scale": m.g_scale.clone(), "rho": m.rho.clone()}
                         for m in self.managers],
            "optimizer": self.optimizer.state_dict(),
        }

    def restore_checkpoint(self, state: dict[str, Any]) -> None:
        saved = state["managers"]
        if len(saved) != len(self.managers):
            raise ValueError(
                f"Checkpoint has {len(saved)} synthetic-gradient predictors, model has {len(self.managers)}")
        for manager, entry in zip(self.managers, saved):
            manager.predictor.load_state_dict(entry["predictor"])
            manager.g_scale.copy_(entry["g_scale"])
            manager.rho.copy_(entry["rho"])
        self.optimizer.load_state_dict(state["optimizer"])
