from typing import Any, List, Optional, cast

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from models.DTi import SG_Block
from models.modules.TTT import FlattenableState, TrackableState
from trainers.BaseTrainer import BaseTrainer
from trainers.TrainingContracts import TrainingExtension


class SG_Predictor(nn.Module):

    def __init__(self, p:int, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        last_layer = nn.Linear(32,p)
        self.mlp = nn.Sequential(
            nn.Linear(p, 32),
            nn.GELU(),
            last_layer
        )
        nn.init.zeros_(last_layer.weight)
        nn.init.zeros_(last_layer.bias)

    def forward(self, state):
        # No per-sample input normalisation: a scale-invariant predictor makes the surrogate
        # <h, ghat(h/||h||)> linear in ||h||, so whenever ghat leans against h the model can lower
        # it without bound by growing the memory state (retention/momentum gates -> 1, then divergence).
        return 5 * torch.tanh(self.mlp(state) / 5)

class SG_ModuleManager(nn.Module):

    def __init__(self, sg_module: SG_Block, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        self.sg_module = sg_module

        # to change
        state = sg_module.mem
        assert isinstance(state, FlattenableState)
        assert isinstance(state, TrackableState) 
        p = state.flat_size()

        self.predictor = SG_Predictor(p)

        self.sg_scale = 1
        self.g_scale: Tensor
        self.register_buffer("g_scale", torch.zeros(()))     # EMA of target gradient RMS; predictor is trained against target / g_scale
        self.tracked: List[list[Tensor]] = []

    def track_state(self) -> None:
        self.tracked.append(self.sg_module.track_state())

    def future_loss(self) -> Tensor:
        state = self.sg_module.flat_state()
        with torch.no_grad():
            ghat = self.predictor(state) * self.g_scale      # synthetic grad
        return self.sg_scale * (state * ghat.detach()).sum()

    def predictor_loss(self):
        state_in = torch.cat([torch.cat([v.flatten(1) for v in leaves], dim=1) for leaves in self.tracked], dim=0)
        target = torch.cat([torch.cat([
                    (t.grad if t.grad is not None else torch.zeros_like(t)).flatten(1) for t in leaves
                ], dim=1) for leaves in self.tracked], dim=0)

        with torch.no_grad():
            rms = target.pow(2).mean().sqrt().clamp(min=1e-12)
            if self.g_scale == 0:
                self.g_scale.copy_(rms)
            else:
                rms = torch.minimum(rms, 2 * self.g_scale)   # a spike moves the EMA by at most 1%
                self.g_scale.mul_(0.99).add_(0.01 * rms)

        pred: Tensor = self.predictor(state_in.detach())
        self.tracked = []
        # MSE, not Huber: the synthetic gradient must estimate the conditional *mean* gradient.
        # Huber regresses towards a median on heavy-tailed targets, biasing/shrinking the large components.
        return F.mse_loss(pred, target / self.g_scale), pred, target / self.g_scale, state_in.detach().abs().mean(), self.g_scale



class SyntheticGradientExtension(TrainingExtension):
    
    #Opt-in feature hook for synthetic-gradient implementations.

    #BaseTrainer does not import or depend on this class. A trainer or experiment
    #attaches an implementation explicitly and uses its returned auxiliary losses
    #and checkpoint state.
    
    def __init__(self) -> None:
        super().__init__()

        self.managers: nn.ModuleList
        self.optimizer: torch.optim.AdamW
        self.optim_params: list[nn.Parameter]
        
        # logging
        self.sg_loss: Tensor
        self.sg_hat: Tensor
        self.target: Tensor
        self.state_in: Tensor




    def attach(self, trainer: BaseTrainer) -> None:
        super().attach(trainer)
        self.device = trainer.train_config.device

        self.sg_loss, self.sg_hat, self.target, self.state_in, self.g_scale = (
            torch.zeros((), device=self.device) for _ in range(5)
        )

        self.managers = nn.ModuleList(
            [SG_ModuleManager(module) for module in trainer.model.modules() if isinstance(module, SG_Block)]
        )
        # Predictors only: manager.parameters() would also include the SG_Block's own weights
        self.optim_params = [
            param for manager in self.managers for param in cast(SG_ModuleManager, manager).predictor.parameters()
        ]

        self.managers.to(self.device)

        self.optimizer = torch.optim.AdamW(
            self.optim_params,
            betas=(0.9,0.99),                   # 100-step second-momentum memory 
            weight_decay=0,                     # Do not bias towards 0
        )


    def before_batch(self, trainer: BaseTrainer) -> None:
        pass

    def before_chunk(self, trainer: BaseTrainer) -> None:
        for manager in self.managers:
            manager = cast(SG_ModuleManager, manager)
            manager.track_state()

    def modify_loss(self, trainer: BaseTrainer, loss: torch.Tensor, is_episode_end: bool) -> torch.Tensor:
        if not is_episode_end:
            for manager in self.managers:
                manager = cast(SG_ModuleManager, manager)
                loss = loss + manager.future_loss()

        return loss

    def post_backward(self, trainer: BaseTrainer) -> None:
        sg_loss = torch.zeros((), device=trainer.train_config.device)
        for manager in self.managers:
            manager = cast(SG_ModuleManager, manager)
            loss, sg_hat, target, state_in, g_scale = manager.predictor_loss()
            sg_loss += loss

            # logging
            self.sg_hat = self.sg_hat + sg_hat.detach().abs().mean()
            self.target = self.target + target.detach().abs().mean()
            self.state_in = self.state_in + state_in.detach()
            self.g_scale = self.g_scale + g_scale.detach()

        self.optimizer.zero_grad()
        sg_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.optim_params, 1.0)
        self.optimizer.step()

        self.sg_loss = self.sg_loss + sg_loss.detach()
        

    def after_batch(self, trainer: BaseTrainer, primary_loss: float) -> None:
        return None

    def checkpoint_state(self) -> dict[str, Any]:
        return {
            # g_scale is part of the predictor's target definition, so it must travel with the weights
            "managers": [
                {"predictor": m.predictor.state_dict(), "g_scale": m.g_scale.clone()}
                for m in cast(list[SG_ModuleManager], list(self.managers))
            ],
            "optimizer": self.optimizer.state_dict(),
        }

    def restore_checkpoint(self, state: dict[str, Any]) -> None:
        saved = state["managers"]
        if len(saved) != len(self.managers):
            raise ValueError(
                f"Checkpoint has {len(saved)} synthetic-gradient predictors, model has {len(self.managers)}"
            )
        for manager, entry in zip(cast(list[SG_ModuleManager], list(self.managers)), saved):
            manager.predictor.load_state_dict(entry["predictor"])
            manager.g_scale.copy_(entry["g_scale"])
        self.optimizer.load_state_dict(state["optimizer"])

    def log_step(self, trainer):
        accs = (self.sg_loss, self.sg_hat, self.target, self.state_in, self.g_scale)
        sg_loss, sg_hat, target, state_in, g_scale = torch.stack(accs).tolist()   # one GPU sync
        for x in accs:
            x.zero_()
        return {
            'train/sg_loss': sg_loss,
            'train/sg_hat': sg_hat,
            'train/sg_target': target,
            'train/state_in': state_in,
            'train/g_scale': g_scale
        }
