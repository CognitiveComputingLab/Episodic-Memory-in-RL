from dataclasses import dataclass
from math import ceil
from typing import Any, Optional, cast

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from configs import SyntheticGradientConfig
from models.modules.TTT import SG_Trackable
from trainers.BaseTrainer import BaseTrainer
from trainers.EpisodeTrainer.SyntheticGradientPredictors import State, build_predictor
from trainers.TrainingContracts import TrainingExtension


class MetricSums:
    """Logging accumulator. Each metric reads as sum(total) / sum(count) since the last read, with one GPU sync.

    A plain mean is add(x.sum(), x.numel()); a relative error is add(error energy, target energy).
    """

    def __init__(self) -> None:
        self.totals: dict[str, Tensor] = {}
        self.counts: dict[str, Tensor] = {}

    def add(self, name: str, total: Tensor, count: Tensor | float) -> None:
        total = total.detach().float()
        count = torch.as_tensor(count, dtype=torch.float32, device=total.device)
        self.totals[name] = self.totals.get(name, 0) + total
        self.counts[name] = self.counts.get(name, 0) + count

    def read(self, prefix: str) -> dict[str, float]:
        if not self.totals:
            return {}
        names = list(self.totals)
        totals = torch.stack([self.totals[n] for n in names])
        counts = torch.stack([self.counts[n] for n in names])
        values = (totals / counts.clamp(min=1e-12)).tolist()      # one GPU sync
        self.totals, self.counts = {}, {}
        return {prefix + name: value for name, value in zip(names, values)}


@dataclass
class TrackedState:
    """A carried state recorded at a chunk start. After the window's backward, leaves[name].grad is its target."""
    leaves: State
    context: Optional[Tensor]   # tokens of the chunk whose writes produced this state (None for W_0)
    position: int               # chunk index within the episode
    boundary: bool              # crossed an SG cut: its target is bootstrapped from the next window's SG


@dataclass
class WindowData:
    """A window's tracked states stacked over chunks: rows = chunks x batch."""
    state: State                # name -> [rows, *shape], detached
    target: State               # true gradients, unscaled
    boundary: Tensor            # [rows] bool
    position: Tensor            # [rows] chunk index
    context: Optional[Tensor]   # [rows, T, d]
    context_mask: Optional[Tensor]  # [rows, T], True = padding


def pad_contexts(contexts: list[Optional[Tensor]], batch: int) -> tuple[Optional[Tensor], Optional[Tensor]]:
    """Stack per-chunk contexts [batch, T_i, d] into [chunks * batch, T, d] plus a padding mask. None -> all padding."""
    present = [c for c in contexts if c is not None]
    if not present:
        return None, None
    length, ref = max(c.shape[1] for c in present), present[0]
    padded, masks = [], []
    for c in contexts:
        n = 0 if c is None else c.shape[1]
        pad = ref.new_zeros(batch, length - n, ref.shape[2])
        padded.append(pad if c is None else torch.cat([c, pad], dim=1))
        mask = torch.ones(batch, length, dtype=torch.bool, device=ref.device)
        mask[:, :n] = False
        masks.append(mask)
    return torch.cat(padded), torch.cat(masks)


class SG_ModuleManager(nn.Module):
    """Owns one tracked module's predictor: records its state at chunk starts, injects the synthetic gradient at the
    end of a window, and trains the predictor on the true gradients of the recorded states.

    Targets are normalised per chunk position (g_scale is a vector): gradients near the decision are orders of
    magnitude larger than far from it, and one shared scale would put the important ones far outside the clamp.
    """

    def __init__(self, tracked: SG_Trackable, config: SyntheticGradientConfig, max_positions: int, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        self.tracked = tracked
        self.predictor = build_predictor(tracked, config)
        self.injection_scale = config.injection_scale

        self.tracked_states: list[TrackedState] = []
        self.position = 0           # index of the next chunk in the current episode

        # Per chunk position: EMA of the target gradient RMS. The predictor is trained against target / g_scale.
        self.g_scale: Tensor
        self.register_buffer("g_scale", torch.zeros(max_positions))
        # This batch's target energy per position; the EMA steps once per batch, not once per window.
        self.batch_sq: Tensor
        self.batch_count: Tensor
        self.register_buffer("batch_sq", torch.zeros(max_positions), persistent=False)
        self.register_buffer("batch_count", torch.zeros(max_positions), persistent=False)

    def start_episode(self) -> None:
        self.position = 0
        self.tracked_states = []

    def track_state(self) -> None:
        leaves = self.tracked.get_trackable()
        self.tracked_states.append(TrackedState(
            leaves=leaves,
            context=self.tracked.take_sg_context(),
            position=self.position,
            # A state detached at the end of the last window is a fresh leaf (no grad_fn): it crossed a cut.
            # W_0 and mid-window states are still attached.
            boundary=next(iter(leaves.values())).grad_fn is None,
        ))
        self.position += 1

    def future_loss(self) -> Tensor:
        """Surrogate whose gradient w.r.t. the boundary state is the synthetic gradient. Call at the end of a window."""
        state = self.tracked.sg_state()
        context = self.tracked.peek_sg_context()     # the same tokens the next chunk's track_state will record
        with torch.no_grad():
            # Detach explicitly: torch.func (used by the probe predictor) ignores an outer no_grad
            ghat = self.predictor({n: t.detach() for n, t in state.items()}, context)
            scale = self.injection_scale * self.g_scale[self.position]   # the boundary state starts chunk `position`
        return sum((state[n] * ghat[n]).sum() for n in state) * scale

    def window_data(self) -> WindowData:
        """This window's tracked states and their true gradients. Call after the window's backward."""
        states = self.tracked_states
        batch = next(iter(states[0].leaves.values())).shape[0]
        device = next(iter(states[0].leaves.values())).device

        def stack(get) -> State:
            return {name: torch.cat([get(s.leaves[name]) for s in states]) for name in states[0].leaves}

        context, context_mask = pad_contexts([s.context for s in states], batch)
        return WindowData(
            state=stack(lambda t: t.detach()),
            target=stack(lambda t: t.grad if t.grad is not None else torch.zeros_like(t)),
            boundary=torch.tensor([s.boundary for s in states], device=device).repeat_interleave(batch),
            position=torch.tensor([s.position for s in states], device=device).repeat_interleave(batch),
            context=context,
            context_mask=context_mask,
        )

    def predictor_loss(self, metrics: MetricSums) -> Tensor:
        """MSE of the predictor on this window's tracked states. Adds its diagnostics to `metrics`."""
        data = self.window_data()
        self.tracked_states = []

        with torch.no_grad():
            row_sq = sum(t.pow(2).flatten(1).sum(1) for t in data.target.values())
            row_count = float(sum(t[0].numel() for t in data.target.values()))
            self._accumulate_scale(data.position, row_sq, row_count)
            scale = self.g_scale[data.position]                         # [rows]

        target = {n: t / scale.view(-1, *[1] * (t.dim() - 1)) for n, t in data.target.items()}
        pred = self.predictor(data.state, data.context, data.context_mask)
        # MSE, not Huber: the synthetic gradient must estimate the conditional *mean* gradient.
        # Huber regresses towards a median on heavy-tailed targets, biasing/shrinking the large components.
        sq_err = {n: (pred[n] - target[n]).pow(2) for n in pred}
        loss = sum(e.sum() for e in sq_err.values()) / sum(e.numel() for e in sq_err.values())

        with torch.no_grad():
            self._add_metrics(metrics, data, pred, target, sq_err)
        return loss

    def _accumulate_scale(self, position: Tensor, row_sq: Tensor, row_count: float) -> None:
        self.batch_sq.index_add_(0, position, row_sq)
        self.batch_count.index_add_(0, position, torch.full_like(row_sq, row_count))
        # A position seen for the first time starts at its own RMS, so its first targets are already unit scale
        first = (self.g_scale == 0) & (self.batch_count > 0)
        rms = (self.batch_sq / self.batch_count.clamp(min=1)).sqrt().clamp(min=1e-12)
        self.g_scale.copy_(torch.where(first, rms, self.g_scale))

    def end_batch(self) -> None:
        """Step the g_scale EMA once per batch, so a runaway in the bootstrapped targets can move it ~1% per batch."""
        seen = self.batch_count > 0
        rms = (self.batch_sq / self.batch_count.clamp(min=1)).sqrt().clamp(min=1e-12)
        ema = 0.99 * self.g_scale + 0.01 * torch.minimum(rms, 2 * self.g_scale)
        self.g_scale.copy_(torch.where(seen, ema, self.g_scale))
        self.batch_sq.zero_()
        self.batch_count.zero_()

    def _add_metrics(self, metrics: MetricSums, data: WindowData, pred: State, target: State, sq_err: State) -> None:
        row_err = sum(e.flatten(1).sum(1) for e in sq_err.values()) / sum(e[0].numel() for e in sq_err.values())
        boundary = data.boundary
        metrics.add("loss", row_err.sum(), row_err.numel())
        metrics.add("loss_boundary", (row_err * boundary).sum(), boundary.sum())
        metrics.add("loss_inner", (row_err * ~boundary).sum(), (~boundary).sum())
        metrics.add("hat", sum(p.abs().sum() for p in pred.values()), sum(p.numel() for p in pred.values()))
        metrics.add("target", sum(t.abs().sum() for t in target.values()), sum(t.numel() for t in target.values()))
        metrics.add("state_in", sum(s.abs().sum() for s in data.state.values()), sum(s.numel() for s in data.state.values()))
        metrics.add("g_scale", self.g_scale[data.position].mean(), 1)
        # How far apart the per-position scales are: the dynamic range one shared scale would have had to cover
        smallest = torch.where(self.g_scale > 0, self.g_scale, torch.inf).min()
        metrics.add("g_scale_spread", self.g_scale.max() / smallest, 1)

        # Per state tensor: ||ghat - g||^2 / ||g||^2 (about 1 - R^2 for that tensor)
        for name, e in sq_err.items():
            metrics.add(f"rel_sq_err/{name}", e.sum(), target[name].pow(2).sum())

        self._add_alignment(metrics, data, pred, target)
        for name, value in self.predictor.last_stats.items():
            metrics.add(name, value, 1)

    def _add_alignment(self, metrics: MetricSums, data: WindowData, pred: State, target: State) -> None:
        """Does ghat point the right way where it is injected (boundary rows), and does it get the episode-specific part right?

        "Centred" subtracts the mean over the batch's boundary rows at the same chunk position. What is left is what differs
        between episodes (e.g. which cue was seen): the part credit assignment needs. A predictor can fit the shared part
        well (low rel_sq_err) and still have cos_centred ~ 0.
        """
        w = data.boundary.float()
        p = torch.cat([v.flatten(1) for v in pred.values()], dim=1)
        t = torch.cat([v.flatten(1) for v in target.values()], dim=1)

        counts = torch.zeros_like(self.g_scale).index_add_(0, data.position, w).clamp(min=1)
        def centre(x: Tensor) -> Tensor:
            sums = x.new_zeros(len(self.g_scale), x.shape[1]).index_add_(0, data.position, x * w[:, None])
            return x - (sums / counts[:, None])[data.position]
        p_c, t_c = centre(p), centre(t)

        metrics.add("cos", (F.cosine_similarity(p, t, dim=1) * w).sum(), w.sum())
        metrics.add("cos_centred", (F.cosine_similarity(p_c, t_c, dim=1) * w).sum(), w.sum())
        # Share of the boundary target energy that is episode-specific
        metrics.add("target_centred_frac", (t_c.pow(2).sum(1) * w).sum(), (t.pow(2).sum(1) * w).sum())


class SyntheticGradientExtension(TrainingExtension):

    #Opt-in feature hook for synthetic-gradient implementations.

    #BaseTrainer does not import or depend on this class. A trainer or experiment
    #attaches an implementation explicitly and uses its returned auxiliary losses
    #and checkpoint state.

    def __init__(self, config: SyntheticGradientConfig) -> None:
        super().__init__()
        self.config = config

        self.managers: nn.ModuleList
        self.optimizer: torch.optim.AdamW
        self.optim_params: list[nn.Parameter]
        self.metrics = MetricSums()


    def attach(self, trainer: BaseTrainer) -> None:
        super().attach(trainer)
        self.device = trainer.train_config.device
        max_positions = ceil(trainer.env_config.max_ep_len / trainer.model_config.context_len) + 1

        self.managers = nn.ModuleList(
            [SG_ModuleManager(module, self.config, max_positions) for module in trainer.model.modules()
             if isinstance(module, SG_Trackable) and module.sg_track]
        )
        # Predictors only: manager.parameters() would also include the tracked module's own weights
        self.optim_params = [
            param for manager in self.managers for param in cast(SG_ModuleManager, manager).predictor.parameters()
        ]

        self.managers.to(self.device)

        self.optimizer = torch.optim.AdamW(
            self.optim_params,
            lr=self.config.predictor_lr,
            betas=(0.9,0.99),                   # 100-step second-momentum memory
            weight_decay=0,                     # Do not bias towards 0
            fused=True
        )

    def _managers(self) -> list[SG_ModuleManager]:
        return cast(list[SG_ModuleManager], list(self.managers))

    def before_batch(self, trainer: BaseTrainer) -> None:
        self.optimizer.zero_grad()
        for manager in self._managers():
            manager.start_episode()

    def before_chunk(self, trainer: BaseTrainer) -> None:
        for manager in self._managers():
            manager.track_state()

    def modify_loss(self, trainer: BaseTrainer, loss: torch.Tensor, is_episode_end: bool) -> torch.Tensor:
        if not is_episode_end:
            for manager in self._managers():
                loss = loss + manager.future_loss()
        return loss

    def post_backward(self, trainer: BaseTrainer) -> None:
        sg_loss = torch.zeros((), device=trainer.train_config.device)
        for manager in self._managers():
            sg_loss = sg_loss + manager.predictor_loss(self.metrics)
        sg_loss.backward()

    def after_batch(self, trainer: BaseTrainer, primary_loss: float) -> None:
        torch.nn.utils.clip_grad_norm_(self.optim_params, 1.0)
        self.optimizer.step()
        for manager in self._managers():
            manager.end_batch()

    def checkpoint_state(self) -> dict[str, Any]:
        return {
            # g_scale is part of the predictor's target definition, so it must travel with the weights
            "managers": [
                {"predictor": m.predictor.state_dict(), "g_scale": m.g_scale.clone()}
                for m in self._managers()
            ],
            "optimizer": self.optimizer.state_dict(),
        }

    def restore_checkpoint(self, state: dict[str, Any]) -> None:
        saved = state["managers"]
        if len(saved) != len(self.managers):
            raise ValueError(
                f"Checkpoint has {len(saved)} synthetic-gradient predictors, model has {len(self.managers)}"
            )
        for manager, entry in zip(self._managers(), saved):
            manager.predictor.load_state_dict(entry["predictor"])
            manager.g_scale.copy_(entry["g_scale"])
        self.optimizer.load_state_dict(state["optimizer"])

    def log_step(self, trainer):
        return self.metrics.read(prefix="sg/")
