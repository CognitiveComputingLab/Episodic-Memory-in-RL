from contextlib import contextmanager
from dataclasses import dataclass
from math import ceil
from typing import Any, Iterator, Optional, cast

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
    # Added to leaves[name].grad to form the target: re-weights the injected ghat's share (bootstrap_discount)
    target_correction: Optional[State] = None


@dataclass
class WindowData:
    """A window's tracked states stacked over chunks: rows = chunks x batch."""
    state: State                # name -> [rows, *shape], detached
    target: State               # true gradients, unscaled
    boundary: Tensor            # [rows] bool
    position: Tensor            # [rows] chunk index
    context: Optional[Tensor]   # [rows, T, d]
    context_mask: Optional[Tensor]  # [rows, T], True = padding


@dataclass
class RefitRows:
    """One window's predictor training rows, kept for predictor_steps > 1. Targets are already in g_scale units."""
    state: State                    # predictor inputs, name -> [rows, *shape]
    context: Optional[Tensor]       # [rows, T, d]
    context_mask: Optional[Tensor]  # [rows, T], True = padding
    target: State
    weight: Tensor                  # [rows]: sum over rows of weight x squared error = the window's predictor loss


@contextmanager
def grads_preserved(tensors: list[Tensor]) -> Iterator[None]:
    """torch.autograd.grad also fires retain_grad hooks, so an auxiliary autograd.grad call would add its gradient
    into the .grad (the predictor target) of every tracked state on its path. Restore those .grad afterwards."""
    saved = [t.grad for t in tensors]
    try:
        yield
    finally:
        for t, g in zip(tensors, saved):
            t.grad = g


def centre_per_position(x: Tensor, position: Tensor, w: Tensor, positions: int) -> Tensor:
    """x [rows, D] minus the mean of the rows with weight w at the same chunk position: the episode-specific part."""
    counts = x.new_zeros(positions).index_add_(0, position, w).clamp(min=1)
    sums = x.new_zeros(positions, x.shape[1]).index_add_(0, position, x * w[:, None])
    return x - (sums / counts[:, None])[position]


def without_component_along(g: Tensor, h: Tensor) -> Tensor:
    """g minus its projection onto h, per sample (dim 0). Injected as the gradient at h, it then cannot change |h| to
    first order: d|h|^2 = -2 <h, g> = 0."""
    dims = tuple(range(1, g.dim()))
    along = (g * h).sum(dims, keepdim=True) / h.pow(2).sum(dims, keepdim=True).clamp(min=1e-30)
    return g - along * h


def pool_contexts(rows: list[RefitRows]) -> tuple[Optional[Tensor], Optional[Tensor]]:
    """Concatenate the windows' contexts, padded to one length; a window without one is all padding."""
    present = [r.context for r in rows if r.context is not None]
    if not present:
        return None, None
    length, ref = max(c.shape[1] for c in present), present[0]
    contexts, masks = [], []
    for r in rows:
        n = r.weight.shape[0]
        context = r.context if r.context is not None else ref.new_zeros(n, 0, ref.shape[2])
        mask = r.context_mask if r.context_mask is not None else \
            torch.zeros(n, context.shape[1], dtype=torch.bool, device=ref.device)
        pad = length - context.shape[1]
        contexts.append(F.pad(context, (0, 0, 0, pad)))
        masks.append(F.pad(mask, (0, pad), value=True))
    return torch.cat(contexts), torch.cat(masks)


def flat(state: State) -> Tensor:
    return torch.cat([v.flatten(1) for v in state.values()], dim=1)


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
        self.injection_scale = config.injection_scale   # the current value: SyntheticGradientExtension applies the schedule
        self.inject_centred = config.inject_centred
        self.inject_balanced = config.inject_balanced
        self.inject_orthogonal = config.inject_orthogonal
        self.centre_input = config.full_centre_input
        self.bootstrap_discount = config.bootstrap_discount     # None: follows injection_scale
        self.train_cuts_only = config.train_rows == "cuts"
        self.keep_rows = config.predictor_steps > 1
        self.refit_rows: list[RefitRows] = []       # this batch's training rows, for the extra predictor steps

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

        # Balanced injection, per position: rho = EMA of <ghat_c, target_c> / |target_c|^2 on cut rows (see config)
        self.rho: Tensor
        self.batch_rho_num: Tensor
        self.batch_rho_den: Tensor
        self.register_buffer("rho", torch.zeros(max_positions))
        self.register_buffer("batch_rho_num", torch.zeros(max_positions), persistent=False)
        self.register_buffer("batch_rho_den", torch.zeros(max_positions), persistent=False)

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

    def tracked_tensors(self) -> list[Tensor]:
        return [t for s in self.tracked_states for t in s.leaves.values()]

    def future_loss(self) -> Tensor:
        """Surrogate whose gradient w.r.t. the boundary state is the synthetic gradient. Call at the end of a window."""
        state = self.tracked.sg_state()
        context = self.tracked.peek_sg_context()     # the same tokens the next chunk's track_state will record
        with torch.no_grad():
            # Detach explicitly: torch.func (used by the probe predictor) ignores an outer no_grad
            rows = next(iter(state.values())).shape[0]
            inputs = self._predictor_input({n: t.detach() for n, t in state.items()},
                                           torch.full((rows,), self.position, device=self.g_scale.device))
            ghat = self.predictor(inputs, context)
            if self.inject_centred or self.inject_balanced:
                keep = self.rho[self.position].clamp(0, 1) if self.inject_balanced else 0.0   # share of the mean kept
                ghat = {n: g - (1 - keep) * g.mean(dim=0, keepdim=True) for n, g in ghat.items()}
            if self.inject_orthogonal:
                ghat = {n: without_component_along(g, state[n].detach()) for n, g in ghat.items()}
        # The boundary state starts chunk `position`; ghat is in units of that position's g_scale
        unit = sum((state[n] * ghat[n]).sum() for n in state) * self.g_scale[self.position]
        if self.bootstrap_discount is not None and self.bootstrap_discount != self.injection_scale:
            self._reweight_bootstrap(unit, self.bootstrap_discount - self.injection_scale)
        return unit * self.injection_scale

    def _predictor_input(self, state: State, position: Tensor) -> State:
        """The state as the predictor sees it: with full_centre_input, minus its mean over the rows at the same position."""
        if not self.centre_input:
            return state
        ones = position.new_ones(position.shape, dtype=torch.float32)
        return {n: centre_per_position(t.flatten(1), position, ones, len(self.g_scale)).view_as(t) for n, t in state.items()}

    def _reweight_bootstrap(self, unit: Tensor, weight: float) -> None:
        """The backward of injection_scale * unit puts injection_scale x (ghat's backprop) into this window's targets.
        Add `weight` x that backprop to each tracked state's target, so the total is bootstrap_discount x it."""
        leaves = self.tracked_tensors()
        with grads_preserved(leaves):
            grads = iter(torch.autograd.grad(unit, leaves, retain_graph=True, allow_unused=True))
        for s in self.tracked_states:
            s.target_correction = {}
            for name, t in s.leaves.items():
                g = next(grads)
                s.target_correction[name] = torch.zeros_like(t) if g is None else weight * g

    def window_data(self) -> WindowData:
        """This window's tracked states and their true gradients. Call after the window's backward."""
        states = self.tracked_states
        batch = next(iter(states[0].leaves.values())).shape[0]
        device = next(iter(states[0].leaves.values())).device

        def stack(get) -> State:
            return {name: torch.cat([get(s, name) for s in states]) for name in states[0].leaves}

        def target(s: TrackedState, name: str) -> Tensor:
            t = s.leaves[name]
            g = t.grad if t.grad is not None else torch.zeros_like(t)
            return g if s.target_correction is None else g + s.target_correction[name]

        context, context_mask = pad_contexts([s.context for s in states], batch)
        return WindowData(
            state=stack(lambda s, name: s.leaves[name].detach()),
            target=stack(target),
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
        inputs = self._predictor_input(data.state, data.position)
        pred = self.predictor(inputs, data.context, data.context_mask)
        # MSE, not Huber: the synthetic gradient must estimate the conditional *mean* gradient.
        # Huber regresses towards a median on heavy-tailed targets, biasing/shrinking the large components.
        sq_err = {n: (pred[n] - target[n]).pow(2) for n in pred}
        # Rows are equal-sized. With train_rows="cuts" this is the MSE over cut rows; a window without any (the first,
        # at W_0) gives a zero loss that is still attached to the graph.
        used = data.boundary if self.train_cuts_only else torch.ones_like(data.boundary)
        weight = used.float() / (used.sum() * row_count).clamp(min=1)
        loss = (sum(e.flatten(1).sum(1) for e in sq_err.values()) * weight).sum()
        if self.keep_rows and bool(used.any()):
            keep = lambda t: None if t is None else t[used].detach()
            self.refit_rows.append(RefitRows(
                state={n: t[used] for n, t in inputs.items()}, context=keep(data.context),
                context_mask=keep(data.context_mask), target={n: t[used] for n, t in target.items()}, weight=weight[used]))

        with torch.no_grad():
            if self.inject_balanced:
                self._accumulate_balance(data, pred, target)
            self._add_metrics(metrics, data, pred, target, sq_err)
        return loss

    def refit_loss(self) -> Optional[Tensor]:
        """The batch's predictor loss recomputed on its kept rows and fixed targets (the sum of its windows' losses)."""
        rows = self.refit_rows
        if not rows:
            return None
        context, context_mask = pool_contexts(rows)
        pred = self.predictor({n: torch.cat([r.state[n] for r in rows]) for n in rows[0].state}, context, context_mask)
        target = {n: torch.cat([r.target[n] for r in rows]) for n in rows[0].target}
        row_err = sum((pred[n] - target[n]).pow(2).flatten(1).sum(1) for n in pred)
        return (row_err * torch.cat([r.weight for r in rows])).sum()

    def _accumulate_balance(self, data: WindowData, pred: State, target: State) -> None:
        """This batch's <ghat_c, target_c> and |target_c|^2 per position, on cut rows (where ghat is injected)."""
        w = data.boundary.float()
        p_c = centre_per_position(flat(pred), data.position, w, len(self.rho))
        t_c = centre_per_position(flat(target), data.position, w, len(self.rho))
        self.batch_rho_num.index_add_(0, data.position, (p_c * t_c).sum(1) * w)
        self.batch_rho_den.index_add_(0, data.position, t_c.pow(2).sum(1) * w)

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
        self.refit_rows = []
        if self.inject_balanced:
            seen = self.batch_rho_den > 0
            estimate = (self.batch_rho_num / self.batch_rho_den.clamp(min=1e-30)).clamp(0, 1)
            self.rho.copy_(torch.where(seen, 0.95 * self.rho + 0.05 * estimate, self.rho))
            self.batch_rho_num.zero_()
            self.batch_rho_den.zero_()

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
        p, t = flat(pred), flat(target)
        p_c = centre_per_position(p, data.position, w, len(self.g_scale))
        t_c = centre_per_position(t, data.position, w, len(self.g_scale))

        metrics.add("cos", (F.cosine_similarity(p, t, dim=1) * w).sum(), w.sum())
        # Negative: injecting ghat pushes the state to grow (the surrogate <h, ghat> is linear in h). See inject_orthogonal
        metrics.add("cos_state", (F.cosine_similarity(p, flat(data.state), dim=1) * w).sum(), w.sum())
        metrics.add("cos_centred", (F.cosine_similarity(p_c, t_c, dim=1) * w).sum(), w.sum())
        # Share of the boundary target energy that is episode-specific
        metrics.add("target_centred_frac", (t_c.pow(2).sum(1) * w).sum(), (t.pow(2).sum(1) * w).sum())
        if self.inject_balanced:
            metrics.add("balance_rho", (self.rho[data.position] * w).sum(), w.sum())


def write_gate_parameters(model: nn.Module, tracked: SG_Trackable) -> list[nn.Parameter]:
    """Parameters that scale every write alike: the tracked module's own gates plus the lr gate of the block hosting it
    (a module whose `mem` is the tracked module). The surrogate's gradient on them only sees ghat's batch mean."""
    params = list(tracked.sg_gate_parameters())
    for module in model.modules():
        if getattr(module, "mem", None) is tracked and hasattr(module, "lr_proj"):
            params += list(module.lr_proj.parameters())
    return params


def injection_schedule(config: SyntheticGradientConfig, batch: int) -> float:
    """0 during the warm-up, then a linear ramp up to config.injection_scale."""
    after = batch - config.injection_warmup
    if after < 0:
        return 0.0
    if config.injection_ramp == 0:
        return config.injection_scale
    return config.injection_scale * min(1.0, (after + 1) / config.injection_ramp)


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
        self.batches_done = 0       # drives the injection schedule

        # gate_grads "log"/"block": the surrogate's gradient on the write gates, this window and summed over the batch
        self.gate_params: list[nn.Parameter] = []
        self.window_gate_grads: Optional[tuple[Optional[Tensor], ...]] = None
        self.batch_gate_grads: list[Tensor] = []
        self.final_window = False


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
        if self.config.gate_grads != "pass":
            self.gate_params = [p for m in self._managers() for p in write_gate_parameters(trainer.model, m.tracked)]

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
        scale = injection_schedule(self.config, self.batches_done)
        for manager in self._managers():
            manager.start_episode()
            manager.injection_scale = scale
        self.metrics.add("injection_scale", torch.tensor(scale, device=self.device), 1)
        self.batch_gate_grads = [torch.zeros_like(p) for p in self.gate_params]

    def before_chunk(self, trainer: BaseTrainer) -> None:
        for manager in self._managers():
            manager.track_state()

    def modify_loss(self, trainer: BaseTrainer, loss: torch.Tensor, is_episode_end: bool) -> torch.Tensor:
        self.final_window = is_episode_end
        if is_episode_end:
            return loss
        surrogate = sum(manager.future_loss() for manager in self._managers())
        if self.gate_params:
            with grads_preserved([t for manager in self._managers() for t in manager.tracked_tensors()]):
                self.window_gate_grads = torch.autograd.grad(surrogate, self.gate_params, retain_graph=True,
                                                             allow_unused=True)
        return loss + surrogate

    def post_backward(self, trainer: BaseTrainer) -> None:
        self._handle_gate_grads()
        sg_loss = torch.zeros((), device=trainer.train_config.device)
        for manager in self._managers():
            sg_loss = sg_loss + manager.predictor_loss(self.metrics)
        sg_loss.backward()

    def _handle_gate_grads(self) -> None:
        """After a window's backward: account for (and with "block", remove) the surrogate's gradient on the gates.
        At the episode's last window, before the optimiser clips anything, log injected vs task gradient norms."""
        if self.window_gate_grads is not None:
            for p, g, total in zip(self.gate_params, self.window_gate_grads, self.batch_gate_grads):
                if g is None:
                    continue
                total += g
                if self.config.gate_grads == "block":
                    assert p.grad is not None
                    p.grad -= g
            self.window_gate_grads = None
        if self.final_window and self.gate_params:
            blocked = self.config.gate_grads == "block"
            injected = sum(g.pow(2).sum() for g in self.batch_gate_grads)
            task = sum(((p.grad if p.grad is not None else torch.zeros_like(p)) - (0 if blocked else g)).pow(2).sum()
                       for p, g in zip(self.gate_params, self.batch_gate_grads))
            self.metrics.add("gate_grad_injected", injected.sqrt(), 1)
            self.metrics.add("gate_grad_task", task.sqrt(), 1)

    def after_batch(self, trainer: BaseTrainer, primary_loss: float) -> None:
        torch.nn.utils.clip_grad_norm_(self.optim_params, 1.0)
        self.optimizer.step()
        # predictor_steps > 1: refit the batch's rows to the same targets (they are not recomputed)
        for step in range(self.config.predictor_steps - 1):
            losses = [loss for m in self._managers() if (loss := m.refit_loss()) is not None]
            if not losses:
                break
            loss = torch.stack(losses).sum()
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.optim_params, 1.0)
            self.optimizer.step()
            if step == self.config.predictor_steps - 2:
                self.metrics.add("refit_loss", loss, 1)     # before the last step: how far the refit got
        for manager in self._managers():
            manager.end_batch()
        self.batches_done += 1

    def checkpoint_state(self) -> dict[str, Any]:
        return {
            # g_scale is part of the predictor's target definition, so it must travel with the weights
            "managers": [
                {"predictor": m.predictor.state_dict(), "g_scale": m.g_scale.clone(), "rho": m.rho.clone()}
                for m in self._managers()
            ],
            "optimizer": self.optimizer.state_dict(),
            "batches_done": self.batches_done,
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
            if "rho" in entry:
                manager.rho.copy_(entry["rho"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.batches_done = state.get("batches_done", 0)

    def log_step(self, trainer):
        return self.metrics.read(prefix="sg/")
