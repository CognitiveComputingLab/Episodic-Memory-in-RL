from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from configs import SyntheticGradientConfig
from models.modules.TTT import SG_Trackable
from trainers.synthetic_gradients.MetricSums import MetricSums
from trainers.synthetic_gradients.Predictors import State, build_predictor


@dataclass
class Cut:
    """The state a module carried out of a window, as the predictor saw it when its gradient was injected there. The
    predictor is trained on the same inputs one batch later, when the next window has produced the target."""
    inputs: State               # name -> [B, *shape], detached
    context: Optional[Tensor]   # [B, T, d] tokens of the chunk whose writes produced the state
    position: Tensor            # [B] index, within the episode, of the chunk the state enters
    active: Tensor              # [B] 1.0 where the episode continues past the cut. Other rows count for nothing.


def flat(state: State) -> Tensor:
    return torch.cat([t.flatten(1) for t in state.values()], dim=1)


def per_row(x: Tensor, like: Tensor) -> Tensor:
    """x [B] shaped to broadcast against like [B, ...]."""
    return x.view(-1, *[1] * (like.dim() - 1))


def centre_per_position(x: Tensor, position: Tensor, w: Tensor, positions: int) -> Tensor:
    """x [B, ...] minus the mean of the rows with weight w at the same chunk position: the episode-specific part."""
    rows = x.flatten(1)
    counts = rows.new_zeros(positions).index_add_(0, position, w).clamp(min=1)
    sums = rows.new_zeros(positions, rows.shape[1]).index_add_(0, position, rows * w[:, None])
    return (rows - (sums / counts[:, None])[position]).view_as(x)


class CutManager(nn.Module):
    """Synthetic gradients for one tracked module. With S_i the state entering window i and L_i that window's loss, the
    predictor P(S_i) estimates the gradient of all loss from window i onwards with respect to S_i. In the batch that
    plays window i:

        begin_window     S_i becomes a leaf
        surrogate        <S_{i+1}, P(S_{i+1})>, added to L_i: its backward injects P(S_{i+1}) as dL_future/dS_{i+1}
        (backward)       S_i.grad = dL_i/dS_i + (dS_{i+1}/dS_i)^T P(S_{i+1}): the target for P(S_i)
        predict, loss    train P(S_i) on it
        end_batch        step the statistics; S_{i+1} becomes the pending cut

    Targets are normalised per chunk position (g_scale is a vector): gradients near the decision are orders of magnitude
    larger than far from it, and one shared scale would put the important ones far outside the predictors' bound.
    """

    def __init__(self, tracked: SG_Trackable, config: SyntheticGradientConfig, max_positions: int,
                 chunk_tokens: int) -> None:
        super().__init__()
        self.tracked = tracked
        self.predictor = build_predictor(tracked, config)
        self.injection_scale = config.injection_scale
        self.inject_balanced = config.inject_balanced
        self.centre_input = config.full_centre_input
        self.chunk_tokens = chunk_tokens

        self.cut: Optional[Cut] = None          # the state that entered this window (None in the first batch)
        self.next_cut: Optional[Cut] = None     # the state that leaves it
        self.leaves: State = {}                 # the entering state itself, as the model uses it: .grad is the target

        # Per chunk position: EMA of the target gradient RMS. The predictor is trained against target / g_scale.
        self.g_scale: Tensor
        self.register_buffer("g_scale", torch.zeros(max_positions))
        # Balanced injection, per position: EMA of <ghat_c, target_c> / |target_c|^2 (c: centred per position)
        self.rho: Tensor
        self.register_buffer("rho", torch.zeros(max_positions))

    # ---- the steps of a batch

    def begin_window(self) -> None:
        if self.cut is not None:
            self.leaves = {name: t.requires_grad_() for name, t in self.tracked.sg_state().items()}

    def surrogate(self, position: Tensor, ends: Tensor) -> Tensor:
        """Loss term whose gradient w.r.t. the state leaving the window is the synthetic gradient. position [B]: the
        chunk each row plays next."""
        state = self.tracked.sg_state()
        context = self.tracked.sg_context()
        if context is not None:
            context = context[:, -self.chunk_tokens:]
        position = position.clamp(max=len(self.g_scale) - 1)        # only rows that have ended can be beyond
        active = (~ends).float()
        with torch.no_grad():
            # Detach explicitly: torch.func (used by the probe predictor) ignores an outer no_grad
            inputs = {name: t.detach() for name, t in state.items()}
            if self.centre_input:
                inputs = {name: self._centred(t, position, active) for name, t in inputs.items()}
            self.next_cut = Cut(inputs, context, position, active)
            ghat = self.predictor(inputs, context)
            if self.inject_balanced:
                ghat = {name: self._balanced(g, self.next_cut) for name, g in ghat.items()}
            scale = self.injection_scale * self.g_scale[position] * active      # ghat is in units of g_scale
        return torch.stack([(t * ghat[name] * per_row(scale, t)).sum() for name, t in state.items()]).sum()

    @torch.no_grad()
    def targets(self) -> State:
        """What P(S_i) should have been, in g_scale units. Call after the backward. A position seen for the first time
        starts at its own RMS, so its first targets are already unit scale."""
        assert self.cut is not None
        grads = self._leaf_grads()
        rms, seen = self._rms_per_position(grads)
        self.g_scale.copy_(torch.where((self.g_scale == 0) & seen, rms, self.g_scale))
        scale = self.g_scale[self.cut.position].clamp(min=1e-12)        # 0 only where no row is active
        return {name: g / per_row(scale, g) for name, g in grads.items()}

    def predict(self) -> State:
        assert self.cut is not None
        return self.predictor(self.cut.inputs, self.cut.context)

    def loss(self, pred: State, target: State) -> Tensor:
        """MSE, not Huber: the synthetic gradient must estimate the conditional *mean* gradient. Huber regresses towards
        a median on heavy-tailed targets, biasing/shrinking the large components."""
        assert self.cut is not None
        row_err = (flat(pred) - flat(target)).pow(2).mean(1)
        return (row_err * self.cut.active).sum() / self.cut.active.sum().clamp(min=1)

    @torch.no_grad()
    def update_statistics(self, pred: State, target: State) -> None:
        """Step the EMAs, once per batch: a runaway in the bootstrapped targets can then move g_scale by only ~1%.
        pred: the prediction before the predictor trained on this batch."""
        rms, seen = self._rms_per_position(self._leaf_grads())
        ema = 0.99 * self.g_scale + 0.01 * torch.minimum(rms, 2 * self.g_scale)
        self.g_scale.copy_(torch.where(seen, ema, self.g_scale))
        if self.inject_balanced:
            assert self.cut is not None
            position, active = self.cut.position, self.cut.active
            p_c, t_c = self._centred(flat(pred), position, active), self._centred(flat(target), position, active)
            captured = torch.zeros_like(self.rho).index_add_(0, position, (p_c * t_c).sum(1) * active)
            energy = torch.zeros_like(self.rho).index_add_(0, position, t_c.pow(2).sum(1) * active)
            estimate = (captured / energy.clamp(min=1e-30)).clamp(0, 1)
            self.rho.copy_(torch.where(energy > 0, 0.95 * self.rho + 0.05 * estimate, self.rho))

    def end_batch(self) -> None:
        self.cut, self.next_cut, self.leaves = self.next_cut, None, {}

    # ---- helpers

    def _centred(self, x: Tensor, position: Tensor, active: Tensor) -> Tensor:
        return centre_per_position(x, position, active, len(self.g_scale))

    def _balanced(self, ghat: Tensor, cut: Cut) -> Tensor:
        """Scale the part of ghat shared by the rows at a position by rho (see SyntheticGradientConfig)."""
        specific = self._centred(ghat, cut.position, cut.active)
        return specific + per_row(self.rho[cut.position].clamp(0, 1), ghat) * (ghat - specific)

    def _leaf_grads(self) -> State:
        return {name: t.grad if t.grad is not None else torch.zeros_like(t) for name, t in self.leaves.items()}

    def _rms_per_position(self, grads: State) -> tuple[Tensor, Tensor]:
        """RMS over the active rows at each position, and which positions have any."""
        assert self.cut is not None
        position, active = self.cut.position, self.cut.active
        total = torch.zeros_like(self.g_scale).index_add_(0, position, flat(grads).pow(2).mean(1) * active)
        count = torch.zeros_like(self.g_scale).index_add_(0, position, active)
        return (total / count.clamp(min=1)).sqrt().clamp(min=1e-12), count > 0

    @torch.no_grad()
    def add_metrics(self, metrics: MetricSums, pred: State, target: State) -> None:
        """Diagnostics of one prediction, over the active rows. Described in docs/synthetic_gradients_log.md, Section 6."""
        assert self.cut is not None
        position, w = self.cut.position, self.cut.active
        rows = w.sum()
        p, t, h = flat(pred), flat(target), flat({name: x.detach() for name, x in self.leaves.items()})

        metrics.add("loss", ((p - t).pow(2).mean(1) * w).sum(), rows)
        for name, x in (("hat", p), ("target", t), ("state_in", h)):
            metrics.add(name, (x.abs().mean(1) * w).sum(), rows)
        metrics.add("g_scale", (self.g_scale[position] * w).sum(), rows)
        # How far apart the per-position scales are: the dynamic range one shared scale would have had to cover
        has_scale = (self.g_scale > 0).any()
        smallest = torch.where(self.g_scale > 0, self.g_scale, torch.inf).min()
        metrics.add("g_scale_spread", self.g_scale.max() / smallest, has_scale)
        # The size of the groups that the per-position means (balanced injection, centred input) are taken over
        per_position = torch.zeros_like(self.g_scale).index_add_(0, position, w)
        metrics.add("rows_per_position", rows, (per_position > 0).sum())

        # Per state tensor: ||ghat - g||^2 / ||g||^2 (about 1 - R^2 for that tensor)
        for name in pred:
            error = (pred[name] - target[name]).flatten(1).pow(2).sum(1)
            energy = target[name].flatten(1).pow(2).sum(1)
            metrics.add(f"rel_sq_err/{name}", (error * w).sum(), (energy * w).sum())

        # Does ghat point the right way, and does it get the episode-specific part right? That part ("centred") is what
        # credit assignment needs. A predictor can fit the shared part well and still have cos_centred ~ 0.
        p_c, t_c = self._centred(p, position, w), self._centred(t, position, w)
        metrics.add("cos", (F.cosine_similarity(p, t, dim=1) * w).sum(), rows)
        metrics.add("cos_centred", (F.cosine_similarity(p_c, t_c, dim=1) * w).sum(), rows)
        metrics.add("target_centred_frac", (t_c.pow(2).sum(1) * w).sum(), (t.pow(2).sum(1) * w).sum())
        # Clearly negative: injecting ghat rewards growing the state, because the surrogate <h, ghat> is linear in h.
        # That is how the full predictor diverged on c50 (log, 2026-12-10).
        metrics.add("cos_state", (F.cosine_similarity(p, h, dim=1) * w).sum(), rows)
        if self.inject_balanced:
            metrics.add("balance_rho", (self.rho[position] * w).sum(), rows)
        for name, value in self.predictor.last_stats.items():
            metrics.add(name, value, 1)
