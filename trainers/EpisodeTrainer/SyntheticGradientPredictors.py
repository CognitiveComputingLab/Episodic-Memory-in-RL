from functools import partial
from math import prod
from typing import Callable, Literal, Optional

import torch
import torch.nn as nn
from torch import Tensor
from torch.func import vjp, vmap

from configs import SyntheticGradientConfig
from models.modules.TTT import MemoryModule, ProbeableMemory, SG_Trackable

State = dict[str, Tensor]                       # name -> [b, *shape]
ReadFn = Callable[[State, Tensor], Tensor]      # (one sample's memory weights, queries [n, d]) -> reads [n, d]


OutputClamp = Literal["element", "norm"]


def soft_clamp(g: Tensor) -> Tensor:
    """Bound the predicted gradient to about ±5 (in g_scale units) while staying smooth."""
    return 5 * torch.tanh(g / 5)


def bound_output(ghat: State, mode: OutputClamp) -> State:
    """Bound ghat (in g_scale units) smoothly at about 5.

    "element": each entry separately. Changes the direction when the target's energy sits in a few large entries, which
    capped the episode-specific share ghat could capture at the last cut at 0.48-0.84 on c50 (log, 2026-12-14).
    "norm": scale each sample's whole ghat so its RMS over the full state stays below about 5. Keeps the direction.
    """
    if mode == "element":
        return {name: soft_clamp(g) for name, g in ghat.items()}
    count = sum(g[0].numel() for g in ghat.values())
    # Clamp before the sqrt: the predictor starts at ghat = 0 (zero-initialised heads), where sqrt's gradient is infinite
    rms = (sum(g.flatten(1).pow(2).sum(1) for g in ghat.values()) / count).clamp(min=1e-24).sqrt()     # [b]
    factor = 5 * torch.tanh(rms / 5) / rms
    return {name: g * factor.view(-1, *[1] * (g.dim() - 1)) for name, g in ghat.items()}


class SG_Predictor(nn.Module):
    """Contract shared by the predictors:

        forward(state, context, context_mask) -> ghat, per state tensor, bounded (bound_output), in g_scale units

    state: name -> [b, *shape], detached.  context: [b, T, d] detached tokens of the chunk whose writes produced each
    state, or None.  context_mask: [b, T], True = padding.  Predictors that don't use the context ignore it.
    `last_stats` holds detached scalar diagnostics from the most recent forward (empty if the predictor has none).
    """

    def __init__(self, output_clamp: OutputClamp = "element") -> None:
        super().__init__()
        self.output_clamp: OutputClamp = output_clamp
        self.last_stats: dict[str, Tensor] = {}


class FullStatePredictor(SG_Predictor):
    """MLP on the whole flattened state: 2P -> 32 -> 2P. Parameter count grows with the memory size."""

    def __init__(self, trackable: SG_Trackable, output_clamp: OutputClamp = "element") -> None:
        super().__init__(output_clamp)
        self.shapes = trackable.sg_shapes()
        p = sum(prod(shape) for shape in self.shapes.values())

        last_layer = nn.Linear(32,p)
        self.mlp = nn.Sequential(
            nn.Linear(p, 32),
            nn.GELU(),
            last_layer
        )
        nn.init.zeros_(last_layer.weight)
        nn.init.zeros_(last_layer.bias)

    def forward(self, state: State, context: Optional[Tensor] = None, context_mask: Optional[Tensor] = None) -> State:
        # No per-sample input normalisation: a scale-invariant predictor makes the surrogate
        # <h, ghat(h/||h||)> linear in ||h||, so whenever ghat leans against h the model can lower
        # it without bound by growing the memory state (retention/momentum gates -> 1, then divergence).
        flat = torch.cat([state[name].flatten(1) for name in self.shapes], dim=1)
        pieces = self.mlp(flat).split([prod(shape) for shape in self.shapes.values()], dim=1)
        ghat = {name: piece.view(-1, *shape) for (name, shape), piece in zip(self.shapes.items(), pieces)}
        return bound_output(ghat, self.output_clamp)


def probe_gradients(read_fn: ReadFn, memory: State, p: Tensor, u: Tensor, u_mom: Tensor) -> State:
    """The probe-structured synthetic gradient, for a batch of memory states:

        ghat["memory.*"]   = d/dh sum_i <M_h(p_i), u_i>
        ghat["momentum.*"] = d/dh sum_i <M_h(p_i), u_mom_i>

    This is the "grad operation". Both use the Jacobian at the memory state h (the momentum has the same shape, so
    it shares the probes). `vjp` runs the read once and returns its pullback; applying the pullback to a cotangent u
    gives exactly d/dh <M_h(p), u>, so one forward serves both cotangents.

    memory: param name -> [b, *shape] (detached).  p: [n, d] shared, or [b, n, d] per sample.  u, u_mom: [b, n, d].
    Differentiable w.r.t. p, u and u_mom through ordinary autograd.
    """
    def one_sample(h: State, p: Tensor, u: Tensor, u_mom: Tensor):
        _, pullback = vjp(lambda h: read_fn(h, p), h)
        return pullback(u)[0], pullback(u_mom)[0]

    g_mem, g_mom = vmap(one_sample, in_dims=(0, 0 if p.dim() == 3 else None, 0, 0))(memory, p, u, u_mom)
    return {**{f"memory.{n}": g for n, g in g_mem.items()}, **{f"momentum.{n}": g for n, g in g_mom.items()}}


class MemoryConditioning(nn.Module):
    """Probe tokens look at the context and at the memory itself before the probes are chosen (pre-norm residual):

        z = z + CrossAttn(z, [null; context])        (if use_context)
        z = z + read_out(M_h(query(z)))              the memory's own read at the tokens' queries
        z = z + SelfAttn(z)                          the probes coordinate, having seen the context and the memory
        z = z + FFN(z)

    The read is differentiable in its queries (so `query` learns where to look) but not in h, which is detached.
    """

    def __init__(self, read_fn: ReadFn, d: int, d_model: int, use_context: bool) -> None:
        super().__init__()
        self.read_fn = read_fn
        self.use_context = use_context
        if use_context:
            self.context_in = nn.Linear(d, d_model)
            self.null_context = nn.Parameter(torch.zeros(1, 1, d_model))     # always attendable (W_0 has no context)
            self.cross_norm = nn.LayerNorm(d_model)
            self.cross_attn = nn.MultiheadAttention(d_model, num_heads=1, batch_first=True)
        self.read_norm = nn.LayerNorm(d_model)
        self.query = nn.Linear(d_model, d, bias=False)
        self.read_out = nn.Linear(d, d_model)
        self.self_norm = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, num_heads=1, batch_first=True)
        self.ffn = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 4 * d_model), nn.GELU(),
                                 nn.Linear(4 * d_model, d_model))

    def forward(self, z: Tensor, memory: State, context: Optional[Tensor], context_mask: Optional[Tensor]) -> Tensor:
        b = next(iter(memory.values())).shape[0]
        z = z.expand(b, -1, -1)                                                              # [b, n, d_model]
        if self.use_context:
            keys = self.null_context.expand(b, -1, -1)
            mask = torch.zeros(b, 1, dtype=torch.bool, device=z.device)
            if context is not None:
                if context_mask is None:
                    context_mask = torch.zeros(context.shape[:2], dtype=torch.bool, device=context.device)
                keys = torch.cat([keys, self.context_in(context)], dim=1)
                mask = torch.cat([mask, context_mask], dim=1)
            q = self.cross_norm(z)
            z = z + self.cross_attn(q, keys, keys, key_padding_mask=mask, need_weights=False)[0]
        z = z + self.read_out(vmap(self.read_fn)(memory, self.query(self.read_norm(z))))
        q = self.self_norm(z)
        z = z + self.self_attn(q, q, q, need_weights=False)[0]
        return z + self.ffn(z)


class ProbePredictor(SG_Predictor):
    """Probe-structured predictor. See docs/sg_scalable_predictor_plan.md.

        z_i  learnt probe tokens  (+ cross-attention to the context, if enabled; or MemoryConditioning)
        p_i  = probe_proj(z_i)                        probe queries
        r_i  = read(h, p_i)                           the memory's own read, detached
        t_i  = trunk(z_i + read_in(r_i))              attention/FFN over the probe tokens
        u_i, u_mom_i = head_mem(t_i), head_mom(t_i)   zero-initialised cotangents
        ghat = probe_gradients(read, h, p, u, u_mom)

    It sees the state only through the reads, so its parameter count does not depend on the memory size.
    """

    def __init__(
            self,
            trackable: SG_Trackable,
            n_probes: int,
            d_model: int,
            layers: int,
            use_context: bool,
            out_norm: bool,
            memory_conditioning: bool = False,
            output_clamp: OutputClamp = "element",
            ) -> None:
        super().__init__(output_clamp)

        assert isinstance(trackable, MemoryModule) and isinstance(trackable, ProbeableMemory)
        # Keep only the read: storing the module itself would register it, and its weights, inside the predictor
        self.read_fn: ReadFn = partial(trackable.read_state, detach_norms=True, out_norm=out_norm)
        self.shapes = trackable.sg_shapes()
        d = trackable.query_dim()

        self.tokens = nn.Parameter(torch.randn(n_probes, d_model))     # unit scale: probe_proj must give distinct probes
        self.probe_proj = nn.Linear(d_model, d, bias=False)             # no bias: a shared offset would align all probes

        self.context_attn: Optional[nn.TransformerDecoderLayer] = None
        self.memory_conditioning: Optional[MemoryConditioning] = None
        if memory_conditioning:
            self.memory_conditioning = MemoryConditioning(self.read_fn, d, d_model, use_context)
        elif use_context:
            self.context_in = nn.Linear(d, d_model)
            self.null_context = nn.Parameter(torch.zeros(1, 1, d_model))     # always attendable (W_0 has no context)
            self.context_attn = nn.TransformerDecoderLayer(
                d_model, nhead=1, dim_feedforward=4 * d_model, dropout=0.0, batch_first=True, norm_first=True
            )

        self.read_in = nn.Linear(d, d_model)
        self.trunk = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model, nhead=1, dim_feedforward=4 * d_model, dropout=0.0, batch_first=True, norm_first=True
            ),
            num_layers=layers,
            enable_nested_tensor=False,
        ) if layers > 0 else nn.Identity()

        self.head_mem = nn.Linear(d_model, d)
        self.head_mom = nn.Linear(d_model, d)
        for head in (self.head_mem, self.head_mom):     # zero init -> ghat = 0 at the start
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def _condition(self, b: int, context: Optional[Tensor], context_mask: Optional[Tensor]) -> Tensor:
        """Probe tokens attend to the context: [b, n, d_model]."""
        assert self.context_attn is not None
        keys = self.null_context.expand(b, -1, -1)
        mask = torch.zeros(b, 1, dtype=torch.bool, device=keys.device)
        if context is not None:
            if context_mask is None:
                context_mask = torch.zeros(context.shape[:2], dtype=torch.bool, device=context.device)
            keys = torch.cat([keys, self.context_in(context)], dim=1)
            mask = torch.cat([mask, context_mask], dim=1)
        return self.context_attn(self.tokens.expand(b, -1, -1), keys, memory_key_padding_mask=mask)

    def forward(self, state: State, context: Optional[Tensor] = None, context_mask: Optional[Tensor] = None) -> State:
        memory = {name.removeprefix("memory."): t for name, t in state.items() if name.startswith("memory.")}
        b = next(iter(memory.values())).shape[0]

        if self.memory_conditioning is not None:
            z = self.memory_conditioning(self.tokens, memory, context, context_mask)                  # [b, n, d_model]
        elif self.context_attn is not None:
            z = self._condition(b, context, context_mask)                                              # [b, n, d_model]
        else:
            z = self.tokens                                                                            # [n, d_model]
        p = self.probe_proj(z)                                                                         # [n|b n, d]

        # Reads at the probes, not scale-normalised before the network (log lesson 1). Detached, so the only
        # gradient into the probes is through the Jacobian in probe_gradients.
        reads = vmap(self.read_fn, in_dims=(0, 0 if p.dim() == 3 else None))(memory, p).detach()      # [b, n, d]

        t = self.trunk(z + self.read_in(reads))                                                        # [b, n, d_model]
        u, u_mom = self.head_mem(t), self.head_mom(t)
        ghat = probe_gradients(self.read_fn, memory, p, u, u_mom)

        with torch.no_grad():
            pn = nn.functional.normalize(p, dim=-1)
            n = pn.shape[-2]
            cos = (pn @ pn.transpose(-1, -2)).sum((-1, -2)) - n         # off-diagonal sum
            self.last_stats = {
                "probe_cos": cos.mean() / max(n * (n - 1), 1),
                "u_norm": u.norm(dim=-1).mean(),
                "u_mom_norm": u_mom.norm(dim=-1).mean(),
            }
        return bound_output({name: ghat[name] for name in self.shapes}, self.output_clamp)


def build_predictor(trackable: SG_Trackable, config: SyntheticGradientConfig) -> SG_Predictor:
    if config.predictor == "full":
        return FullStatePredictor(trackable, config.output_clamp)
    if config.predictor == "probe":
        return ProbePredictor(
            trackable, config.n_probes, config.probe_d_model, config.probe_layers,
            use_context=config.probe_context, out_norm=config.probe_out_norm,
            memory_conditioning=config.probe_memory_conditioning, output_clamp=config.output_clamp,
        )
    raise ValueError(f"Unknown synthetic-gradient predictor {config.predictor!r}")
