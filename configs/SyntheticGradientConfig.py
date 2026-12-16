from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class SyntheticGradientConfig:
    """Synthetic gradients at the cuts between windows. The predictor is trained only on states that crossed a cut, the
    only ones whose ghat is ever injected (training on others leaked a shared push into the cuts; log, 2026-12-09)."""

    predictor: Literal["full", "probe"] = "full"    # "full": MLP on the whole flat state. "probe": probe-structured (scales with memory size)

    # Probe predictor only
    n_probes: int = 16              # Phase 0 oracle: shared probes at n = 16 leave ~8% of target energy unexplained
    probe_d_model: int = 32         # width of the predictor's probe tokens
    probe_layers: int = 1           # attention/FFN layers over the probe tokens
    probe_context: bool = False     # probes cross-attend to the tokens of the chunk that produced the state
    probe_out_norm: bool = True     # probe with the memory's full read, including its output norm
    # Before choosing where to probe, the probe tokens cross-attend to the context (if probe_context), read the memory
    # at queries of their own, then self-attend and pass an FFN. The probes can then depend on what is in the memory.
    probe_memory_conditioning: bool = False

    predictor_lr: float = 1e-3      # step size of the predictor's own optimiser: how fast ghat learns
    # Predictor optimiser steps per batch, all on that batch's (fixed) targets. The bootstrapped targets can move faster
    # than one step follows (log, 2026-12-14/15).
    predictor_steps: int = 1
    # Multiplies the injected ghat. It is also the bootstrapping discount: a window's targets contain the ghat injected at
    # its end, so credit k cuts ahead is weighted by injection_scale^k. 0: the predictor trains, the model never sees it.
    injection_scale: float = 1.0
    # Inject ghat_c + rho * mean(ghat), where the mean is over the batch's rows at the same chunk position, ghat_c = ghat -
    # mean(ghat), and rho (per position, an EMA over batches, clipped to [0, 1]) is the share of the targets' episode-
    # specific part that ghat captures, <ghat_c, target_c> / |target_c|^2. MSE shrinks the hard-to-predict episode-specific
    # part but keeps the shared part; this shrinks the shared part by the same factor. The means are noisy with few rows
    # per position: watch sg/rows_per_position.
    inject_balanced: bool = False
    # Full predictor only: feed it the state minus its mean over the batch's rows at the same chunk position, i.e. only
    # what differs between episodes. In the raw state the cue is a tiny direction (<1% of the energy) that the MLP never
    # learns to amplify, while it is most of the target (log, 2026-12-10). Shared targets then come from the bias alone.
    full_centre_input: bool = False

    def validate(self) -> None:
        if self.predictor not in ("full", "probe"):
            raise ValueError(f"Unknown synthetic-gradient predictor {self.predictor!r}")
        if self.n_probes < 1 or self.probe_layers < 0:
            raise ValueError("n_probes must be >= 1 and probe_layers >= 0")
        if self.injection_scale < 0.0 or self.predictor_lr <= 0.0:
            raise ValueError("injection_scale must be non-negative and predictor_lr positive")
        if self.full_centre_input and self.predictor != "full":
            raise ValueError("full_centre_input applies to the full predictor only (the probe predictor reads the state)")
        if self.predictor_steps < 1:
            raise ValueError("predictor_steps must be >= 1")
