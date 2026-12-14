from dataclasses import dataclass
from typing import Literal, Optional


@dataclass(frozen=True)
class SyntheticGradientConfig:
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
    # Multiplies the surrogate <h, ghat> in the MODEL's loss.
    injection_scale: float = 1.0
    # Weight of the next boundary's ghat in each window's predictor targets: credit k cuts ahead is weighted by
    # discount^k. None: the same as injection_scale (the targets are then exactly the gradients the model received).
    # Any other value costs one extra backward per window, to separate the injected part from the window's own gradient.
    bootstrap_discount: Optional[float] = None
    # Schedule: injection is 0 for the first injection_warmup batches, then ramps linearly to injection_scale over
    # injection_ramp batches. Lets the predictor fit before ghat steers the model (and before targets bootstrap).
    injection_warmup: int = 0
    injection_ramp: int = 0
    # Inject ghat minus its mean over the batch (all rows share the cut's chunk position): only what differs between
    # episodes steers the model. A shared, episode-independent push is never injected.
    inject_centred: bool = False
    # Inject ghat_c + rho * mean(ghat), where ghat_c = ghat - mean(ghat) and rho (per chunk position, an EMA over
    # batches, clipped to [0, 1]) is the share of the targets' episode-specific part that ghat captures,
    # <ghat_c, target_c> / |target_c|^2. MSE shrinks the hard-to-predict episode-specific part but keeps the shared
    # part; this shrinks the shared part by the same factor. rho = 0 is inject_centred, rho = 1 plain injection.
    inject_balanced: bool = False
    # Inject each state tensor's ghat minus its component along that tensor (per sample), so the injected gradient can
    # rotate the state but not grow or shrink it. Without it the full predictor learns ghat anti-aligned with the state:
    # the surrogate then rewards growing the memory, drives the retention gates to 1 and the run diverges (log, 2026-12-10).
    inject_orthogonal: bool = False
    # Full predictor only: feed it the state minus its mean over the batch's rows at the same chunk position, i.e. only
    # what differs between episodes. In the raw state the cue is a tiny direction (<1% of the energy) that the MLP never
    # learns to amplify, while it is most of the target (log, 2026-12-10). Shared targets then come from the bias alone.
    full_centre_input: bool = False
    # The write gates (retention, write step size) scale every write alike, so the surrogate's gradient on them only
    # sees ghat's batch mean. "log": also log sg/gate_grad_injected vs sg/gate_grad_task. "block": log, and remove the
    # surrogate's gradient from the gates (they then learn from the task loss only). Costs one extra backward per window.
    gate_grads: Literal["pass", "log", "block"] = "pass"
    # Which tracked states train the predictor. "cuts": only states that crossed a cut, i.e. those whose ghat is ever
    # injected (drops W_0 and mid-window states, whose different inputs and targets could leak into the cuts' ghat).
    train_rows: Literal["all", "cuts"] = "all"

    def validate(self) -> None:
        if self.predictor not in ("full", "probe"):
            raise ValueError(f"Unknown synthetic-gradient predictor {self.predictor!r}")
        if self.n_probes < 1 or self.probe_layers < 0:
            raise ValueError("n_probes must be >= 1 and probe_layers >= 0")
        if self.injection_scale < 0.0 or self.predictor_lr <= 0.0:
            raise ValueError("injection_scale must be non-negative and predictor_lr positive")
        if self.gate_grads not in ("pass", "log", "block"):
            raise ValueError(f"Unknown gate_grads mode {self.gate_grads!r}")
        if self.injection_warmup < 0 or self.injection_ramp < 0:
            raise ValueError("injection_warmup and injection_ramp must be non-negative")
        if self.bootstrap_discount is not None and self.bootstrap_discount < 0.0:
            raise ValueError("bootstrap_discount must be non-negative")
        if self.inject_centred and self.inject_balanced:
            raise ValueError("inject_centred and inject_balanced are alternatives")
        if self.full_centre_input and self.predictor != "full":
            raise ValueError("full_centre_input applies to the full predictor only (the probe predictor reads the state)")
        if self.train_rows not in ("all", "cuts"):
            raise ValueError(f"Unknown train_rows {self.train_rows!r}")
