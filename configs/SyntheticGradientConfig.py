from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class SyntheticGradientConfig:
    predictor: Literal["full", "probe"] = "full"    # "full": MLP on the whole flat state. "probe": probe-structured (scales with memory size)

    # Probe predictor only
    n_probes: int = 16              # Phase 0 oracle: shared probes at n = 16 leave ~8% of target energy unexplained
    probe_d_model: int = 32         # width of the predictor's probe tokens
    probe_layers: int = 1           # attention/FFN layers over the probe tokens
    probe_context: bool = False     # probes cross-attend to the tokens of the chunk that produced the state
    probe_out_norm: bool = True     # probe with the memory's full read, including its output norm

    predictor_lr: float = 1e-3      # step size of the predictor's own optimiser: how fast ghat learns
    # Multiplies the surrogate <h, ghat> in the MODEL's loss. It is also the bootstrapping discount: each window's
    # targets include the next boundary's injected ghat, so credit k cuts ahead is weighted by injection_scale^k.
    injection_scale: float = 1.0

    def validate(self) -> None:
        if self.predictor not in ("full", "probe"):
            raise ValueError(f"Unknown synthetic-gradient predictor {self.predictor!r}")
        if self.n_probes < 1 or self.probe_layers < 0:
            raise ValueError("n_probes must be >= 1 and probe_layers >= 0")
        if self.injection_scale < 0.0 or self.predictor_lr <= 0.0:
            raise ValueError("injection_scale must be non-negative and predictor_lr positive")
