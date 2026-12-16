import torch
from torch import Tensor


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
