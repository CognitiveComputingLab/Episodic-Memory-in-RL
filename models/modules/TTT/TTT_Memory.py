import torch
import torch.nn as nn
from torch import Tensor, vmap
from einops import rearrange

from tensordict import TensorDict
from torch.func import functional_call, grad

from typing import Optional, cast

from models import Stateful, where_rows
from models.modules.TTT import MemoryModule

TTT_MemoryState = Optional[TensorDict]


def where_rows_td(mask: Tensor, new: TensorDict, old: TensorDict) -> TensorDict:
    """where_rows for every tensor of a state."""
    return TensorDict({name: where_rows(mask, new[name], t) for name, t in old.items()}, batch_size=old.batch_size)


class TTT_Memory(MemoryModule, Stateful[TTT_MemoryState]):

    def __init__(self, lr: float, memoryModule: nn.Module, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.memoryModule = memoryModule    # 2-layered MLP by default
        self.state: Optional[TensorDict] = None
        self.lr_global = lr
        

    def _read(self, params, q: Tensor):
        return functional_call(self.memoryModule, dict(params), (q,))

    def forward(self, q: Tensor):   # Read
        assert self.state is not None
        return vmap(self._read)(self.state, q)


    def _write(self, params, k: Tensor, v: Tensor, lr: Tensor):
        v_pred = functional_call(self.memoryModule, dict(params), (k,))
        return (lr*((v - v_pred) ** 2).mean(-1, keepdim=True)).mean()   # 2nd mean is where assoc scan?

    @torch.compiler.disable
    def write(self, x: Tensor, k: Tensor, v: Tensor, lr: Tensor):
        grads = vmap(grad(self._write))(self.state, k, v, lr)   # Predict v from k
        self.state = (self.state - self.lr_global * grads)      # Update memory


    def _fresh_state(self, n: int) -> TensorDict:
        params = cast(TensorDict, TensorDict.from_module(self.memoryModule))    # Create a fresh copy of the memory module
        return params.expand(n, *params.shape).clone().flatten_keys(".")        # Each batch needs a different copy

    def reset_state(self, batch: int) -> None:
        self.state = self._fresh_state(batch)

    def reset_state_where(self, mask: Tensor) -> None:
        assert self.state is not None
        self.state = where_rows_td(mask, self._fresh_state(len(mask)), self.state)

    def get_state(self) -> TTT_MemoryState:
        return self.state

    def set_state(self, state: TTT_MemoryState):
        self.state = state

    def detach_state(self) -> None:
        if self.state is not None:
            self.state = self.state.detach()
