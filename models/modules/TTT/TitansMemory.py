import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor, vmap

#from tensordict._td import TensorDict
from tensordict import TensorDict
from torch.func import functional_call, grad

from typing import Optional, cast

from models import Stateful
from models.modules.TTT import MemoryModule, FlattenableState, SG_Trackable

TitansMemoryState = tuple[Optional[TensorDict],Optional[TensorDict]]

class TitansMemory(MemoryModule, Stateful[TitansMemoryState], FlattenableState, SG_Trackable):

    def __init__(self, e_dim: int, lr: float, memoryModule: nn.Module, sg_track: bool = False, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.sg_track = sg_track            # SG_Trackable flag (set here: the mixin's __init__ would never be called)
        self.memoryModule = memoryModule    # 2-layered MLP by default. Its weights are also the learnt initial memory state
        self.memory_state: Optional[TensorDict] = None
        self.momentum_state: Optional[TensorDict] = None

        self.m_retain_proj: nn.Module = nn.Sequential(nn.Linear(e_dim, 1), nn.Sigmoid())   # memory retention gate
        self.s_retain_proj: nn.Module = nn.Sequential(nn.Linear(e_dim, 1), nn.Sigmoid())   # momentum retention gate

        self.lr_global = lr

        self.qk_norm = nn.RMSNorm(e_dim)    # Normalisation needed for stability. Could be here or in the hosting block
        self.v_norm   = nn.RMSNorm(e_dim, elementwise_affine=False)
        self.out_norm = nn.RMSNorm(e_dim)


    def _read(self, params, q: Tensor):
        read = functional_call(self.memoryModule, dict(params), (q,))
        return self.out_norm(read)

    def forward(self, q: Tensor):   # Read
        assert self.memory_state is not None
        return vmap(self._read)(self.memory_state, self.qk_norm(q)) 

    def _write(self, params, k: Tensor, v: Tensor, lr: Tensor):
        v_pred = functional_call(self.memoryModule, dict(params), (self.qk_norm(k),))
        return (lr*((v - v_pred) ** 2).mean(-1, keepdim=True)).mean()

    @torch.compiler.disable
    def write(self, x: Tensor, k: Tensor, v: Tensor, lr: Tensor):
        assert self.memory_state is not None and self.momentum_state is not None
        m_retain = self.m_retain_proj(x).mean(dim=1).squeeze(-1)        # Calculate a global decay by meaning from each token (!)
        s_retain = self.s_retain_proj(x).mean(dim=1).squeeze(-1)        # TO-DO: update these to calculate value based on chunk

        grads = vmap(grad(self._write))(self.memory_state, k, self.v_norm(v), lr)            # Predict v from k
        self.momentum_state = s_retain * self.momentum_state - self.lr_global * grads   # Update momentum
        self.memory_state = m_retain * self.memory_state + self.momentum_state          # Update memory


    def _fresh_state(self, n: int) -> tuple[TensorDict, TensorDict]:
        params = cast(TensorDict, TensorDict.from_module(self.memoryModule))    # Create a fresh copy of the memory module
        memory = params.expand(n, *params.shape).clone().flatten_keys(".")      # Each batch needs a different copy
        #momentum = TensorDict.new_zeros(memory)
        momentum = memory.new_zeros(n) 


        return memory, momentum

    def reset_state(self, batch: int) -> None:
        self.memory_state, self.momentum_state = self._fresh_state(batch)

    def reset_state_at(self, indices: list[int]) -> None:
        assert self.memory_state is not None and self.momentum_state is not None
        fresh_mem, fresh_momem = self._fresh_state(len(indices))
        idx = torch.as_tensor(list(indices), dtype=torch.long, device=self.memory_state.device)

        # Create a new state to avoid autograd issues - claude
        self.memory_state = TensorDict(    
            {name: t.index_copy(0, idx, fresh_mem[name]) for name, t in self.memory_state.items()},
            batch_size=self.memory_state.batch_size,
        )
        self.momentum_state = TensorDict(    
            {name: t.index_copy(0, idx, fresh_momem[name]) for name, t in self.momentum_state.items()},
            batch_size=self.momentum_state.batch_size,
        )

    def get_state(self) -> TitansMemoryState:
        return self.memory_state, self.momentum_state

    def set_state(self, state: TitansMemoryState):
        self.memory_state, self.momentum_state = state

    def detach_state(self) -> None:
        if self.memory_state is not None:
            assert self.momentum_state is not None
            self.memory_state = self.memory_state.detach()
            self.momentum_state = self.momentum_state.detach()

    def _leaves(self) -> list[Tensor]:
        assert self.memory_state is not None and self.momentum_state is not None
        return [v for td in (self.memory_state, self.momentum_state) for v in td.values()]


    def flat_state(self) -> Tensor:                      # [b, 2P], keeps graph
        return torch.cat([v.flatten(1) for v in self._leaves()], dim=1)

    def flat_size(self) -> int:
        # memory state + momentum state
        return sum(p.numel() for p in self.memoryModule.parameters()) * 2

    def get_trackable(self) -> list[Tensor]:
        """Call at chunk start so .grad is available on the carried state after backward."""
        leaves = self._leaves()
        for v in leaves:
            if v.requires_grad:
                v.retain_grad()      # fresh/reset state: non-leaf attached to the init params
            else:
                v.requires_grad_()   # state that was detached after the last chunk
        return leaves
    
