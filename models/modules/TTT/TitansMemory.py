import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor, vmap

#from tensordict._td import TensorDict
from tensordict import TensorDict
from torch.func import functional_call, grad

from typing import Optional, cast

from models import Stateful
from models.modules.TTT import MemoryModule, SG_Trackable, ProbeableMemory

TitansMemoryState = tuple[Optional[TensorDict],Optional[TensorDict]]

class TitansMemory(MemoryModule, Stateful[TitansMemoryState], SG_Trackable, ProbeableMemory):

    def __init__(self, e_dim: int, lr: float, memoryModule: nn.Module, sg_track: bool = False, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.sg_track = sg_track            # SG_Trackable flag (set here: the mixin's __init__ would never be called)
        self.memoryModule = memoryModule    # 2-layered MLP by default. Its weights are also the learnt initial memory state
        self.memory_state: Optional[TensorDict] = None
        self.momentum_state: Optional[TensorDict] = None
        self._param_names = [name for name, _ in memoryModule.named_parameters()]   # canonical order of the SG state
        self._sg_context: list[Tensor] = []     # tokens written since the last chunk start (for the SG predictor)

        self.m_retain_proj: nn.Module = nn.Sequential(nn.Linear(e_dim, 1), nn.Sigmoid())   # memory retention gate
        self.s_retain_proj: nn.Module = nn.Sequential(nn.Linear(e_dim, 1), nn.Sigmoid())   # momentum retention gate

        self.lr_global = lr

        self.qk_norm = nn.RMSNorm(e_dim)    # Normalisation needed for stability. Could be here or in the hosting block
        self.v_norm   = nn.RMSNorm(e_dim, elementwise_affine=False)
        self.out_norm = nn.RMSNorm(e_dim)


    @staticmethod
    def _norm(norm: nn.RMSNorm, x: Tensor, detach: bool) -> Tensor:
        weight = norm.weight.detach() if detach and norm.weight is not None else norm.weight
        return F.rms_norm(x, norm.normalized_shape, weight, norm.eps)

    def read_state(self, params, q: Tensor, detach_norms: bool = False, out_norm: bool = True) -> Tensor:
        # The one read path: used by forward() and, with detached norm gains, by the synthetic-gradient predictor
        read = functional_call(self.memoryModule, dict(params), (self._norm(self.qk_norm, q, detach_norms),))
        return self._norm(self.out_norm, read, detach_norms) if out_norm else read

    def forward(self, q: Tensor):   # Read
        assert self.memory_state is not None
        return vmap(self.read_state)(self.memory_state, q)

    def _write(self, params, k: Tensor, v: Tensor, lr: Tensor):
        v_pred = functional_call(self.memoryModule, dict(params), (self.qk_norm(k),))
        return (lr*((v - v_pred) ** 2).mean(-1, keepdim=True)).mean()

    @torch.compiler.disable
    def write(self, x: Tensor, k: Tensor, v: Tensor, lr: Tensor):
        assert self.memory_state is not None and self.momentum_state is not None
        if self.sg_track and self.training:
            self._sg_context.append(x.detach())     # the tokens that produce the next state: context for its SG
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
        self._sg_context = []

    def reset_state_at(self, indices: list[int]) -> None:
        assert self.memory_state is not None and self.momentum_state is not None
        fresh_mem, fresh_momem = self._fresh_state(len(indices))
        self._sg_context = []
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

    # ---- SG_Trackable: the state is the memory weights plus the momentum, "memory.<param>" / "momentum.<param>"

    def sg_shapes(self) -> dict[str, torch.Size]:
        shapes = dict(self.memoryModule.named_parameters())
        return {f"{part}.{name}": shapes[name].shape for part in ("memory", "momentum") for name in self._param_names}

    def sg_state(self) -> dict[str, Tensor]:
        assert self.memory_state is not None and self.momentum_state is not None
        return {f"{part}.{name}": td[name]
                for part, td in (("memory", self.memory_state), ("momentum", self.momentum_state))
                for name in self._param_names}

    def get_trackable(self) -> dict[str, Tensor]:
        # Rebind the carried state to fresh nodes, so each tensor's .grad is the gradient through its *later* uses only:
        # the partial derivative w.r.t. that part of the state, as a boundary state (a fresh leaf) already gets.
        # Without this, an attached momentum's .grad also collects the path through this chunk's memory, which was
        # computed from it (memory = m_retain * memory + momentum): the memory gradient counted twice.
        self.memory_state = self.memory_state.apply(self._trackable)
        self.momentum_state = self.momentum_state.apply(self._trackable)
        return self.sg_state()

    @staticmethod
    def _trackable(t: Tensor) -> Tensor:
        if not t.requires_grad:
            return t.requires_grad_()   # detached after the last chunk: a leaf
        t = t.view_as(t)                # attached (W_0, mid-window): an identity node; gradients still flow upstream
        t.retain_grad()
        return t

    def sg_gate_parameters(self) -> list[nn.Parameter]:
        return [*self.m_retain_proj.parameters(), *self.s_retain_proj.parameters()]

    def peek_sg_context(self) -> Optional[Tensor]:
        return torch.cat(self._sg_context, dim=1) if self._sg_context else None

    def take_sg_context(self) -> Optional[Tensor]:
        context = self.peek_sg_context()
        self._sg_context = []
        return context

    # ---- ProbeableMemory

    def query_dim(self) -> int:
        return self.qk_norm.normalized_shape[0]
    
