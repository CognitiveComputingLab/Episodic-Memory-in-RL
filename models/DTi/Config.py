import math
import torch.nn as nn

from dataclasses import dataclass, field
import inspect
from typing import Callable, Optional
from configs import EnvConfig
from models.DT import DT_Config
from models.DTi.DTi import DecisionTitan

BlockBuilder = Callable[..., nn.ModuleList]
_LAYOUTS: dict[str, BlockBuilder] = {}

def register_layout(layout_id: str):
    def deco(fn: BlockBuilder) -> BlockBuilder:
        if layout_id in _LAYOUTS:
            raise ValueError(f"layout '{layout_id}' already registered")
        _LAYOUTS[layout_id] = fn
        return fn
    return deco

@dataclass
class DTi_Config(DT_Config):

    block_layout: str
    titan_layers: list[int]
    num_persistent: int
    mini_batch_size: int
    # Initial value of the memory gates, set through each gate's bias (its weights keep their random init, so the
    # gate still varies around this value with the token). Keys: "m" memory retention, "s" momentum retention,
    # "lr" write step size. None or a missing key: PyTorch's default init.
    gate_init: Optional[dict[str, float]] = field(default=None, kw_only=True)

    @property
    def memory_update_interval(self) -> int:
        """Number of residual-stream tokens between fast-memory writes."""
        return self.mini_batch_size

    def get_model(self, env_config: EnvConfig):
        from models.DT.embeddings import ActionEmbed, RTG_Embed, StateEmbed, TimeEmbed, ActionUnembed

        model = DecisionTitan(
            context_len=self.context_len,
            embed_dim=self.embed_dim,
            num_persistent=self.num_persistent,
            act_dim=env_config.act_dim,
            obs_dim=env_config.obs_dim,
            max_action=env_config.max_action,
            max_ep_len=env_config.max_ep_len,
            is_discrete=env_config.is_discrete,
            time_embed=TimeEmbed(self, env_config),
            rtg_embed=RTG_Embed(env_config, self.embed_dim),
            state_embed=StateEmbed(env_config, self.embed_dim),
            action_embed=ActionEmbed(env_config, self.embed_dim),
            action_unembed=ActionUnembed(env_config, self.embed_dim),
            blocks=self.build_blocks(self.block_layout, self)
        )
        if self.gate_init:
            set_gate_init(model, self.gate_init)
        return model

    @staticmethod
    def build_blocks(layout_id: str, config: "DTi_Config") -> nn.ModuleList:
        if layout_id not in _LAYOUTS:
            raise ValueError(layout_id + " is not a registered layout.")
        fn = _LAYOUTS[layout_id]
        needed = inspect.signature(fn).parameters.keys()
        missing = {name for name in needed if not hasattr(config, name)}
        if missing:
            raise TypeError(f"layout '{layout_id}' needs {missing}, not found on {type(config).__name__}")
        return fn(**{name: getattr(config, name) for name in needed})


def set_gate_init(model: nn.Module, gate_init: dict[str, float]) -> None:
    """Set each memory gate's bias to logit(value): the gate is sigmoid(Linear(x)), so it starts near that value."""
    from models.DTi.MAL_Block import MAL_Block
    from models.modules.TTT.TitansMemory import TitansMemory
    unknown = set(gate_init) - {"m", "s", "lr"}
    if unknown:
        raise ValueError(f"gate_init keys must be m, s or lr, not {unknown}")
    for module in model.modules():
        gates = {"m": module.m_retain_proj, "s": module.s_retain_proj} if isinstance(module, TitansMemory) else \
                {"lr": module.lr_proj} if isinstance(module, MAL_Block) else {}
        for name, gate in gates.items():
            if name in gate_init:
                value = gate_init[name]
                nn.init.constant_(gate[0].bias, math.log(value / (1 - value)))
