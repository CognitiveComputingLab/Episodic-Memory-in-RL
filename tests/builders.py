"""Tiny configs shared by the tests: no dataset files, no GPU."""
from types import SimpleNamespace

from models.DT import DT_Config
from models.DTi.Config import DTi_Config
from models.ELMUR import ELMUR_Config
from models.RATE import RATE_Config

CONTEXT_LEN = 3
OBS_DIM, ACT_DIM = 3, 3
MAX_EP_LEN = 30

ENV = SimpleNamespace(env_id="xmaze", act_dim=ACT_DIM, obs_dim=OBS_DIM, max_action=1, max_ep_len=MAX_EP_LEN,
                      is_discrete=True)

_BASE = dict(context_len=CONTEXT_LEN, torch_compile=False, layers=2, heads=1, embed_dim=8,
             time_embed="global_sinusoidal")
DTI = DTi_Config(**_BASE, block_layout="sg_blocks", titan_layers=[0], num_persistent=1, mini_batch_size=3 * CONTEXT_LEN)
MODEL_CONFIGS = {
    "DT": DT_Config(**_BASE),
    "DTi": DTI,
    "ELMUR": ELMUR_Config(**_BASE, elmur_layers=[0], num_memory_tokens=2, lr=0.5),
    "RATE": RATE_Config(**_BASE, num_memory_tokens=4, mem_heads=1),      # not a multiple of 3: see RATE_Config
}
