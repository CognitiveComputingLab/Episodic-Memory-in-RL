"""Synthetic gradients on the corridor-50 T-maze: the cue (t = 0) and the junction (t ~ 50) are 5 truncation cuts apart.

wandb layout: one project per experiment, one group per arm, one run per (arm, seed). Grouping by "Group" in the
UI aggregates seeds within an arm; the nested config (train.synthetic_grads.*) is still there for finer slicing.

Arms:
    no_sg                truncated BPTT (detach every 2 chunks), no SG: nothing carries credit across a cut
    bptt                 full BPTT over the episode, no SG: the reference that should succeed
    full_v3              truncated + full-state SG predictor
    probe_v3             truncated + probe SG predictor (probes read through the full read, incl. its output norm)
    probe_ctx_v3         probe_v3 + probes cross-attend to the chunk that produced the state
    probe_ctx_big_v3     probe_ctx_v3 with 4x the probes, 2x the width and 2 trunk layers: is capacity the limit?
Group suffixes in this project:
    (none)  pre-fix runs (2026-12-04 code)
    _v2     after the 2026-12-08 stability fixes (per-position g_scale stepped once per batch, out-norm probe reads)
    _v3     same code as _v2 plus the sg/cos, sg/cos_centred and sg/target_centred_frac metrics (no behaviour change)

Index i runs ARMS[i % len(ARMS)] on seed i // len(ARMS), so a queue interleaves the arms (equal machine load).

    uv run run_experiment.py experiments.xmaze_c50 --index <i>
"""
import dataclasses
from typing import Optional

import experiments.tmaze as tmaze
from configs import RunConfig, SyntheticGradientConfig
from train import train

PROJECT = "xmaze_c50_sg"
BATCHES = 5000

PROBE_CTX = SyntheticGradientConfig(predictor="probe", probe_context=True)
ARMS: dict[str, tuple[Optional[int], Optional[SyntheticGradientConfig]]] = {     # name -> (detach_every, SG config)
    "no_sg": (2, None),
    "bptt": (None, None),
    "full_v3": (2, SyntheticGradientConfig(predictor="full")),
    "probe_v3": (2, SyntheticGradientConfig(predictor="probe")),
    "probe_ctx_v3": (2, PROBE_CTX),
    "probe_ctx_big_v3": (2, dataclasses.replace(PROBE_CTX, n_probes=64, probe_d_model=64, probe_layers=2)),
}


def index_of(arm: str, seed: int) -> int:
    return seed * len(ARMS) + list(ARMS).index(arm)


def make_config(index: int) -> RunConfig:
    arm, seed = list(ARMS)[index % len(ARMS)], index // len(ARMS)
    detach_every, synthetic_grads = ARMS[arm]
    config = tmaze.make_config(seed)

    config.environment = dataclasses.replace(config.environment, min_corridor_len=50, max_corridor_len=51)
    config.trainer = dataclasses.replace(
        config.trainer,
        batches=BATCHES,
        project_name=PROJECT,
        group_name=arm,
        run_name=f"{arm}_s{seed}",
        checkpoint_path=None,       # don't overwrite checkpoints/run_*
        detach_every=detach_every,
        synthetic_grads=synthetic_grads,
    )
    return config


def run(index: int):
    train(make_config(index))
