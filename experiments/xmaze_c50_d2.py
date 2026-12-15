"""The retention-biased truncated arms of experiments.xmaze_c50_d1 rerun at detach_every=2 (5 cuts instead of 10), with
checkpoints, so their gates can be compared with d1's (experiments/checkpoint_gates.py --experiment d2). Same settings
as xmaze_c50's no_sg_m95, probe_memcond_balanced_v4_m95 and full_cin_bal_v4_m95, which saved no checkpoints.
bptt and bptt_m95 do not depend on detach_every: use d1's.

wandb: project xmaze_c50_d2_sg, one group per arm, one run per (arm, seed), named "{arm}_s{seed}".
Checkpoints: checkpoints/xmaze_c50_d2/{arm}_s{seed}/checkpoint_{0,1000,2000,3000,4000,4999}.pt.

Index i runs ARMS[i % 3] on seed i // 3. 3 arms x 10 seeds: indices 0-29.

    python run_experiment.py experiments.xmaze_c50_d2 --index <i>
"""
import dataclasses

import experiments.xmaze_c50_d1 as d1
from configs import RunConfig
from train import train

PROJECT = "xmaze_c50_d2_sg"
DETACH_EVERY = 2
SEEDS = d1.SEEDS
ARMS = {name: (DETACH_EVERY, *d1.ARMS[name][1:]) for name in ["no_sg_m95", "probe_bal_m95", "full_bal_m95"]}
N_RUNS = len(ARMS) * SEEDS


def index_of(arm: str, seed: int) -> int:
    return seed * len(ARMS) + list(ARMS).index(arm)


def make_config(index: int) -> RunConfig:
    if not 0 <= index < N_RUNS:
        raise ValueError(f"index must be in [0, {N_RUNS}), got {index}")
    arm, seed = list(ARMS)[index % len(ARMS)], index // len(ARMS)
    config = d1.make_config(d1.index_of(arm, seed))
    config.trainer = dataclasses.replace(
        config.trainer,
        project_name=PROJECT,
        checkpoint_path=f"./checkpoints/xmaze_c50_d2/{arm}_s{seed}",
        detach_every=DETACH_EVERY,
    )
    return config


def run(index: int):
    train(make_config(index))
