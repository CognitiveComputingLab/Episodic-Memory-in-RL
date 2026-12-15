"""Synthetic gradients on corridor-50 at detach_every=1: every chunk boundary is a cut (11 chunks, 10 cuts), so the
cue at t = 0 must cross 10 cuts to reach the junction. The harder testbed asked for after m = 0.95 made c50 at
detach_every=2 solvable without SG (log, 2026-12-11).

wandb: project xmaze_c50_d1_sg, one group per arm, one run per (arm, seed), named "{arm}_s{seed}".
Checkpoints: checkpoints/xmaze_c50_d1/{arm}_s{seed}/checkpoint_{0,1000,2000,3000,4000,4999}.pt.

Arms (every SG arm trains the predictor on cut rows only, train_rows="cuts"):
    bptt            full BPTT over the episode, no SG: the true gradient
    no_sg           truncated BPTT at detach_every=1, no SG: the baseline
    probe           memory- and context-conditioned probe predictor (probe_memcond_cuts_v4 in xmaze_c50)
    probe_bal       probe with balanced injection (probe_memcond_balanced_v4)
    full            full-state predictor, centred input, orthogonal injection (full_cin_v4 + cut rows)
    full_bal        full with balanced injection (full_cin_bal_v4)
    <arm>_m95       the same arm with the memory retention gate initialised near 0.95 through its bias
                    (DTi_Config.gate_init); every other gate, including the write lr, keeps its default init
    <arm>_normclamp the SG arm (probe, probe_bal, full, full_bal) with output_clamp="norm": ghat bounded by its RMS
                    over the whole state, keeping its direction, instead of elementwise (log, 2026-12-14/15)

Arms come in blocks, each indexed after the ones before it, so adding a block keeps every earlier index (and any queue
built on them) pointing at the same run. Within a block of n arms, index i runs arm i % n on seed i // n, so a queue
interleaves the arms.
    indices 0-119     the 12 original arms x 10 seeds
    indices 120-159   the 4 *_normclamp arms x 10 seeds (added 2026-12-15)

    python run_experiment.py experiments.xmaze_c50_d1 --index <i>
"""
import dataclasses
from typing import Optional

import experiments.tmaze as tmaze
from configs import RunConfig, SyntheticGradientConfig
from train import train

PROJECT = "xmaze_c50_d1_sg"
BATCHES = 5000
SEEDS = 10
CHECKPOINT_EVERY = 1000     # plus the last batch (BaseTrainer always saves batches - 1)
GATES = {"m": 0.95}       # memory retention only; the write lr gate keeps its default init

PROBE = SyntheticGradientConfig(predictor="probe", train_rows="cuts", probe_context=True,
                                probe_memory_conditioning=True)
FULL = SyntheticGradientConfig(predictor="full", train_rows="cuts", inject_orthogonal=True, full_centre_input=True)
BASE_ARMS: dict[str, tuple[Optional[int], Optional[SyntheticGradientConfig]]] = {     # name -> (detach_every, SG)
    "bptt": (None, None),
    "no_sg": (1, None),
    "probe": (1, PROBE),
    "probe_bal": (1, dataclasses.replace(PROBE, inject_balanced=True)),
    "full": (1, FULL),
    "full_bal": (1, dataclasses.replace(FULL, inject_balanced=True)),
}
# name -> (detach_every, SG config, gate_init)
Arm = tuple[Optional[int], Optional[SyntheticGradientConfig], Optional[dict[str, float]]]
BLOCKS: list[dict[str, Arm]] = [
    {
        **{name: (*arm, None) for name, arm in BASE_ARMS.items()},
        **{f"{name}_m95": (*arm, GATES) for name, arm in BASE_ARMS.items()},
    },
    {
        f"{name}_normclamp": (detach_every, dataclasses.replace(sg, output_clamp="norm"), None)
        for name, (detach_every, sg) in BASE_ARMS.items() if sg is not None
    },
]
ARMS: dict[str, Arm] = {name: arm for block in BLOCKS for name, arm in block.items()}
N_RUNS = len(ARMS) * SEEDS


def index_of(arm: str, seed: int) -> int:
    offset = 0
    for block in BLOCKS:
        if arm in block:
            return offset + seed * len(block) + list(block).index(arm)
        offset += len(block) * SEEDS
    raise KeyError(arm)


def arm_and_seed(index: int) -> tuple[str, int]:
    if not 0 <= index < N_RUNS:
        raise ValueError(f"index must be in [0, {N_RUNS}), got {index}")
    for block in BLOCKS:
        if index < len(block) * SEEDS:
            return list(block)[index % len(block)], index // len(block)
        index -= len(block) * SEEDS
    raise AssertionError("unreachable")


def make_config(index: int) -> RunConfig:
    arm, seed = arm_and_seed(index)
    detach_every, synthetic_grads, gate_init = ARMS[arm]
    config = tmaze.make_config(seed)

    config.environment = dataclasses.replace(config.environment, min_corridor_len=50, max_corridor_len=51)
    config.trainer = dataclasses.replace(
        config.trainer,
        batches=BATCHES,
        project_name=PROJECT,
        group_name=arm,
        run_name=f"{arm}_s{seed}",
        checkpoint_every=CHECKPOINT_EVERY,
        checkpoint_path=f"./checkpoints/xmaze_c50_d1/{arm}_s{seed}",
        detach_every=detach_every,
        synthetic_grads=synthetic_grads,
    )
    if gate_init is not None:
        config.model = dataclasses.replace(config.model, gate_init=gate_init)
    return config


def run(index: int):
    train(make_config(index))
