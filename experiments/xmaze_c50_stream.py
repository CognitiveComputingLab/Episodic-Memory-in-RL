"""Synthetic gradients on the corridor-50 T-maze with one window per batch: the cue (t = 0) and the junction (t = 50) are 11
chunks apart, and gradients are cut between every two chunks.

This repeats the arms of the old xmaze_c50_d1 (git tag pre-training-refactor) on the streaming trainer. Don't compare the
truncated arms with those runs batch for batch: there a batch was 64 whole episodes and one update, here it is one window
from each of 66 rows. BATCHES plays about as many episodes as the old runs' 5000 batches did, in 11 times as many updates.
bptt still trains on whole episodes, exactly as before.

wandb: project xmaze_c50_stream, one group per arm, one run per (arm, seed), named "{arm}_s{seed}".

Arms:
    bptt            full BPTT over the episode, no SG: the true gradient
    no_sg           truncated BPTT, no SG: the baseline
    probe           memory- and context-conditioned probe predictor
    probe_bal       probe with balanced injection
    full            full-state predictor with centred input. The old arm also injected ghat orthogonally to the state, which
                    stopped it diverging (log, 2026-12-10). That option is gone, and full_bal diverged on seed 0 at batch
                    880 (log, 2026-12-16): watch sg/target
    full_bal        full with balanced injection
    <arm>_m95       the same arm with the memory retention gate initialised near 0.95 through its bias

Index i runs arm i % len(ARMS) on seed i // len(ARMS), so a queue interleaves the arms.

    python run_experiment.py experiments.xmaze_c50_stream --index <i>
"""
import dataclasses
from typing import Optional

import experiments.tmaze as tmaze
from configs import DatasetConfig, RunConfig, SyntheticGradientConfig
from datahandling.datasets.configs import EpisodeDatasetConfig, EpisodeStreamConfig
from train import train

PROJECT = "xmaze_c50_stream"
SEEDS = 10
WINDOWS = 11                        # per episode: 51 steps in windows of one 5-step chunk
EPISODE_BATCHES = 5000              # bptt: batches of 64 whole episodes
BATCHES = EPISODE_BATCHES * WINDOWS
STREAM_BATCH_SIZE = 6 * WINDOWS     # 6 rows at every position of the episode, in every batch


@dataclasses.dataclass(frozen=True)
class Arm:
    synthetic_grads: Optional[SyntheticGradientConfig] = None
    truncated: bool = True
    gate_init: Optional[dict[str, float]] = None

    @property
    def dataset(self) -> DatasetConfig:
        return EpisodeStreamConfig(workers=1, window_chunks=1) if self.truncated else EpisodeDatasetConfig(workers=4)


PROBE = SyntheticGradientConfig(predictor="probe", probe_context=True, probe_memory_conditioning=True)
FULL = SyntheticGradientConfig(predictor="full", full_centre_input=True)
ARMS: dict[str, Arm] = {
    "bptt": Arm(truncated=False),
    "no_sg": Arm(),
    "probe": Arm(PROBE),
    "probe_bal": Arm(dataclasses.replace(PROBE, inject_balanced=True)),
    "full": Arm(FULL),
    "full_bal": Arm(dataclasses.replace(FULL, inject_balanced=True)),
}
ARMS.update({f"{name}_m95": dataclasses.replace(arm, gate_init={"m": 0.95}) for name, arm in ARMS.items()})
N_RUNS = len(ARMS) * SEEDS


def index_of(arm: str, seed: int) -> int:
    return seed * len(ARMS) + list(ARMS).index(arm)


def make_config(index: int) -> RunConfig:
    if not 0 <= index < N_RUNS:
        raise ValueError(f"index must be in [0, {N_RUNS}), got {index}")
    name, seed = list(ARMS)[index % len(ARMS)], index // len(ARMS)
    arm = ARMS[name]
    config = tmaze.make_config(seed)

    config.environment = dataclasses.replace(config.environment, min_corridor_len=50, max_corridor_len=51)
    config.model = dataclasses.replace(config.model, gate_init=arm.gate_init)
    config.dataset = arm.dataset
    per_episode = WINDOWS if arm.truncated else 1       # batches that play as much data as one batch of whole episodes
    config.trainer = dataclasses.replace(
        config.trainer,
        batches=EPISODE_BATCHES * per_episode,
        batch_size=STREAM_BATCH_SIZE if arm.truncated else 64,
        eval_every=100 * per_episode,
        checkpoint_every=1000 * per_episode,
        checkpoint_path=f"./checkpoints/{PROJECT}/{name}_s{seed}",
        project_name=PROJECT,
        group_name=name,
        run_name=f"{name}_s{seed}",
        synthetic_grads=arm.synthetic_grads,
    )
    return config


def run(index: int):
    train(make_config(index))
