"""Where does the probe SG start to fail? probe_v4 (experiments/xmaze_c50.py) and a no-SG baseline over corridor length
and cut frequency.

wandb: project xmaze_sg_sweep, one group per (arm, setting): "{arm}_c{corridor}_d{detach_every}" ("bptt_c{corridor}" for
bptt, which ignores detach_every), run name "{group}_s{seed}".
Settings are (min_corridor_len, max_corridor_len, detach_every); the corridor range is half-open, so (6, 7) is corridor 6.
With context_len 5 an episode of corridor c has c + 1 steps, i.e. ceil((c + 1) / 5) chunks and, at detach_every 1,
one cut fewer than that: corridor 6 -> 2 chunks, 1 cut; corridor 11 -> 3 chunks, 2 cuts (corridor 50 at
detach_every 2 -> 11 chunks, 5 cuts).

Arms:
    probe_v4            probe SG predictor, no context, after the momentum-target fix (logs the gates' gradients)
    no_sg               the same truncation with no SG: does the setting need the SG at all?
    bptt                no truncation (full BPTT), no SG: the reference that should succeed
    probe_centred_v4    probe_v4 injecting ghat minus its batch mean (no shared push)
    probe_gateblock_v4  probe_v4 with the surrogate's gradient removed from the write gates (they learn from the task only)
    probe_context_v4    probe_v4 whose probes cross-attend to the tokens that wrote the state (W_0: a learnt null token
                        only), so the predictor can tell chunk positions apart: tests the aliasing explanation of the push
    full_v4             the full-state predictor, for the oracle: does it carry a shared push too?
    probe_cuts_v4       probe_v4 trained on cut rows only (at detach_every 1: drops W_0, whose ghat is never injected)
    probe_noboot_v4     probe_v4 with bootstrap_discount 0: targets are the window's own gradient, ghat still injected
    probe_memcond_cuts_v4  probe_cuts_v4 with context and memory conditioning: the probe tokens cross-attend to the
                        context, read the memory, self-attend and pass an FFN before the probes are chosen
    probe_memcond_balanced_v4       probe_memcond_cuts_v4 with balanced injection (the mean of ghat scaled by rho)
    probe_memcond_balanced_warm_v4  ... plus a warm start: injection 0 for 200 batches, a ramp over 100, with
                                    bootstrapping on throughout

Index i runs RUNS[i]. Indices 0-29: probe_v4, no_sg, bptt on both corridors, seeds 0-4. From 30: corridor 11 (2 cuts),
20 seeds of probe_v4, no_sg, probe_centred_v4 and probe_gateblock_v4 (seeds 0-4 of the first two are not repeated:
training is deterministic), interleaved by seed. From 100: corridor 11, probe_context_v4 then full_v4, seeds 0-19 each
(only full_v4 seed 4, index 124, has been run, through experiments/sg_ground_truth.py). From 140: corridor 11,
probe_cuts_v4 then probe_noboot_v4, seeds 0-19 each. From 180: corridor 11, probe_memcond_cuts_v4, seeds 0-19. From 200: corridor 11,
probe_memcond_balanced_v4 then probe_memcond_balanced_warm_v4, seeds 0-19 each.

    uv run run_experiment.py experiments.xmaze_sg_sweep --index <i>
"""
import dataclasses
from typing import Optional

import experiments.tmaze as tmaze
from configs import RunConfig, SyntheticGradientConfig
from train import train

PROJECT = "xmaze_sg_sweep"
BATCHES = 2000
SEEDS = 5

PROBE_V4 = SyntheticGradientConfig(predictor="probe", gate_grads="log")     # "log" only adds metrics: same training
ARMS: dict[str, tuple[bool, Optional[SyntheticGradientConfig]]] = {      # name -> (truncated, SG config)
    "probe_v4": (True, PROBE_V4),
    "no_sg": (True, None),
    "bptt": (False, None),
    "probe_centred_v4": (True, dataclasses.replace(PROBE_V4, inject_centred=True)),
    "probe_gateblock_v4": (True, dataclasses.replace(PROBE_V4, gate_grads="block")),
    "probe_context_v4": (True, dataclasses.replace(PROBE_V4, probe_context=True)),
    "full_v4": (True, SyntheticGradientConfig(predictor="full", gate_grads="log")),
    "probe_cuts_v4": (True, dataclasses.replace(PROBE_V4, train_rows="cuts")),
    "probe_noboot_v4": (True, dataclasses.replace(PROBE_V4, bootstrap_discount=0.0)),
    "probe_memcond_cuts_v4": (True, dataclasses.replace(PROBE_V4, train_rows="cuts", probe_context=True,
                                                         probe_memory_conditioning=True)),
}
ARMS["probe_memcond_balanced_v4"] = (True, dataclasses.replace(ARMS["probe_memcond_cuts_v4"][1], inject_balanced=True))
ARMS["probe_memcond_balanced_warm_v4"] = (True, dataclasses.replace(
    ARMS["probe_memcond_balanced_v4"][1], injection_warmup=200, injection_ramp=100, bootstrap_discount=1.0))
SETTINGS: list[tuple[int, int, int]] = [     # (min_corridor_len, max_corridor_len, detach_every)
    (6, 7, 1),
    (11, 12, 1),
]
RUNS = [(arm, setting, seed) for arm in ("probe_v4", "no_sg", "bptt") for seed in range(SEEDS) for setting in SETTINGS]
# 2026-12-09: corridor 11 is where probe_v4 failed (s4) and no_sg did not. A failure rate needs more seeds; centring and
# gate blocking test the mechanism (the surrogate's shared push acting through the write gates).
C11 = (11, 12, 1)
RUNS += [(arm, C11, seed) for seed in range(20)
         for arm in ("probe_v4", "no_sg", "probe_centred_v4", "probe_gateblock_v4")
         if not (arm in ("probe_v4", "no_sg") and seed < SEEDS)]
# 2026-12-09: is the shared push aliasing (the predictor can't tell W_0, mid-window and cut states apart)? Context gives
# it the position; the full predictor is the comparison (run through experiments/sg_ground_truth.py).
RUNS += [(arm, C11, seed) for arm in ("probe_context_v4", "full_v4") for seed in range(20)]
# Where does ghat's shared part come from: generalisation from the W_0 rows, or the bootstrapping loop?
RUNS += [(arm, C11, seed) for arm in ("probe_cuts_v4", "probe_noboot_v4") for seed in range(20)]
# 2026-12-10: can probes chosen from the memory's contents tell the states apart?
RUNS += [("probe_memcond_cuts_v4", C11, seed) for seed in range(20)]
# Balanced injection: shrink the shared part of ghat as much as MSE shrinks the episode-specific part
RUNS += [(arm, C11, seed) for arm in ("probe_memcond_balanced_v4", "probe_memcond_balanced_warm_v4")
         for seed in range(20)]


def make_config(index: int) -> RunConfig:
    arm, setting, seed = RUNS[index]
    truncated, synthetic_grads = ARMS[arm]
    min_corridor, max_corridor, detach_every = setting
    group = f"{arm}_c{min_corridor}_d{detach_every}" if truncated else f"{arm}_c{min_corridor}"
    config = tmaze.make_config(seed)

    config.environment = dataclasses.replace(config.environment, min_corridor_len=min_corridor, max_corridor_len=max_corridor)
    config.trainer = dataclasses.replace(
        config.trainer,
        batches=BATCHES,
        project_name=PROJECT,
        group_name=group,
        run_name=f"{group}_s{seed}",
        checkpoint_path=None,       # don't overwrite checkpoints/run_*
        detach_every=detach_every if truncated else None,
        synthetic_grads=synthetic_grads,
    )
    return config


def run(index: int):
    train(make_config(index))
