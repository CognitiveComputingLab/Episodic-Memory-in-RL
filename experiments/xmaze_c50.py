"""Synthetic gradients on the corridor-50 T-maze: the cue (t = 0) and the junction (t ~ 50) are 5 truncation cuts apart.

wandb layout: one project per experiment, one group per arm, one run per (arm, seed). Grouping by "Group" in the
UI aggregates seeds within an arm; the nested config (train.synthetic_grads.*) is still there for finer slicing.

Arms:
    no_sg                truncated BPTT (detach every 2 chunks), no SG: nothing carries credit across a cut
    bptt                 full BPTT over the episode, no SG: the reference that should succeed
    probe_v4             truncated + probe SG predictor (no context): the reference after the target fix
    probe_centred_v4     probe_v4, injecting ghat minus its batch mean: no shared (cue-independent) push
    probe_warmup_v4      probe_v4, injection 0 for 1000 batches, then a linear ramp to 1 over 500
    probe_disc0.5_v4     probe_v4 with injection_scale 0.5 (bootstrapping discount 0.5)
    probe_cuts_v4        probe_v4 trained on cut rows only: drops W_0 and the mid-window states, whose ghat is never
                         injected (the source of the shared push on corridor 11; log, 2026-12-09)
    probe_cuts_warmboot_v4  probe_cuts_v4 with probe_warmup_v4's schedule, but bootstrapping stays on (discount 1)
                         during the warm-up: the predictor learns the bootstrapped chain while the model trains as
                         no_sg. (In probe_warmup_v4 the discount followed the injection, so the warm-up fitted
                         local-only targets: the shared ones.)
    probe_memcond_cuts_v4  probe_cuts_v4 with context and memory conditioning: the probe tokens cross-attend to the
                         context, read the memory, self-attend and pass an FFN before the probes are chosen
    probe_memcond_balanced_v4       probe_memcond_cuts_v4 with balanced injection (the mean of ghat scaled by rho)
    probe_memcond_balanced_warm_v4  ... plus probe_cuts_warmboot_v4's warm start (injection 0 for 1000 batches, a
                                    ramp over 500, bootstrapping on throughout)
    full_v4              truncated + the full-state predictor (MLP on the flat state), default options: does it still
                         diverge after the v4 fixes? (full_v2/_v3 diverged on 3/5 seeds)
    full_orth_v4         full_v4 injecting ghat minus its component along the state, per tensor: the injected gradient
                         can no longer reward growing the memory (log, 2026-12-10)
    full_cin_v4          full_orth_v4 with its input centred per chunk position over the batch: the predictor sees only
                         what differs between episodes (on c50, the cue)
    full_cin_bal_v4      full_cin_v4 trained on cut rows only, with balanced injection (the probe arms' best setup)
    <base>_<gate><value> a base arm with a memory gate initialised near a value through its bias (GATE_INIT): m95 / m99
                         memory retention 0.95 / 0.99, s90 momentum retention 0.9, lr10 write step size 0.1
Group suffixes in this project:
    (none)  pre-fix runs (2026-12-04 code)
    _v2     after the 2026-12-08 stability fixes (per-position g_scale stepped once per batch, out-norm probe reads)
    _v3     same code as _v2 plus the sg/cos, sg/cos_centred and sg/target_centred_frac metrics (no behaviour change)
    _v4     after the momentum-target fix (targets are partial derivatives on attached states too); remedies for the
            cue-erasing feedback loop found by experiments/sg_ground_truth.py (log, 2026-12-08)

Index i runs ARMS[i % len(ARMS)] on seed i // len(ARMS), so a queue interleaves the arms (equal machine load).
Adding an arm changes this mapping; runs are identified by their wandb names, "{arm}_s{seed}".

    uv run run_experiment.py experiments.xmaze_c50 --index <i>
"""
import dataclasses
from typing import Optional

import experiments.tmaze as tmaze
from configs import RunConfig, SyntheticGradientConfig
from train import train

PROJECT = "xmaze_c50_sg"
BATCHES = 5000

PROBE = SyntheticGradientConfig(predictor="probe")
ARMS: dict[str, tuple[Optional[int], Optional[SyntheticGradientConfig]]] = {     # name -> (detach_every, SG config)
    "no_sg": (2, None),
    "bptt": (None, None),
    "probe_v4": (2, PROBE),
    "probe_centred_v4": (2, dataclasses.replace(PROBE, inject_centred=True)),
    "probe_warmup_v4": (2, dataclasses.replace(PROBE, injection_warmup=1000, injection_ramp=500)),
    "probe_disc0.5_v4": (2, dataclasses.replace(PROBE, injection_scale=0.5)),
    "probe_cuts_v4": (2, dataclasses.replace(PROBE, train_rows="cuts")),
    "probe_cuts_warmboot_v4": (2, dataclasses.replace(PROBE, train_rows="cuts", injection_warmup=1000,
                                                      injection_ramp=500, bootstrap_discount=1.0)),
    "probe_memcond_cuts_v4": (2, dataclasses.replace(PROBE, train_rows="cuts", probe_context=True,
                                                     probe_memory_conditioning=True)),
}
ARMS["probe_memcond_balanced_v4"] = (2, dataclasses.replace(ARMS["probe_memcond_cuts_v4"][1], inject_balanced=True))
ARMS["probe_memcond_balanced_warm_v4"] = (2, dataclasses.replace(
    ARMS["probe_memcond_balanced_v4"][1], injection_warmup=1000, injection_ramp=500, bootstrap_discount=1.0))
ARMS["full_v4"] = (2, SyntheticGradientConfig(predictor="full"))
ARMS["full_orth_v4"] = (2, SyntheticGradientConfig(predictor="full", inject_orthogonal=True))
ARMS["full_cin_v4"] = (2, dataclasses.replace(ARMS["full_orth_v4"][1], full_centre_input=True))
ARMS["full_cin_bal_v4"] = (2, dataclasses.replace(ARMS["full_cin_v4"][1], train_rows="cuts", inject_balanced=True))

# Gate-initialisation arms: a base arm with the memory gates' biases set so they start near the given value
# (DTi_Config.gate_init). Every other weight is identical to the base arm's for the same seed.
GATE_INIT: dict[str, dict[str, float]] = {}
for base, suffix, gates in [("no_sg", "m95", {"m": 0.95}), ("no_sg", "m99", {"m": 0.99}), ("no_sg", "s90", {"s": 0.9}),
                            ("no_sg", "lr10", {"lr": 0.1}), ("probe_memcond_balanced_v4", "m95", {"m": 0.95}),
                            ("full_cin_bal_v4", "m95", {"m": 0.95})]:
    name = f"{base}_{suffix}"
    ARMS[name], GATE_INIT[name] = ARMS[base], gates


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
    if arm in GATE_INIT:
        config.model = dataclasses.replace(config.model, gate_init=GATE_INIT[arm])
    return config


def run(index: int):
    train(make_config(index))
