"""Phase 1 of docs/sg_scalable_predictor_plan.md: probe vs full synthetic-gradient predictor on the tmaze config.

Indices 0-19 interleave the two predictors over seeds 0-9 (both see the same machine load): index i runs
PREDICTORS[i % 2] on seed i // 2. Indices 20-29 are the control on seeds 0-9: the full predictor still trains,
but injection_scale = 0, so the model never sees ghat and nothing carries credit across the cut.

    uv run run_experiment.py experiments.tmaze_sg_compare --index <i>
"""
import dataclasses

import experiments.tmaze as tmaze
from configs import SyntheticGradientConfig
from train import train

PREDICTORS = ("full", "probe")
GROUP = "sg_probe_phase1"


def run(index: int):
    if index < 20:
        name, seed = PREDICTORS[index % 2], index // 2
        sg = SyntheticGradientConfig(predictor=name)
    else:
        name, seed = "control", index - 20
        sg = SyntheticGradientConfig(predictor="full", injection_scale=0.0)

    config = tmaze.make_config(seed)
    config.trainer = dataclasses.replace(
        config.trainer,
        group_name=GROUP,
        run_name=f"{name}_{seed}",
        checkpoint_path=None,       # don't overwrite checkpoints/run_*
        synthetic_grads=sg,
    )
    train(config)
