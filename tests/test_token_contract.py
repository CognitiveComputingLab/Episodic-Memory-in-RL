"""The contract between training (whole chunks) and sampling (one token group at a time, with caches), and causality.

These pin down the token stacking and state-token indexing of the Decision Transformer family.
"""
import dataclasses

import pytest
import torch

from tests.builders import ACT_DIM, CONTEXT_LEN, ENV, MODEL_CONFIGS, OBS_DIM

STEPS = 2 * CONTEXT_LEN + 2     # two full chunks and a partial one


class ScriptedEnv:
    """Fixed observations and rewards, whatever the action; records the actions taken since the last reset."""

    def __init__(self, steps: int) -> None:
        generator = torch.Generator().manual_seed(0)
        self.obs = torch.randn(steps + 1, OBS_DIM, generator=generator)
        self.rewards = torch.randn(steps, generator=generator)
        self.steps, self.actions = steps, []

    def reset(self):
        self.actions = []
        return self.obs[0].numpy(), {}

    def step(self, action):
        self.actions.append(action)
        t = len(self.actions)
        return self.obs[t].numpy(), self.rewards[t - 1].item(), t == self.steps, False, {}


def build(name: str, **changes):
    torch.manual_seed(0)
    return dataclasses.replace(MODEL_CONFIGS[name], **changes).get_model(ENV)


def forward_in_chunks(model, r, s, a, t):
    model.reset_states(r.shape[0])
    with torch.no_grad():
        return torch.cat([model(*(x[:, i:i + CONTEXT_LEN] for x in (r, s, a, t)))
                          for i in range(0, r.shape[1], CONTEXT_LEN)], dim=1)


@pytest.mark.parametrize("name", ["DTi", "ELMUR", "RATE"])
def test_sampling_predicts_what_training_predicts(name):
    model, env, target = build(name), ScriptedEnv(STEPS), 2
    sampled = []
    hook = model.register_forward_hook(lambda _, args, out: sampled.append(out[:, -1]) if args[1].shape[1] else None)
    model.sample(env, target)
    hook.remove()
    assert model.training and len(sampled) == STEPS

    returns = target - torch.cat([torch.zeros(1), env.rewards[:-1].cumsum(0)])
    trained = forward_in_chunks(model, returns.view(1, -1, 1), env.obs[:-1].unsqueeze(0),
                                torch.tensor(env.actions, dtype=torch.int32).view(1, -1, 1),
                                torch.arange(STEPS).unsqueeze(0))
    torch.testing.assert_close(torch.stack(sampled, dim=1), trained, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("name", list(MODEL_CONFIGS))
def test_predictions_do_not_depend_on_their_own_or_later_tokens(name):
    """The prediction at step k may use r and s up to k and actions up to k - 1."""
    model = build(name)
    torch.manual_seed(1)
    inputs = dict(r=torch.randn(1, STEPS, 1), s=torch.randn(1, STEPS, OBS_DIM),
                  a=torch.randint(0, ACT_DIM, (1, STEPS, 1)), t=torch.arange(STEPS).unsqueeze(0))
    base = forward_in_chunks(model, **inputs)
    for k in range(STEPS):
        changed = dict(inputs, a=inputs["a"].clone(), r=inputs["r"].clone(), s=inputs["s"].clone())
        changed["a"][0, k:] = (changed["a"][0, k:] + 1) % ACT_DIM
        changed["r"][0, k + 1:] += 1
        changed["s"][0, k + 1:] += 1
        torch.testing.assert_close(forward_in_chunks(model, **changed)[:, :k + 1], base[:, :k + 1], atol=1e-6, rtol=0)
