"""Whole training runs on a toy environment: every dataset and model, staggered streams, checkpointing and resuming."""
import dataclasses
import sys

import pytest
import torch

from configs import EnvConfig, SyntheticGradientConfig
from datahandling.datasets.configs import EpisodeDatasetConfig, EpisodeStreamConfig, SubsequenceDatasetConfig
from tests.builders import CONTEXT_LEN, DTI, ENV, MODEL_CONFIGS, make_trainer
from tests.test_data import OBS, ToySource
from tests.test_token_contract import ScriptedEnv
from trainers import Trainer

SG = SyntheticGradientConfig(predictor="probe", n_probes=4, probe_d_model=8, probe_context=True, inject_balanced=True)


@dataclasses.dataclass
class ToyEnvConfig(EnvConfig):
    """Episodes of 4 to 11 steps; the observations are small enough to learn from."""

    max_action: int = ENV.max_action
    max_ep_len: int = ENV.max_ep_len
    reward_scaling: int = 1

    env_id = ENV.env_id
    obs_dim = OBS
    act_dim = ENV.act_dim
    is_discrete = ENV.is_discrete

    def get_env(self):
        raise NotImplementedError("see toy_evaluation")

    def get_datasource(self):
        source = ToySource([11, 4, 6, 9])
        source.obs_std = lambda: torch.full((OBS,), 3000.0).numpy()
        return source


@pytest.fixture(autouse=True)
def toy_evaluation(monkeypatch):
    def make_eval_env(*_):
        env = ScriptedEnv(5)
        env.obs = env.obs[:, :OBS]
        return env
    monkeypatch.setattr(sys.modules[Trainer.__module__], "make_eval_env", make_eval_env)


def run(dataset, model=DTI, on_step=lambda trainer, batch, loss: None, **train):
    """Train, and return the trainer and its losses."""
    from trainers.synthetic_gradients import SyntheticGradientExtension
    torch.manual_seed(0)
    sg = train.pop("synthetic_grads", None)
    trainer = make_trainer(model, env_config=ToyEnvConfig(), dataset_config=dataset, batch_size=8,
                           extensions=[SyntheticGradientExtension(sg)] if sg else [], **{**dict(batches=12), **train})
    losses, step = [], trainer.train_step

    def train_step(batch):
        losses.append(step(batch))
        on_step(trainer, batch, losses[-1])
        return losses[-1]

    trainer.train_step = train_step
    trainer.train()
    return trainer, losses


@pytest.mark.parametrize("model", ["DTi", "ELMUR", "RATE"])
@pytest.mark.parametrize("dataset", [EpisodeStreamConfig(0, 1), EpisodeStreamConfig(0, 2), EpisodeDatasetConfig(0)],
                         ids=["stream1", "stream2", "episodes"])
def test_memory_models_train_on_every_dataset(model, dataset):
    _, losses = run(dataset, MODEL_CONFIGS[model], batches=60, lr=1e-2, eval_every=25)
    assert sum(losses[-10:]) < sum(losses[:10])


def test_subsequences_train_a_memoryless_model():
    """Through train_step only: DecisionTransformer.sample is broken (see the TO-DO in its _embed_and_stack)."""
    torch.manual_seed(0)
    trainer = make_trainer(MODEL_CONFIGS["DT"], env_config=ToyEnvConfig(), batch_size=8, lr=1e-2)
    batches = SubsequenceDatasetConfig(0, sequence_len=CONTEXT_LEN).get_batches(
        ToyEnvConfig().get_datasource(), 1, 8, CONTEXT_LEN, seed=0)
    losses = [trainer.train_step(next(batches)) for _ in range(60)]
    assert sum(losses[-10:]) < sum(losses[:10])


def test_a_row_does_not_depend_on_where_the_others_are():
    """A row of a staggered stream gets the predictions it would get playing its episode alone."""
    trainer, _ = run(EpisodeStreamConfig(0, 1), batches=1)
    model = trainer.model
    batches = EpisodeStreamConfig(0, 1).get_batches(ToyEnvConfig().get_datasource(), 1, 8, CONTEXT_LEN, seed=3)
    model.reset_states(8)
    history: dict[int, list] = {}
    with torch.no_grad():
        for _ in range(10):
            batch = next(batches)
            model.reset_states_where(batch.starts)
            inputs = (batch.returns, batch.states, batch.actions, batch.timesteps)
            together = model.unroll(*inputs)
            for row in range(8):
                if batch.starts[row]:
                    history[row] = []
                history[row].append([x[row:row + 1] for x in inputs])
                with model.preserved_state():
                    model.reset_states(1)
                    alone = [model.unroll(*x) for x in history[row]][-1]
                torch.testing.assert_close(together[row:row + 1], alone, rtol=1e-4, atol=1e-5)


def test_the_loss_weights_every_step_alike_whatever_the_padding():
    """The gradient is that of sum(step losses) / (B x L), also while some rows are still idle."""
    trainer = make_trainer(DTI, env_config=ToyEnvConfig(), batch_size=8)
    trainer.optim.step = lambda: None
    batches = EpisodeStreamConfig(0, 1).get_batches(ToyEnvConfig().get_datasource(), 1, 8, CONTEXT_LEN, seed=0)
    batch = next(batches)
    assert 0 < batch.mask.mean() < 0.5
    trainer.train_step(batch)
    got = {n: p.grad.clone() for n, p in trainer.model.named_parameters() if p.grad is not None}
    trainer.model.zero_grad()
    trainer.model.reset_states(8)
    pred = trainer.model.unroll(batch.returns, batch.states, batch.actions, batch.timesteps)
    per_step = torch.nn.functional.cross_entropy(pred.flatten(0, 1), batch.actions.flatten().long(), reduction="none")
    (per_step * batch.mask.flatten()).sum().div(batch.mask.numel()).backward()
    for n, p in trainer.model.named_parameters():
        if p.grad is not None:
            torch.testing.assert_close(got[n], p.grad, rtol=1e-4, atol=1e-8)


def test_training_is_deterministic_with_synthetic_gradients():
    runs = [run(EpisodeStreamConfig(0, 1), synthetic_grads=SG, batches=25, eval_every=10)[1] for _ in range(2)]
    assert runs[0] == runs[1]


def test_checkpoint_and_resume(tmp_path, monkeypatch):
    trainer, _ = run(EpisodeStreamConfig(0, 1), batches=8, synthetic_grads=SG, checkpoint_path=str(tmp_path),
                     checkpoint_every=5)
    assert {p.name for p in tmp_path.iterdir()} == {"checkpoint_0.pt", "checkpoint_5.pt", "checkpoint_7.pt",
                                                    "checkpoint_latest.pt"}
    latest, restored, starts = str(tmp_path / "checkpoint_latest.pt"), {}, []
    restore = Trainer._restore

    def recording_restore(self, checkpoint):
        restore(self, checkpoint)
        restored.update({n: t.clone() for n, t in self.model.state_dict().items()})

    monkeypatch.setattr(Trainer, "_restore", recording_restore)
    run(EpisodeStreamConfig(0, 1), batches=12, resume_from=latest, synthetic_grads=SG,
        on_step=lambda trainer, batch, loss: starts.append(batch.starts.all().item()))
    assert len(starts) == 4                     # batches 8 to 11
    assert starts[0]                            # the streams restart, so no memory is carried into the wrong episode
    assert all(torch.equal(restored[n], t) for n, t in trainer.model.state_dict().items())
    with pytest.raises(ValueError, match="extension mismatch"):
        run(EpisodeStreamConfig(0, 1), resume_from=latest)


def test_old_checkpoints_are_rejected(tmp_path):
    path = tmp_path / "old.pt"
    torch.save({"batch": 3, "runtime_state_format": "episodic-memory-in-rl-v1"}, path)
    with pytest.raises(ValueError, match="pre-training-refactor"):
        run(EpisodeStreamConfig(0, 1), resume_from=str(path))


def test_config_builds_the_trainer_with_its_extensions():
    from trainers.synthetic_gradients import SyntheticGradientExtension
    base = make_trainer(DTI).train_config
    for sg, expected in ((None, []), (SG, [SyntheticGradientExtension])):
        trainer = dataclasses.replace(base, synthetic_grads=sg).get_trainer(DTI.get_model(ENV), DTI, ENV, None)
        assert [type(e) for e in trainer.extensions] == expected
