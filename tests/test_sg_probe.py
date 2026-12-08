"""Tests for the synthetic-gradient extension and the probe-structured predictor (docs/sg_scalable_predictor_plan.md)."""
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from configs import SyntheticGradientConfig
from models.modules.TTT import titans_mlp, TitansMemory
from trainers.EpisodeTrainer import SyntheticGradientExtension
from trainers.EpisodeTrainer.SyntheticGradientExtension import MetricSums, SG_ModuleManager
from trainers.EpisodeTrainer.SyntheticGradientPredictors import ProbePredictor, probe_gradients

D, B, T = 8, 3, 5
POSITIONS = 10

PREDICTORS = {
    "full": SyntheticGradientConfig(predictor="full"),
    "probe": SyntheticGradientConfig(predictor="probe", n_probes=4, probe_d_model=16),
    "probe_raw_read": SyntheticGradientConfig(predictor="probe", n_probes=4, probe_d_model=16, probe_out_norm=False),
    "probe_context": SyntheticGradientConfig(predictor="probe", n_probes=4, probe_d_model=16, probe_context=True),
}


def make_memory(seed: int = 0) -> TitansMemory:
    torch.manual_seed(seed)
    memory = titans_mlp(ff_mult=4, sg_track=True)(D)
    assert isinstance(memory, TitansMemory)
    return memory


def write(memory: TitansMemory) -> torch.Tensor:
    x, k, v = (torch.randn(B, T, D) for _ in range(3))
    memory.write(x, k, v, torch.rand(B, T, 1))
    return x


def memory_weights(memory: TitansMemory) -> dict[str, torch.Tensor]:
    assert memory.memory_state is not None
    return {name: t.detach() for name, t in memory.memory_state.items()}


def probe_predictor(memory: TitansMemory, config: SyntheticGradientConfig) -> ProbePredictor:
    return ProbePredictor(memory, config.n_probes, config.probe_d_model, config.probe_layers,
                          use_context=config.probe_context, out_norm=config.probe_out_norm)


def test_sg_state_matches_shapes():
    memory = make_memory()
    memory.reset_state(B)
    write(memory)

    state, shapes = memory.sg_state(), memory.sg_shapes()
    assert list(state) == list(shapes)
    assert sum(t[0].numel() for t in state.values()) == 2 * sum(p.numel() for p in memory.memoryModule.parameters())
    for name, t in state.items():
        assert t.shape == (B, *shapes[name])


def test_forward_is_read_state():
    memory = make_memory()
    memory.reset_state(B)
    write(memory)
    q = torch.randn(B, T, D)

    assert memory.memory_state is not None
    expected = torch.stack([memory.out_norm(torch.func.functional_call(
        memory.memoryModule, {n: t[b] for n, t in memory.memory_state.items()}, (memory.qk_norm(q[b]),)))
        for b in range(B)])
    torch.testing.assert_close(memory(q), expected)


def linear_read(params, q):
    """A linear memory M_W(q) = W q_hat + b, with q_hat the parameter-free RMS norm of q."""
    return F.linear(F.rms_norm(q, (D,)), params["weight"], params["bias"])


def test_probe_gradients_exact_for_linear_memory():
    """For a linear memory the probe form is exact: dW = sum_i u_i p_hat_i^T and db = sum_i u_i."""
    memory = {"weight": torch.randn(B, D, D), "bias": torch.randn(B, D)}
    p, u, u_mom = torch.randn(4, D), torch.randn(B, 4, D), torch.randn(B, 4, D)

    ghat = probe_gradients(linear_read, memory, p, u, u_mom)

    p_hat = F.rms_norm(p, (D,))
    torch.testing.assert_close(ghat["memory.weight"], torch.einsum("bni,nj->bij", u, p_hat))
    torch.testing.assert_close(ghat["memory.bias"], u.sum(1))
    torch.testing.assert_close(ghat["momentum.weight"], torch.einsum("bni,nj->bij", u_mom, p_hat))


@pytest.mark.parametrize("out_norm", [True, False])
@pytest.mark.parametrize("per_sample_probes", [False, True])
def test_probe_gradients_match_autograd_for_mlp_memory(out_norm, per_sample_probes):
    memory = make_memory()
    memory.reset_state(B)
    write(memory)
    h = memory_weights(memory)
    p = torch.randn(B, 4, D) if per_sample_probes else torch.randn(4, D)
    u, u_mom = torch.randn(B, 4, D), torch.randn(B, 4, D)

    def read(params, q):
        return memory.read_state(params, q, detach_norms=True, out_norm=out_norm)

    ghat = probe_gradients(read, h, p, u, u_mom)

    for b in range(B):
        h_b = {name: t[b].clone().requires_grad_() for name, t in h.items()}
        score = (read(h_b, p[b] if per_sample_probes else p) * u[b]).sum()
        expected = torch.autograd.grad(score, list(h_b.values()))
        for name, g in zip(h_b, expected):
            torch.testing.assert_close(ghat[f"memory.{name}"][b], g)


def test_out_norm_read_gradient_has_no_scale_component():
    """With the output norm, scaling the last layer doesn't change a read, so ghat is orthogonal to that direction:
    the surrogate <h, ghat> cannot be lowered by growing the memory's output layer."""
    memory = make_memory()
    memory.reset_state(B)
    write(memory)
    h = memory_weights(memory)
    p, u = torch.randn(4, D), torch.randn(B, 4, D)

    def cosine_with_output_layer(out_norm: bool) -> torch.Tensor:
        ghat = probe_gradients(lambda params, q: memory.read_state(params, q, detach_norms=True, out_norm=out_norm),
                               h, p, u, u)
        g = torch.cat([ghat["memory.2.weight"].flatten(1), ghat["memory.2.bias"]], dim=1)
        w = torch.cat([h["2.weight"].flatten(1), h["2.bias"]], dim=1)
        return F.cosine_similarity(g, w, dim=1).abs()

    assert (cosine_with_output_layer(True) < 1e-4).all()       # zero up to the norm's eps
    assert (cosine_with_output_layer(False) > 1e-3).any()      # the raw read has no such property


@pytest.mark.parametrize("name", ["probe", "probe_context"])
def test_probe_predictor_starts_at_zero(name):
    memory = make_memory()
    memory.reset_state(B)
    x = write(memory)
    predictor = probe_predictor(memory, PREDICTORS[name])

    ghat = predictor({n: t.detach() for n, t in memory.sg_state().items()}, x)
    for n, shape in memory.sg_shapes().items():
        assert ghat[n].shape == (B, *shape)
        assert torch.count_nonzero(ghat[n]) == 0


def test_probe_predictor_does_not_own_memory_weights():
    memory = make_memory()
    predictor = probe_predictor(memory, PREDICTORS["probe_context"])
    memory_params = {id(p) for p in memory.parameters()}
    assert not any(id(p) in memory_params for p in predictor.parameters())


def run_window(memory: TitansMemory, manager: SG_ModuleManager) -> None:
    """Two chunks then a cut: track, write, track, write, inject the SG and backprop a task loss."""
    memory.reset_state(B)
    manager.start_episode()
    for _ in range(2):
        manager.track_state()
        write(memory)
    loss = memory(torch.randn(B, T, D)).pow(2).mean() + manager.future_loss()
    loss.backward()


@pytest.mark.parametrize("name", list(PREDICTORS))
def test_predictor_loss_does_not_leak_into_model(name):
    """predictor_loss().backward() runs before the main optimiser step, so it must leave every model .grad untouched."""
    memory = make_memory()
    manager = SG_ModuleManager(memory, PREDICTORS[name], POSITIONS)
    run_window(memory, manager)

    # Make the heads non-zero so every predictor path (probes, context attention) carries gradient
    with torch.no_grad():
        for p in manager.predictor.parameters():
            p.add_(0.1 * torch.randn_like(p))

    before = {name: p.grad.clone() if p.grad is not None else None for name, p in memory.named_parameters()}
    manager.predictor_loss(MetricSums()).backward()

    for param_name, p in memory.named_parameters():
        if before[param_name] is None:
            assert p.grad is None, param_name
        else:
            assert torch.equal(p.grad, before[param_name]), param_name
    for param_name, p in manager.predictor.named_parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0, param_name


def test_tracked_states_pair_with_their_context_and_position():
    memory = make_memory()
    manager = SG_ModuleManager(memory, PREDICTORS["probe_context"], POSITIONS)

    memory.reset_state(B)
    manager.start_episode()
    manager.track_state()           # W_0: attached to the initial memory parameters, no context
    x0 = write(memory)
    manager.track_state()           # produced by chunk 0's write
    x1 = write(memory)
    assert torch.equal(memory.peek_sg_context(), x1)   # what future_loss sees for the boundary state...
    memory.detach_state()
    manager.track_state()           # ...is what the next chunk start records

    states = manager.tracked_states
    assert [s.boundary for s in states] == [False, False, True]
    assert [s.position for s in states] == [0, 1, 2]
    assert states[0].context is None
    assert torch.equal(states[1].context, x0) and torch.equal(states[2].context, x1)


def test_g_scale_is_per_position_and_steps_once_per_batch():
    memory = make_memory()
    manager = SG_ModuleManager(memory, PREDICTORS["full"], POSITIONS)
    run_window(memory, manager)
    manager.predictor_loss(MetricSums())

    first = manager.g_scale.clone()
    assert first[0] > 0 and first[1] > 0 and first[2:].eq(0).all()     # initialised from the first targets seen

    run_window(memory, manager)
    manager.tracked_states[1].leaves["memory.0.weight"].grad.mul_(1000)     # a spike in one position's target
    manager.predictor_loss(MetricSums())
    assert torch.equal(manager.g_scale, first)          # unchanged until the batch ends
    manager.end_batch()
    assert manager.g_scale[1] <= 1.0101 * first[1]      # the spike cap: at most ~1% per batch


def test_alignment_metrics_separate_shared_and_episode_specific_parts():
    """cos_centred scores only what differs between episodes at a chunk position, on boundary rows only."""
    memory = make_memory()
    manager = SG_ModuleManager(memory, PREDICTORS["full"], POSITIONS)
    shapes = memory.sg_shapes()
    rows = 8
    shared = {n: torch.randn(1, *s).expand(rows, *s) for n, s in shapes.items()}
    specific = {n: 0.1 * torch.randn(rows, *s) for n, s in shapes.items()}
    target = {n: shared[n] + specific[n] for n in shapes}
    data = SimpleNamespace(
        boundary=torch.tensor([True] * 6 + [False] * 2),      # the inner rows are noise: they must be ignored
        position=torch.tensor([2, 2, 2, 3, 3, 3, 0, 0]),
    )
    def alignment(pred):
        metrics = MetricSums()
        manager._add_alignment(metrics, data, pred, target)
        return metrics.read("")

    perfect = alignment(target)
    assert perfect["cos"] == pytest.approx(1, abs=1e-5) and perfect["cos_centred"] == pytest.approx(1, abs=1e-5)

    # Right shared part, wrong (independent) episode-specific part
    wrong_specifics = alignment({n: shared[n] + 0.1 * torch.randn(rows, *s) for n, s in shapes.items()})
    assert wrong_specifics["cos"] > 0.9                      # looks like a good fit...
    assert abs(wrong_specifics["cos_centred"]) < 0.05        # ...but carries no episode-specific credit (~1/sqrt(2P))
    assert 0 < wrong_specifics["target_centred_frac"] < 0.05


@pytest.mark.parametrize("name", ["full", "probe_context"])
def test_extension_checkpoint_round_trip(name):
    def attached(seed: int) -> SyntheticGradientExtension:
        extension = SyntheticGradientExtension(PREDICTORS[name])
        extension.attach(SimpleNamespace(
            model=nn.Sequential(make_memory(seed)),
            train_config=SimpleNamespace(device="cpu"),
            env_config=SimpleNamespace(max_ep_len=50),
            model_config=SimpleNamespace(context_len=5),
        ))
        return extension

    source, restored = attached(seed=0), attached(seed=1)
    source_manager = source._managers()[0]
    with torch.no_grad():
        source_manager.g_scale.uniform_()
        for p in source_manager.predictor.parameters():
            p.add_(torch.randn_like(p))

    restored.restore_checkpoint(source.checkpoint_state())

    restored_manager = restored._managers()[0]
    assert torch.equal(restored_manager.g_scale, source_manager.g_scale)
    for a, b in zip(source_manager.predictor.parameters(), restored_manager.predictor.parameters()):
        assert torch.equal(a, b)
