"""Tests for the synthetic-gradient extension and the probe-structured predictor (docs/sg_scalable_predictor_plan.md)."""
import dataclasses
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from configs import SyntheticGradientConfig
from models.modules.TTT import titans_mlp, TitansMemory
from trainers.EpisodeTrainer import SyntheticGradientExtension
from trainers.EpisodeTrainer.SyntheticGradientExtension import MetricSums, SG_ModuleManager, injection_schedule
from trainers.EpisodeTrainer.SyntheticGradientPredictors import (ProbePredictor, bound_output, build_predictor,
                                                                  probe_gradients)

D, B, T = 8, 3, 5
POSITIONS = 10

PREDICTORS = {
    "full": SyntheticGradientConfig(predictor="full"),
    "probe": SyntheticGradientConfig(predictor="probe", n_probes=4, probe_d_model=16),
    "probe_raw_read": SyntheticGradientConfig(predictor="probe", n_probes=4, probe_d_model=16, probe_out_norm=False),
    "probe_context": SyntheticGradientConfig(predictor="probe", n_probes=4, probe_d_model=16, probe_context=True),
    "probe_memory": SyntheticGradientConfig(predictor="probe", n_probes=4, probe_d_model=16, probe_context=True,
                                            probe_memory_conditioning=True),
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
                          use_context=config.probe_context, out_norm=config.probe_out_norm,
                          memory_conditioning=config.probe_memory_conditioning)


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


@pytest.mark.parametrize("name", ["probe", "probe_context", "probe_memory"])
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


def test_memory_conditioning_makes_probes_depend_on_the_memory():
    """With probe_memory_conditioning, samples whose memories differ get different probe tokens (same context)."""
    memory = make_memory()
    predictor = probe_predictor(memory, PREDICTORS["probe_memory"])
    memory.reset_state(B)
    write(memory)
    weights = memory_weights(memory)
    same = {n: t[:1].expand_as(t) for n, t in weights.items()}         # every sample holds sample 0's memory
    z = predictor.memory_conditioning(predictor.tokens, weights, None, None)
    z_same = predictor.memory_conditioning(predictor.tokens, same, None, None)
    assert not torch.allclose(z[0], z[1])
    assert torch.allclose(z_same[0], z_same[1])


def run_window(memory: TitansMemory, manager: SG_ModuleManager) -> None:
    """Two chunks then a cut: track, write, track, write, inject the SG and backprop a task loss."""
    memory.reset_state(B)
    manager.start_episode()
    for _ in range(2):
        manager.track_state()
        write(memory)
    loss = memory(torch.randn(B, T, D)).pow(2).mean() + manager.future_loss()
    loss.backward()


def test_targets_are_partial_derivatives_whether_or_not_the_state_is_attached():
    """An attached state's target must equal what the same state gets as a fresh leaf (cut there). The memory is
    computed from the momentum, so a plain retain_grad on the momentum would also collect the memory's gradient."""
    def targets(cut: bool) -> dict[str, torch.Tensor]:
        memory = make_memory()
        memory.reset_state(B)
        torch.manual_seed(1)
        write(memory)
        if cut:
            memory.detach_state()
        leaves = memory.get_trackable()
        write(memory)
        memory(torch.randn(B, T, D)).pow(2).mean().backward()
        return {name: t.grad for name, t in leaves.items()}

    attached, cut = targets(cut=False), targets(cut=True)
    for name in attached:
        assert torch.allclose(attached[name], cut[name], atol=1e-7), name
    assert cut["momentum.2.bias"].abs().sum() > 0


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
        state={n: torch.randn(rows, *s) for n, s in shapes.items()},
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


def test_injection_schedule_warms_up_then_ramps():
    config = SyntheticGradientConfig(injection_scale=0.5, injection_warmup=3, injection_ramp=4)
    assert [injection_schedule(config, b) for b in range(9)] == [0, 0, 0, 0.125, 0.25, 0.375, 0.5, 0.5, 0.5]
    assert injection_schedule(SyntheticGradientConfig(injection_scale=0.5), 0) == 0.5     # no schedule by default


def test_centred_injection_has_no_shared_component():
    """With inject_centred, the gradient the surrogate injects into the boundary state averages to 0 over the batch."""
    memory = make_memory()
    manager = SG_ModuleManager(memory, SyntheticGradientConfig(predictor="probe", n_probes=4, probe_d_model=16,
                                                                inject_centred=True), POSITIONS)
    with torch.no_grad():
        for p in manager.predictor.parameters():
            p.add_(0.1 * torch.randn_like(p))       # non-zero heads, so ghat is not trivially 0
        manager.g_scale.fill_(1.0)
    memory.reset_state(B)
    manager.start_episode()
    manager.track_state()
    write(memory)
    state = memory.sg_state()
    injected = torch.autograd.grad(manager.future_loss(), list(state.values()))
    assert all(g.abs().sum() > 0 for g in injected)
    assert all(g.mean(dim=0).abs().max() < 1e-6 for g in injected)


def sg_window(config: SyntheticGradientConfig, cut: bool = False) -> SG_ModuleManager:
    """Deterministic: track W_0, write, (cut,) track, write, inject a non-zero SG and backprop a task loss."""
    memory = make_memory()
    manager = SG_ModuleManager(memory, config, POSITIONS)
    torch.manual_seed(2)
    with torch.no_grad():
        for p in manager.predictor.parameters():
            p.add_(0.1 * torch.randn_like(p))       # non-zero heads, so ghat is not trivially 0
        manager.g_scale.fill_(1.0)
    memory.reset_state(B)
    manager.start_episode()
    manager.track_state()
    write(memory)
    if cut:
        memory.detach_state()
    manager.track_state()
    write(memory)
    (memory(torch.randn(B, T, D)).pow(2).mean() + manager.future_loss()).backward()
    return manager


def test_bootstrap_discount_reweights_only_the_injected_part():
    """Targets = window gradient + discount x (backprop of the injected ghat), whatever the injection scale."""
    def targets(**kw) -> dict[str, torch.Tensor]:
        config = SyntheticGradientConfig(predictor="probe", n_probes=4, probe_d_model=16, **kw)
        return sg_window(config).window_data().target

    local = targets(injection_scale=0.0)                     # nothing injected
    full = targets()                                         # discount follows injection_scale = 1
    assert any((full[n] - local[n]).abs().max() > 1e-6 for n in full)
    for kw, weight in [(dict(bootstrap_discount=0.0), 0.0), (dict(bootstrap_discount=0.5), 0.5),
                       (dict(injection_scale=0.0, bootstrap_discount=1.0), 1.0)]:
        got = targets(**kw)
        for n in got:
            assert torch.allclose(got[n], local[n] + weight * (full[n] - local[n]), atol=1e-6), (kw, n)


def test_train_rows_cuts_ignores_non_cut_rows():
    config = SyntheticGradientConfig(predictor="probe", n_probes=4, probe_d_model=16, train_rows="cuts")
    def loss(spike_w0: bool) -> torch.Tensor:
        manager = sg_window(config, cut=True)
        assert [s.boundary for s in manager.tracked_states] == [False, True]
        if spike_w0:     # W_0 is behind the cut, so its target is all correction
            manager.tracked_states[0].target_correction = {
                n: torch.full_like(t, 1000.0) for n, t in manager.tracked_states[0].leaves.items()}
        return manager.predictor_loss(MetricSums())

    assert loss(spike_w0=False) > 0
    assert torch.equal(loss(spike_w0=False), loss(spike_w0=True))


def injected_gradient(config: SyntheticGradientConfig, rho: float) -> list[torch.Tensor]:
    """The gradient the surrogate injects into a boundary state, with the balance rho set at its position."""
    return injected_gradient_and_state(config, rho)[0]


def injected_gradient_and_state(config: SyntheticGradientConfig, rho: float = 0.0):
    memory = make_memory()
    manager = SG_ModuleManager(memory, config, POSITIONS)
    torch.manual_seed(3)
    with torch.no_grad():
        for p in manager.predictor.parameters():
            p.add_(0.1 * torch.randn_like(p))       # non-zero heads, so ghat is not trivially 0
        manager.g_scale.fill_(1.0)
        manager.rho.fill_(rho)
    memory.reset_state(B)
    manager.start_episode()
    manager.track_state()
    write(memory)
    memory.detach_state()
    state = memory.get_trackable()      # a boundary state: independent leaves, so each grad is that tensor's own ghat
    grads = list(torch.autograd.grad(manager.future_loss(), list(state.values())))
    return grads, [t.detach() for t in state.values()]


def test_balanced_injection_interpolates_between_centred_and_plain():
    probe = dict(predictor="probe", n_probes=4, probe_d_model=16)
    plain = injected_gradient(SyntheticGradientConfig(**probe), rho=0.0)
    centred = injected_gradient(SyntheticGradientConfig(**probe, inject_centred=True), rho=0.0)
    balanced = SyntheticGradientConfig(**probe, inject_balanced=True)
    for got, want in [(injected_gradient(balanced, 0.0), centred), (injected_gradient(balanced, 1.0), plain)]:
        assert all(torch.allclose(g, w, atol=1e-7) for g, w in zip(got, want))
    half = injected_gradient(balanced, 0.25)
    for h, p, c in zip(half, plain, centred):     # the shared part is scaled by rho, the rest untouched
        assert torch.allclose(h, c + 0.25 * (p - c), atol=1e-7)


@pytest.mark.parametrize("predictor", ["full", "probe"])
def test_orthogonal_injection_removes_only_the_component_along_the_state(predictor):
    probe = dict(predictor=predictor, n_probes=4, probe_d_model=16)
    plain, state = injected_gradient_and_state(SyntheticGradientConfig(**probe))
    orth, _ = injected_gradient_and_state(SyntheticGradientConfig(**probe, inject_orthogonal=True))
    for o, p, h in zip(orth, plain, state):
        o, p, h = o.flatten(1), p.flatten(1), h.flatten(1)
        assert (o * h).sum(1).abs().max() <= 1e-5 * (p.norm(dim=1) * h.norm(dim=1)).max()     # cannot change |h|
        removed = p - o                                                                       # a multiple of h, per sample
        coef = (removed * h).sum(1, keepdim=True) / h.pow(2).sum(1, keepdim=True)
        assert torch.allclose(removed, coef * h, atol=1e-6)
        assert (p * h).sum(1).abs().max() > 1e-4       # the plain ghat did have a component along h to remove


def test_full_centre_input_sees_only_what_differs_between_episodes():
    """With full_centre_input, an offset shared by every episode's state (at the same position) does not change ghat."""
    def injected(centre: bool, offset: float):
        memory = make_memory()
        manager = SG_ModuleManager(memory, SyntheticGradientConfig(predictor="full", full_centre_input=centre), POSITIONS)
        torch.manual_seed(3)
        with torch.no_grad():
            for p in manager.predictor.parameters():
                p.add_(0.1 * torch.randn_like(p))
            manager.g_scale.fill_(1.0)
        memory.reset_state(B)
        manager.start_episode()
        manager.track_state()
        write(memory)
        memory.detach_state()
        shift = torch.Generator().manual_seed(7)
        memory.memory_state = memory.memory_state.apply(lambda t: t + offset * torch.randn(t.shape[1:], generator=shift))
        state = memory.get_trackable()
        return torch.autograd.grad(manager.future_loss(), list(state.values()))

    for got, want in zip(injected(True, 1.0), injected(True, 0.0)):
        assert torch.allclose(got, want, atol=1e-6)
    assert not all(torch.allclose(a, b, atol=1e-6) for a, b in zip(injected(False, 1.0), injected(False, 0.0)))

    # In training, rows from different chunk positions are centred separately
    memory = make_memory()
    manager = SG_ModuleManager(memory, SyntheticGradientConfig(predictor="full", full_centre_input=True), POSITIONS)
    state = {n: torch.randn(6, *s) + torch.randn(1, *s) for n, s in memory.sg_shapes().items()}
    position = torch.tensor([0, 0, 0, 2, 2, 2])
    for t in manager._predictor_input(state, position).values():
        for k in (0, 2):
            assert t[position == k].mean(0).abs().max() < 1e-5


def test_balance_estimate_is_the_captured_share_of_the_episode_specific_target():
    memory = make_memory()
    manager = SG_ModuleManager(memory, SyntheticGradientConfig(predictor="probe", n_probes=4, probe_d_model=16,
                                                                inject_balanced=True), POSITIONS)
    shapes = memory.sg_shapes()
    rows = 6
    shared = {n: torch.randn(1, *s).expand(rows, *s) for n, s in shapes.items()}
    specific = {n: torch.randn(rows, *s) for n, s in shapes.items()}
    target = {n: shared[n] + specific[n] for n in shapes}
    data = SimpleNamespace(boundary=torch.tensor([True] * 4 + [False] * 2), position=torch.tensor([2, 2, 2, 2, 0, 0]))

    def rho_after(pred) -> float:
        manager.rho.zero_()
        manager._accumulate_balance(data, pred, target)
        manager.end_batch()
        return manager.rho[2].item() / 0.05                # one EMA step from 0: the batch estimate

    assert rho_after(target) == pytest.approx(1.0, abs=1e-5)
    assert rho_after({n: shared[n] + 0.3 * specific[n] for n in shapes}) == pytest.approx(0.3, abs=1e-4)
    assert rho_after(shared) == pytest.approx(0.0, abs=1e-5)  # the shared part alone captures nothing specific


class HostBlock(nn.Module):
    """Like MAL_Block: holds the memory as `mem` and owns the write lr gate."""

    def __init__(self) -> None:
        super().__init__()
        self.mem = make_memory()
        self.lr_proj = nn.Sequential(nn.Linear(D, 1), nn.Sigmoid())


def run_gate_episode(mode: str, config: SyntheticGradientConfig = PREDICTORS["probe"],
                     ) -> tuple[HostBlock, SyntheticGradientExtension]:
    """Two windows of two chunks through the extension's hooks, as EpisodeTrainer.iter calls them."""
    torch.manual_seed(0)
    host = HostBlock()
    extension = SyntheticGradientExtension(dataclasses.replace(config, gate_grads=mode))
    trainer = SimpleNamespace(model=host, train_config=SimpleNamespace(device="cpu"),
                              env_config=SimpleNamespace(max_ep_len=50), model_config=SimpleNamespace(context_len=5))
    extension.attach(trainer)
    manager = extension._managers()[0]
    with torch.no_grad():
        for p in manager.predictor.parameters():
            p.add_(0.1 * torch.randn_like(p))
        manager.g_scale.fill_(1.0)

    host.mem.reset_state(B)
    extension.before_batch(trainer)
    for window in range(2):
        for _ in range(2):
            extension.before_chunk(trainer)
            x, k, v = (torch.randn(B, T, D) for _ in range(3))
            host.mem.write(x, k, v, host.lr_proj(x))
        loss = host.mem(torch.randn(B, T, D)).pow(2).mean()
        extension.modify_loss(trainer, loss, is_episode_end=window == 1).backward()
        extension.post_backward(trainer)
        host.mem.detach_state()
    return host, extension


def test_gate_grads_block_removes_exactly_the_injected_part():
    logged_host, logged = run_gate_episode("log")
    blocked_host, blocked = run_gate_episode("block")
    gate_names = {name for name, _ in logged_host.named_parameters() if "retain_proj" in name or "lr_proj" in name}
    assert len(gate_names) == 6                         # m_retain, s_retain, lr: weight and bias each

    injected = dict(zip([n for n, p in logged_host.named_parameters() if n in gate_names], logged.batch_gate_grads))
    assert all(g.abs().sum() > 0 for g in injected.values())
    for (name, p_log), (_, p_block) in zip(logged_host.named_parameters(), blocked_host.named_parameters()):
        if p_log.grad is None:
            continue
        expected = p_log.grad - injected[name] if name in gate_names else p_log.grad    # other parameters untouched
        assert torch.allclose(p_block.grad, expected, atol=1e-7), name

    metrics = logged.metrics.read("")
    assert metrics["gate_grad_injected"] > 0 and metrics["gate_grad_task"] > 0


def test_gate_grads_log_leaves_predictor_targets_unchanged():
    """The extra autograd.grad for the gate gradients passes through the attached mid-window state; its target
    (and hence the predictor's gradient) must be the same as without it."""
    passed = run_gate_episode("pass")[1]._managers()[0].predictor
    logged = run_gate_episode("log")[1]._managers()[0].predictor
    for (name, a), (_, b) in zip(passed.named_parameters(), logged.named_parameters()):
        assert a.grad is not None and torch.equal(a.grad, b.grad), name


@pytest.mark.parametrize("name", ["full", "probe_context", "probe_memory"])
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


def test_norm_clamp_bounds_each_sample_rms_and_keeps_its_direction():
    torch.manual_seed(0)
    ghat = {"a": torch.randn(4, 3, 5), "b": torch.randn(4, 7)}
    ghat = {n: g * torch.tensor([1e-3, 1.0, 10.0, 1e3]).view(-1, *[1] * (g.dim() - 1)) for n, g in ghat.items()}
    flat = lambda s: torch.cat([t.flatten(1) for t in s.values()], 1)
    raw, bounded = flat(ghat), flat(bound_output(ghat, "norm"))
    assert torch.allclose(F.cosine_similarity(raw, bounded, dim=1), torch.ones(4), atol=1e-6)   # direction kept
    rms = bounded.pow(2).mean(1).sqrt()
    assert rms.max() <= 5.0 + 1e-5 and rms[3] > 4.99                                                   # bounded at ~5
    assert torch.allclose(bounded[0], raw[0], rtol=1e-4)                                       # small: unchanged
    assert raw.abs().max() > 5 and bounded[2].abs().max() > 5     # entries may exceed 5 if the RMS does not
    element = flat(bound_output(ghat, "element"))
    assert element.abs().max() <= 5.0 and torch.allclose(element, 5 * torch.tanh(raw / 5))


@pytest.mark.parametrize("name", ["full", "probe_memory"])
def test_output_clamp_reaches_the_predictor(name):
    memory = make_memory()
    memory.reset_state(B)
    write(memory)
    state = {n: t.detach() for n, t in memory.sg_state().items()}
    outputs = {}
    for mode in ("element", "norm"):
        torch.manual_seed(1)
        predictor = build_predictor(memory, dataclasses.replace(PREDICTORS[name], output_clamp=mode))
        assert predictor.output_clamp == mode
        with torch.no_grad():
            for p in predictor.parameters():
                p.add_(30 * torch.randn_like(p))          # large enough that both bounds act
        context = torch.randn(B, T, D)
        outputs[mode] = torch.cat([g.flatten(1) for g in predictor(state, context).values()], 1)
    assert outputs["element"].abs().max() <= 5.0
    assert outputs["norm"].pow(2).mean(1).sqrt().max() <= 5.0 + 1e-5


@pytest.mark.parametrize("train_rows", ["all", "cuts"])
def test_refit_loss_is_the_window_loss_on_the_kept_rows(train_rows):
    config = SyntheticGradientConfig(predictor="probe", n_probes=4, probe_d_model=16, train_rows=train_rows,
                                     predictor_steps=2)
    manager = sg_window(config, cut=True)
    loss = manager.predictor_loss(MetricSums())
    refit = manager.refit_loss()
    assert refit is not None and loss > 0
    assert torch.allclose(refit, loss, rtol=1e-5)
    manager.end_batch()
    assert manager.refit_loss() is None                  # rows are dropped at the end of the batch


def test_predictor_steps_refit_the_batch():
    """K steps per batch: the optimiser steps K times; the batch's rows (both windows, padded contexts) are refit."""
    config = dataclasses.replace(PREDICTORS["probe_memory"], train_rows="all", predictor_steps=3)
    _, extension = run_gate_episode("pass", config)
    manager = extension._managers()[0]
    assert len(manager.refit_rows) == 2
    before = manager.refit_loss()
    assert before is not None
    extension.after_batch(SimpleNamespace(), 0.0)
    assert all(state["step"] == 3 for state in extension.optimizer.state.values())
    assert manager.refit_rows == []
    assert 0 < extension.metrics.read("")["refit_loss"] < before.item()

    default = run_gate_episode("pass", PREDICTORS["probe_memory"])[1]._managers()[0]
    assert default.refit_rows == []                                      # predictor_steps = 1 keeps no rows


def test_norm_clamp_has_finite_gradients_at_zero():
    """The predictor starts at ghat = 0; the norm's gradient there must not be inf/NaN."""
    raw = torch.zeros(2, 6, requires_grad=True)
    bounded = bound_output({"a": raw}, "norm")["a"]
    (bounded * torch.randn(2, 6)).sum().backward()
    assert raw.grad is not None and torch.isfinite(raw.grad).all()
