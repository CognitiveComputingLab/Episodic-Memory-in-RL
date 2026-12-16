"""Tests for the synthetic-gradient predictors (docs/sg_scalable_predictor_plan.md)."""
import pytest
import torch
import torch.nn.functional as F

from configs import SyntheticGradientConfig
from models.modules.TTT import titans_mlp, TitansMemory
from trainers.synthetic_gradients.Predictors import ProbePredictor, bound_elements, bound_norm, probe_gradients

D, B, T = 8, 3, 5

PREDICTORS = {
    "probe": SyntheticGradientConfig(predictor="probe", n_probes=4, probe_d_model=16),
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
    z = predictor.memory_conditioning(predictor.tokens, weights, None)
    z_same = predictor.memory_conditioning(predictor.tokens, same, None)
    assert not torch.allclose(z[0], z[1])
    assert torch.allclose(z_same[0], z_same[1])


def test_norm_clamp_bounds_each_sample_rms_and_keeps_its_direction():
    torch.manual_seed(0)
    ghat = {"a": torch.randn(4, 3, 5), "b": torch.randn(4, 7)}
    ghat = {n: g * torch.tensor([1e-3, 1.0, 10.0, 1e3]).view(-1, *[1] * (g.dim() - 1)) for n, g in ghat.items()}
    flat = lambda s: torch.cat([t.flatten(1) for t in s.values()], 1)
    raw, bounded = flat(ghat), flat(bound_norm(ghat))
    assert torch.allclose(F.cosine_similarity(raw, bounded, dim=1), torch.ones(4), atol=1e-6)   # direction kept
    rms = bounded.pow(2).mean(1).sqrt()
    assert rms.max() <= 5.0 + 1e-5 and rms[3] > 4.99                                                   # bounded at ~5
    assert torch.allclose(bounded[0], raw[0], rtol=1e-4)                                       # small: unchanged
    assert raw.abs().max() > 5 and bounded[2].abs().max() > 5     # entries may exceed 5 if the RMS does not
    element = flat(bound_elements(ghat))
    assert element.abs().max() <= 5.0 and torch.allclose(element, 5 * torch.tanh(raw / 5))


def test_norm_clamp_has_finite_gradients_at_zero():
    """The predictor starts at ghat = 0; the norm's gradient there must not be inf/NaN."""
    raw = torch.zeros(2, 6, requires_grad=True)
    bounded = bound_norm({"a": raw})["a"]
    (bounded * torch.randn(2, 6)).sum().backward()
    assert raw.grad is not None and torch.isfinite(raw.grad).all()
