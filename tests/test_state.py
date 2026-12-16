"""The carried-state contract: row-wise resets, learning of the initial state, unrolling and snapshots."""
import pytest
import torch

from models.modules.TTT import FwPKM_Memory, ttt_mlp
from tests.builders import CONTEXT_LEN, ENV, MODEL_CONFIGS, OBS_DIM
from tests.test_token_contract import ScriptedEnv, build

B = 4
STATEFUL = ["DTi", "ELMUR", "RATE"]
INITIAL_STATE = {"DTi": "memoryModule", "ELMUR": "mem_zero", "RATE": "mem_zero"}


def window(seed: int, chunks: int = 2, rows: int = B):
    g = torch.Generator().manual_seed(seed)
    L = chunks * CONTEXT_LEN
    return (torch.randn(rows, L, 1, generator=g), torch.randn(rows, L, OBS_DIM, generator=g),
            torch.randint(0, 3, (rows, L, 1), generator=g), torch.arange(L).repeat(rows, 1))


def initial_state_grads(model, name):
    return [p.grad for n, p in model.named_parameters() if INITIAL_STATE[name] in n]


@pytest.mark.parametrize("name", STATEFUL)
def test_resetting_some_rows(name):
    """Reset rows behave like a fresh episode; the others as if nothing happened."""
    model, mask = build(name), torch.tensor([True, False, False, True])

    def second_window(reset) -> torch.Tensor:
        model.reset_states(B)
        model.unroll(*window(0))
        model.detach_states()
        reset()
        return model.unroll(*window(1))

    mixed = second_window(lambda: model.reset_states_where(mask))
    fresh = second_window(lambda: model.reset_states(B))
    carried = second_window(lambda: None)
    assert not torch.allclose(fresh, carried)
    torch.testing.assert_close(mixed[mask], fresh[mask])
    torch.testing.assert_close(mixed[~mask], carried[~mask])


@pytest.mark.parametrize("name", STATEFUL)
@pytest.mark.parametrize("row", [0, 1])
def test_initial_state_learns_from_reset_rows_only(name, row):
    model, mask = build(name), torch.tensor([True, False, False, False])
    model.reset_states(B)
    model.unroll(*window(0))
    model.detach_states()
    model.reset_states_where(mask)
    model.unroll(*window(1))[row].pow(2).sum().backward()
    has_gradient = [g is not None and bool(g.abs().sum() > 0) for g in initial_state_grads(model, name)]
    assert all(has_gradient) if mask[row] else not any(has_gradient)


@pytest.mark.parametrize("memory", [ttt_mlp(2)(8), FwPKM_Memory(8, 8, 0.5, N=16, top_k=2)], ids=["ttt", "fwpkm"])
def test_memory_modules_reset_rows(memory):
    memory.reset_state(B)
    memory.write(*(torch.randn(B, 5, 8) for _ in range(3)), torch.rand(B, 5, 1))
    memory.detach_state()
    q, mask = torch.randn(B, 5, 8), torch.tensor([True, False, True, False])
    carried = memory(q)
    memory.reset_state_where(mask)
    mixed = memory(q)
    memory.reset_state(B)
    torch.testing.assert_close(mixed, torch.where(mask[:, None, None], memory(q), carried))


@pytest.mark.parametrize("name", list(MODEL_CONFIGS))
def test_unroll_is_forward_chunk_by_chunk_with_a_short_last_chunk(name):
    model = build(name)
    inputs = [x[:, :2 * CONTEXT_LEN + 1] for x in window(0, chunks=3)]
    model.reset_states(B)
    expected = torch.cat([model(*(x[:, i:i + CONTEXT_LEN] for x in inputs)) for i in (0, CONTEXT_LEN, 2 * CONTEXT_LEN)], 1)
    model.reset_states(B)
    torch.testing.assert_close(model.unroll(*inputs), expected)


@pytest.mark.parametrize("name", STATEFUL)
def test_preserved_state_hides_sampling(name):
    model = build(name)

    def second_window(sample: bool) -> torch.Tensor:
        model.reset_states(B)
        model.unroll(*window(0))
        model.detach_states()
        if sample:
            with model.preserved_state():
                model.sample(ScriptedEnv(5), 1)
        return model.unroll(*window(1))

    torch.testing.assert_close(second_window(True), second_window(False), rtol=0, atol=0)


def test_preserved_state_restores_after_an_error():
    model = build("DTi")
    model.reset_states(B)
    memory, momentum = next(iter(model.get_states().values()))
    with pytest.raises(RuntimeError), model.preserved_state():
        model.reset_states(1)
        raise RuntimeError
    restored = next(iter(model.get_states().values()))
    assert restored[0] is memory and restored[1] is momentum
