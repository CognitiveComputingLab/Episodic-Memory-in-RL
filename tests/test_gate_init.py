import dataclasses
import math

import pytest
import torch

import experiments.tmaze as tmaze
from models.DTi.MAL_Block import MAL_Block
from models.modules.TTT.TitansMemory import TitansMemory


def build(gate_init):
    config = tmaze.make_config(0)
    torch.manual_seed(0)
    return dataclasses.replace(config.model, gate_init=gate_init).get_model(config.environment)


def test_gate_init_sets_only_the_gate_biases():
    base, biased = build(None), build({"m": 0.95, "s": 0.9, "lr": 0.1})
    gate_biases = set()
    for name, module in biased.named_modules():
        targets = {"m_retain_proj": 0.95, "s_retain_proj": 0.9} if isinstance(module, TitansMemory) else \
                  {"lr_proj": 0.1} if isinstance(module, MAL_Block) else {}
        for gate, value in targets.items():
            bias = getattr(module, gate)[0].bias
            assert torch.allclose(bias, torch.full_like(bias, math.log(value / (1 - value))))
            gate_biases.add(f"{name}.{gate}.0.bias")
    assert len(gate_biases) == 3
    base_params = dict(base.named_parameters())
    for name, p in biased.named_parameters():
        if name not in gate_biases:
            assert torch.equal(p, base_params[name]), name     # same seed, same init everywhere else


def test_gate_starts_near_its_value():
    model = build({"m": 0.99})
    mem = next(m for m in model.modules() if isinstance(m, TitansMemory))
    x = torch.randn(64, 15, mem.m_retain_proj[0].in_features)
    assert mem.m_retain_proj(x).mean() > 0.9


def test_gate_init_rejects_unknown_gates():
    with pytest.raises(ValueError):
        build({"retain": 0.9})
