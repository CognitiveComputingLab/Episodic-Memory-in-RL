"""Per-batch trace of the memory's write dynamics under SG training, for diagnosing divergence.

Trains an arm exactly as experiments/xmaze_c50_stream.py does (training is deterministic per seed), with wandb off,
and records per batch (means over the batch's writes):
    m_ret, s_ret, lr            memory retention, momentum retention and write step-size gates
    inner_ratio(_max)           inner loss after / before each write, on the same (k, v): > 1 means the write overshot
    mem_norm(_max), mom_norm    per-sample norms of the memory and momentum state
    cos_ghat_h(_mem)            cosine between the predictor's output at injection and the state it is injected at
                                (before balancing). Negative: injecting it rewards growing the state
    ghat_abs, ghat_sat          mean |ghat| and the share of entries with |ghat| > 4 (the full predictor's bound is 5)
    gn_{task,inj}_<group>       gradient norm per parameter group from the window loss and from the injected surrogate
    param_norm, g_scale
The extra backward pass makes it slower than training. The training trajectory itself is unchanged.

    uv run python -m experiments.sg_write_trace --arm full_bal --seed 2 [--set predictor_steps=5]
    uv run --with pandas python -m experiments.sg_write_trace --show results/sg_write_trace/full_bal_s2.json
"""
import argparse
import dataclasses
import json
import os
from collections import defaultdict

import torch
from torch.func import functional_call

import experiments.xmaze_c50_stream as c50
from models.modules.TTT.TitansMemory import TitansMemory
from train import train
from trainers.synthetic_gradients import SyntheticGradientExtension

GROUPS = [("W0", "memoryModule"), ("ret_gates", "retain_proj"), ("lr_gate", "lr_proj"), ("kv", "kv_proj"),
          ("q", "q_proj"), ("norms", "norm")]


def group_of(name: str) -> str:
    return next((g for g, key in GROUPS if key in name), "rest")


def inner_loss(mem: TitansMemory, k, v):
    """Per-sample inner (write) loss of the current memory state on (k, v), as the write sees it."""
    return torch.vmap(lambda p, k, v: ((v - functional_call(mem.memoryModule, dict(p), (mem.qk_norm(k),))) ** 2).mean())(
        mem.memory_state, k, mem.v_norm(v))


class WriteTrace:
    """Wraps the trainer's memories, SG predictor and SG extension in place; one row per batch."""

    def __init__(self, trainer, out: str) -> None:
        self.out, self.rows, self.cur = out, [], defaultdict(list)
        self.params = [(n, p) for n, p in trainer.model.named_parameters() if p.requires_grad]
        self.sg = next(e for e in trainer.extensions if isinstance(e, SyntheticGradientExtension))
        for mem in (m for m in trainer.model.modules() if isinstance(m, TitansMemory)):
            self._wrap_write(mem)
        for manager in self.sg.managers:
            self._wrap_predictor(manager)
        self._wrap_gradients()
        self._wrap_train_step(trainer)

    def _wrap_write(self, mem: TitansMemory) -> None:
        original, cur = mem.write, self.cur

        def write(x, k, v, lr):
            with torch.no_grad():
                cur["m_ret"].append(mem.m_retain_proj(x).mean().item())
                cur["s_ret"].append(mem.s_retain_proj(x).mean().item())
                cur["lr"].append(lr.mean().item())
                before = inner_loss(mem, k, v)
            result = original(x, k, v, lr)
            with torch.no_grad():
                ratio = inner_loss(mem, k, v) / before.clamp(min=1e-12)
                cur["inner_ratio"].append(ratio.mean().item())
                cur["inner_ratio_max"].append(ratio.max().item())
                norm = lambda td: torch.stack([t.flatten(1).pow(2).sum(1) for t in td.values()]).sum(0).sqrt()
                mem_norm = norm(mem.memory_state)
                cur["mem_norm"].append(mem_norm.mean().item())
                cur["mem_norm_max"].append(mem_norm.max().item())
                cur["mom_norm"].append(norm(mem.momentum_state).mean().item())
            return result
        mem.write = write

    def _wrap_predictor(self, manager) -> None:
        original, cur = manager.predictor.forward, self.cur

        def forward(state, *a, **k):
            ghat = original(state, *a, **k)
            if not torch.is_grad_enabled():         # the injection call, not the predictor's training
                cat = lambda d, keep=lambda n: True: torch.cat([d[n].flatten(1) for n in state if keep(n)], 1)
                g, h = cat(ghat), cat(state)
                cur["cos_ghat_h"].append(torch.cosine_similarity(g, h, dim=1).mean().item())
                is_mem = lambda n: n.startswith("memory")
                cur["cos_ghat_h_mem"].append(torch.cosine_similarity(cat(ghat, is_mem), cat(state, is_mem), dim=1).mean().item())
                cur["ghat_abs"].append(g.abs().mean().item())
                cur["ghat_sat"].append((g.abs() > 4).float().mean().item())
            return ghat
        manager.predictor.forward = forward

    def _wrap_gradients(self) -> None:
        """Split each parameter's gradient: the surrogate's part by a backward of its own, the window loss's as the rest."""
        auxiliary_loss, after_backward, cur = self.sg.auxiliary_loss, self.sg.after_backward, self.cur
        names, tensors = [n for n, _ in self.params], [p for _, p in self.params]
        injected: list = []

        def traced_auxiliary_loss(batch):
            surrogate = auxiliary_loss(batch)
            injected[:] = torch.autograd.grad(surrogate, tensors, retain_graph=True, allow_unused=True)
            return surrogate

        def traced_after_backward(batch):
            for n, p, inj in zip(names, tensors, injected):
                inj = torch.zeros_like(p) if inj is None else inj
                total = torch.zeros_like(p) if p.grad is None else p.grad
                cur[f"gn2_inj_{group_of(n)}"].append(inj.pow(2).sum().item())
                cur[f"gn2_task_{group_of(n)}"].append((total - inj).pow(2).sum().item())
            after_backward(batch)

        self.sg.auxiliary_loss, self.sg.after_backward = traced_auxiliary_loss, traced_after_backward

    def _wrap_train_step(self, trainer) -> None:
        original = trainer.train_step

        def train_step(batch):
            loss = original(batch)
            row = {(k.replace("gn2_", "gn_") if k.startswith("gn2_") else k): (sum(v) ** 0.5 if k.startswith("gn2_") else sum(v) / len(v))
                   for k, v in self.cur.items() if v}
            row.update(batch=len(self.rows), loss=loss,
                       param_norm={g: sum(p.detach().pow(2).sum().item() for n, p in self.params if group_of(n) == g) ** 0.5
                                   for g in [g for g, _ in GROUPS] + ["rest"]},
                       g_scale=self.sg.managers[0].g_scale.tolist())
            self.rows.append(row)
            self.cur.clear()
            if len(self.rows) % 500 == 0:
                self.save()
            return loss
        trainer.train_step = train_step

    def save(self) -> None:
        os.makedirs(os.path.dirname(self.out), exist_ok=True)
        with open(self.out, "w") as f:
            json.dump(self.rows, f)


def show(path: str, every: int = 100, tail: int = 40) -> None:
    import pandas as pd     # not a project dependency: uv run --with pandas ... --show
    df = pd.DataFrame(json.load(open(path))).set_index("batch")
    for g in ("W0", "ret_gates", "lr_gate", "kv"):
        if f"gn_inj_{g}" in df:
            df[f"inj/task_{g}"] = df[f"gn_inj_{g}"] / df[f"gn_task_{g}"]
    cols = [c for c in ["loss", "m_ret", "s_ret", "lr", "inner_ratio", "inner_ratio_max", "mem_norm", "mom_norm",
                        "cos_ghat_h", "ghat_sat", "inj/task_W0", "inj/task_ret_gates", "inj/task_lr_gate", "inj/task_kv"] if c in df]
    pd.set_option("display.width", 250)
    fmt = lambda x: f"{x:.3g}"
    print(df[cols].rolling(every, min_periods=1).mean().iloc[every - 1::every].to_string(float_format=fmt))
    print(f"--- last {tail} batches")
    print(df[cols].tail(tail).to_string(float_format=fmt))


def parse_value(current, text: str):
    return text == "True" if isinstance(current, bool) else type(current)(text) if current is not None else float(text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm", default="full_bal", choices=[a for a, arm in c50.ARMS.items() if arm.synthetic_grads])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batches", type=int, default=c50.BATCHES)
    parser.add_argument("--set", nargs="*", default=[], help="SG config overrides, e.g. predictor_steps=5")
    parser.add_argument("--show", help="print a saved trace instead of running")
    args = parser.parse_args()
    if args.show:
        return show(args.show)

    config = c50.make_config(c50.index_of(args.arm, args.seed))
    sg = config.trainer.synthetic_grads
    overrides = dict(s.split("=", 1) for s in args.set)
    sg = dataclasses.replace(sg, **{k: parse_value(getattr(sg, k), v) for k, v in overrides.items()})
    config.trainer = dataclasses.replace(config.trainer, batches=args.batches, do_wandb=False, checkpoint_path=None,
                                         synthetic_grads=sg)
    tag = config.trainer.run_name + "".join(f"_{k}{v}" for k, v in overrides.items())
    out = f"results/sg_write_trace/{tag}.json"

    traces: list[WriteTrace] = []
    try:
        train(config, lambda trainer: traces.append(WriteTrace(trainer, out)))
    finally:                    # a diverging run raises: keep its trace up to the failure
        if traces:
            traces[0].save()
            print(f"Saved {len(traces[0].rows)} batches to {out}")


if __name__ == "__main__":
    main()
