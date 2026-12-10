"""Per-batch trace of the memory's write dynamics under SG training, for diagnosing divergence.

Replays a c50 arm exactly as experiments/xmaze_c50.py trains it (training is deterministic per seed), with wandb off,
and records per batch (means over the batch's writes or windows):
    m_ret, s_ret, lr            memory retention, momentum retention and write step-size gates
    inner_ratio(_max)           inner loss after / before each write, on the same (k, v): > 1 means the write overshot
    mem_norm(_max), mom_norm    per-sample norms of the memory and momentum state
    cos_ghat_h(_mem)            cosine between the predictor's output at injection and the state it is injected at
                                (before any inject_* transform). Negative: injecting it rewards growing the state
    ghat_abs, ghat_sat          mean |ghat| and the share of entries at the soft clamp (|ghat| > 4)
    gn_{task,inj}_<group>       gradient norm per parameter group from the window loss and from the injected surrogate
    param_norm, g_scale
The extra backward passes make it about 2x slower than training. The training trajectory itself is unchanged.

    uv run python -m experiments.sg_write_trace --arm full_v4 --seed 2 --batches 2100 [--set inject_orthogonal=True]
    uv run --with pandas python -m experiments.sg_write_trace --show results/sg_write_trace/full_v4_s2.json
"""
import argparse
import dataclasses
import json
import os
from collections import defaultdict

import torch
from torch.func import functional_call

import experiments.xmaze_c50 as c50
from models.modules.TTT.TitansMemory import TitansMemory
from train import train
from trainers.EpisodeTrainer.SyntheticGradientExtension import SyntheticGradientExtension, grads_preserved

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
        self.sg = next(e for e in trainer.training_extensions if isinstance(e, SyntheticGradientExtension))
        for mem in (m for m in trainer.model.modules() if isinstance(m, TitansMemory)):
            self._wrap_write(mem)
        for manager in self.sg._managers():
            self._wrap_predictor(manager)
        self._wrap_modify_loss()
        self._wrap_after_batch()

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
            if not torch.is_grad_enabled():         # the injection call (future_loss), not the predictor's training
                cat = lambda d, keep=lambda n: True: torch.cat([d[n].flatten(1) for n in state if keep(n)], 1)
                g, h = cat(ghat), cat(state)
                cur["cos_ghat_h"].append(torch.cosine_similarity(g, h, dim=1).mean().item())
                is_mem = lambda n: n.startswith("memory")
                cur["cos_ghat_h_mem"].append(torch.cosine_similarity(cat(ghat, is_mem), cat(state, is_mem), dim=1).mean().item())
                cur["ghat_abs"].append(g.abs().mean().item())
                cur["ghat_sat"].append((g.abs() > 4).float().mean().item())
            return ghat
        manager.predictor.forward = forward

    def _wrap_modify_loss(self) -> None:
        original, cur = self.sg.modify_loss, self.cur
        names, tensors = [n for n, _ in self.params], [p for _, p in self.params]

        def modify_loss(trainer, loss, is_episode_end):
            total = original(trainer, loss, is_episode_end)
            with grads_preserved([t for m in self.sg._managers() for t in m.tracked_tensors()]):
                for tag, part in (("task", loss), ("inj", total - loss)):
                    if part.requires_grad:
                        for n, g in zip(names, torch.autograd.grad(part, tensors, retain_graph=True, allow_unused=True)):
                            if g is not None:
                                cur[f"gn2_{tag}_{group_of(n)}"].append(g.pow(2).sum().item())
            return total
        self.sg.modify_loss = modify_loss

    def _wrap_after_batch(self) -> None:
        original = self.sg.after_batch

        def after_batch(trainer, primary_loss):
            original(trainer, primary_loss)
            row = {(k.replace("gn2_", "gn_") if k.startswith("gn2_") else k): (sum(v) ** 0.5 if k.startswith("gn2_") else sum(v) / len(v))
                   for k, v in self.cur.items() if v}
            row.update(batch=len(self.rows), loss=primary_loss,
                       param_norm={g: sum(p.detach().pow(2).sum().item() for n, p in self.params if group_of(n) == g) ** 0.5
                                   for g in [g for g, _ in GROUPS] + ["rest"]},
                       g_scale=self.sg._managers()[0].g_scale.tolist())
            self.rows.append(row)
            self.cur.clear()
            if len(self.rows) % 50 == 0:
                self.save()
        self.sg.after_batch = after_batch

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
    parser.add_argument("--arm", default="full_v4", choices=[a for a, (_, sg) in c50.ARMS.items() if sg is not None])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batches", type=int, default=5000)
    parser.add_argument("--set", nargs="*", default=[], help="SG config overrides, e.g. inject_orthogonal=True")
    parser.add_argument("--show", help="print a saved trace instead of running")
    args = parser.parse_args()
    if args.show:
        return show(args.show)

    config = c50.make_config(c50.index_of(args.arm, args.seed))
    sg = config.trainer.synthetic_grads
    overrides = dict(s.split("=", 1) for s in args.set)
    sg = dataclasses.replace(sg, **{k: parse_value(getattr(sg, k), v) for k, v in overrides.items()})
    config.trainer = dataclasses.replace(config.trainer, batches=args.batches, do_wandb=False, synthetic_grads=sg)
    tag = config.trainer.run_name + "".join(f"_{k}{v}" for k, v in overrides.items())
    out = f"results/sg_write_trace/{tag}.json"

    get_trainer = type(config.trainer).get_trainer
    traces = []

    def get_trainer_with_trace(self, *a, **k):
        trainer = get_trainer(self, *a, **k)
        traces.append(WriteTrace(trainer, out))
        return trainer

    type(config.trainer).get_trainer = get_trainer_with_trace
    try:
        train(config)
    finally:                    # a diverging run raises: keep its trace up to the failure
        if traces:
            traces[0].save()
            print(f"Saved {len(traces[0].rows)} batches to {out}")


if __name__ == "__main__":
    main()
