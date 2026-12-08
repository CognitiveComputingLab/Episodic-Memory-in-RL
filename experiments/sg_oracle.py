"""Phase 0 of docs/sg_scalable_predictor_plan.md: how much of the true synthetic-gradient target can ANY
probe-structured ghat = d/dh sum_i <M_h(p_i), u_i> represent?

    uv run python -m experiments.sg_oracle collect      # train the tmaze config (full predictor), record (state, target)
    uv run python -m experiments.sg_oracle fit          # fit the oracle variants, print the table

Variants, all scored by relative error sum ||ghat - g||^2 / sum ||g||^2 (about 1 - R^2):
    (a) per-sample probes: free (p, u, u_mom) for every state. Upper bound for the architecture.
    (b) shared probes: one set of p for all states, u per state. Are constant learnt probes (Phase 1) enough?
    (c) SVD: best rank-n approximation of each weight-matrix gradient on its own. A loose bound for any rank-n form.
    bar: the full predictor's error on the same states.
Gate: proceed with Phase 1 if (a) at n <= 16 explains at least as much as the bar.
"""
import argparse
import dataclasses
import json
import os
from math import prod

import torch
from torch import Tensor

import experiments.tmaze as tmaze
from configs import SyntheticGradientConfig
from models.modules.TTT import TitansMemory, titans_mlp
from reproducibility import seed_everything
from trainers.BaseTrainer import BaseTrainer
from trainers.EpisodeTrainer import SyntheticGradientExtension
from trainers.EpisodeTrainer.SyntheticGradientExtension import SG_ModuleManager
from trainers.EpisodeTrainer.SyntheticGradientPredictors import State, probe_gradients
from trainers.TrainingContracts import TrainingExtension

N_VALUES = [1, 2, 4, 8, 16, 32]


def flatten(state: State) -> Tensor:
    return torch.cat([t.flatten(1) for t in state.values()], dim=1)


# ---------------------------------------------------------------- collect

class TargetRecorder(TrainingExtension):
    """Records each window's tracked states and true gradients. Must run before the SG extension's post_backward,
    which clears them."""

    def __init__(self, manager: SG_ModuleManager, record_from: int, record_every: int) -> None:
        self.manager = manager
        self.record_from, self.record_every = record_from, record_every
        self.batch = -1
        self.rows: dict[str, list[Tensor]] = {"memory": [], "target": [], "boundary": [], "full_err": []}

    def attach(self, trainer) -> None: pass
    def before_chunk(self, trainer) -> None: pass
    def after_batch(self, trainer, primary_loss) -> None: pass
    def modify_loss(self, trainer, loss, is_episode_end): return loss

    def before_batch(self, trainer) -> None:
        self.batch += 1

    def post_backward(self, trainer) -> None:
        if self.batch < self.record_from or (self.batch - self.record_from) % self.record_every:
            return
        data = self.manager.window_data()
        with torch.no_grad():
            scale = self.manager.g_scale[data.position].unsqueeze(1)
            target = flatten(data.target) / scale
            pred = flatten(self.manager.predictor(data.state, data.context, data.context_mask))
            full_err = (pred - target).pow(2).sum(1)                                  # the bar, on the same rows
        memory = flatten({n: t for n, t in data.state.items() if n.startswith("memory.")})
        for name, value in zip(self.rows, (memory, target, data.boundary, full_err)):
            self.rows[name].append(value.cpu())


def collect(args) -> None:
    config = tmaze.make_config(args.seed)
    trainer_config = dataclasses.replace(
        config.trainer, batches=args.batches, do_wandb=False, checkpoint_path=None, eval_every=10**9,
        synthetic_grads=SyntheticGradientConfig(predictor="full"),
    )
    seed_everything(trainer_config.seed)
    model = config.model.get_model(config.environment).to(trainer_config.device)
    trainer: BaseTrainer = trainer_config.get_trainer(model, config.model, config.environment, config.dataset)

    sg = next(e for e in trainer.training_extensions if isinstance(e, SyntheticGradientExtension))
    manager = sg.managers[0]
    assert isinstance(manager, SG_ModuleManager)
    recorder = TargetRecorder(manager, args.record_from, args.record_every)
    trainer.training_extensions.insert(0, recorder)     # before the SG extension, which clears the window's states
    trainer.train()

    memory = manager.tracked
    assert isinstance(memory, TitansMemory)
    os.makedirs(os.path.dirname(args.data), exist_ok=True)
    torch.save({
        **{name: torch.cat(values) for name, values in recorder.rows.items()},
        "memory_module": memory.state_dict(),
        "embed_dim": memory.query_dim(),
        "layout": list(memory.sg_shapes().items()),
    }, args.data)
    print(f"Saved {sum(len(v) for v in recorder.rows['target'])} rows to {args.data}")


# ---------------------------------------------------------------- fit

def split_memory(h: Tensor, layout) -> dict[str, Tensor]:
    """[N, P] memory half of the flat state -> name -> [N, *shape]."""
    memory_part = [(name.removeprefix("memory."), shape) for name, shape in layout if name.startswith("memory.")]
    pieces = h.split([prod(shape) for _, shape in memory_part], dim=1)
    return {name: piece.view(h.shape[0], *shape) for (name, shape), piece in zip(memory_part, pieces)}


def fit_probes(memory: TitansMemory, h: State, g: Tensor, n: int, shared: bool, steps: int, lr: float, out_norm: bool) -> Tensor:
    """Minimise the mean per-state relative error over free probes/cotangents. Returns the per-row squared error."""
    rows, d = g.shape[0], memory.query_dim()

    def read(params: State, q: Tensor) -> Tensor:
        return memory.read_state(params, q, detach_norms=True, out_norm=out_norm)

    p = torch.randn((n, d) if shared else (rows, n, d), device=g.device, requires_grad=True)
    u = (0.1 * torch.randn(rows, n, d, device=g.device)).requires_grad_()
    u_mom = (0.1 * torch.randn(rows, n, d, device=g.device)).requires_grad_()
    optimizer = torch.optim.Adam([p, u, u_mom], lr=lr)
    energy = g.pow(2).sum(1)

    def row_error() -> Tensor:
        ghat = probe_gradients(read, h, p, u, u_mom)
        return (flatten({name: ghat[name] for name in memory.sg_shapes()}) - g).pow(2).sum(1)

    for _ in range(steps):
        optimizer.zero_grad()
        (row_error() / energy).mean().backward()
        optimizer.step()
    with torch.no_grad():
        return row_error()


def svd_error(g: Tensor, layout, n: int) -> Tensor:
    """Per-row squared error of the best rank-n approximation of each weight-matrix gradient (vectors are free)."""
    err = torch.zeros(g.shape[0], device=g.device)
    for (name, shape), piece in zip(layout, g.split([prod(s) for _, s in layout], dim=1)):
        if len(shape) == 2:
            s = torch.linalg.svdvals(piece.view(-1, *shape))
            err += s[:, n:].pow(2).sum(1)
    return err


def fit(args) -> None:
    data = torch.load(args.data, weights_only=False)
    device = args.device
    keep = data["target"].pow(2).sum(1) > 0
    g = data["target"][keep].to(device)
    boundary = data["boundary"][keep].to(device)
    full_err = data["full_err"][keep].to(device)
    energy = g.pow(2).sum(1)

    memory = titans_mlp(ff_mult=4)(data["embed_dim"])
    assert isinstance(memory, TitansMemory)
    memory.load_state_dict(data["memory_module"])
    memory.to(device)
    h = split_memory(data["memory"][keep].to(device), data["layout"])

    subsets = {"all": torch.ones_like(boundary), "boundary": boundary, "inner": ~boundary}

    def relative(err: Tensor) -> dict[str, float]:
        return {name: (err[mask].sum() / energy[mask].sum()).item() for name, mask in subsets.items()}

    results = {"rows": {name: int(mask.sum()) for name, mask in subsets.items()}, "bar_full_predictor": relative(full_err)}
    print(f"rows: {results['rows']}")
    print(f"bar (full predictor): {results['bar_full_predictor']}")
    print("| n | variant | all | boundary | inner |\n|---|---|---|---|---|")
    for n in N_VALUES:
        variants = {
            "a_per_sample": lambda: fit_probes(memory, h, g, n, shared=False, steps=args.steps, lr=args.lr, out_norm=args.out_norm),
            "b_shared": lambda: fit_probes(memory, h, g, n, shared=True, steps=args.steps, lr=args.lr, out_norm=args.out_norm),
            "c_svd": lambda: svd_error(g, data["layout"], n),
        }
        for variant, run in variants.items():
            torch.manual_seed(0)
            score = relative(run())
            results[f"n{n}_{variant}"] = score
            print(f"| {n} | {variant} | {score['all']:.3f} | {score['boundary']:.3f} | {score['inner']:.3f} |", flush=True)

    out = os.path.splitext(args.data)[0] + ("_fit_out_norm.json" if args.out_norm else "_fit.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["collect", "fit"])
    parser.add_argument("--data", default="results/sg_oracle/seed0.pt")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batches", type=int, default=1500)
    parser.add_argument("--record-from", type=int, default=1000)
    parser.add_argument("--record-every", type=int, default=25)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out-norm", action="store_true", help="probe with the normalised read (default: raw, as logged)")
    args = parser.parse_args()
    {"collect": collect, "fit": fit}[args.stage](args)
