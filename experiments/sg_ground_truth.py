"""Ground truth for the synthetic gradient: does ghat carry the credit that full BPTT would?

Trains a c50 arm exactly as experiments/xmaze_c50.py does (wandb off). At chosen batches it pauses and, on fixed batches
(a separate sample stream) with the current weights, runs three passes that differ only in how gradients flow back to each chunk start k:

    true   no cuts (full BPTT)          G_k  = dL_total / dh_k               what an SG should ideally supply
    local  cuts, nothing injected       L_k  = gradient from h_k's own window  what no_sg gets
    sg     cuts, ghat injected          T_k  = the predictor's training target (bootstrapped through the next ghat)

plus the predictor's own prediction H_k = g_scale[k] * ghat(h_k) (same units as G). F_k = G_k - L_k is the credit from
beyond the window: the only part the SG adds. All three passes use the same per-window loss as training, so G is the
gradient of exactly the objective being trained. The pause saves and restores every RNG and leaves no gradients behind,
so the run follows its wandb twin (training is deterministic per seed).

Per chunk position, over all held-out rows:
    rms_G, F_frac           gradient size, and ||F||^2 / ||G||^2: how much credit comes from beyond the window
    cos_H_G, cos_T_G        does the prediction / the training target point along the true gradient?
    cos_TL_F                does the bootstrapped future part of the target (T - L) match the true future part F?
    cue_frac_X              share of X's energy explained by the cue (between-cue variance / energy), for X in G, F, L, T,
                            H: is cue credit there, and do the target / prediction carry as much of it as the truth?
    state_cue_sep           ||mean h_k over cue 1 - mean over cue 0|| / rms(h_k): how far apart the cues put the state.
                            ghat is a function of h_k, so if the cue barely moves h_k, no predictor can make ghat
                            cue-dependent there
    cue_cos_H, cue_cos_T    cosine of the cue-1 minus cue-0 mean difference with that of G: does ghat / the target get
    cue_cos_TL_F            the cue-dependent direction right (and the future part of it)?
    gate_m, gate_s, gate_lr the write at the end of chunk k: mean memory retention, momentum retention and write step
                            size (per-token lr gate). Saturation here means the outer loop has pushed the write to its limit
    cue_rel_G               reliability of G's cue difference: cosine between estimates from two halves of the rows.
                            Low means the cue_* numbers at that position are noise. (The c50 dataset has only 2 distinct
                            episodes, one per cue, so every between-episode difference is the cue and this is exactly 1.)

    uv run python -m experiments.sg_ground_truth --arm probe_v4 --seed 1                  # a c50 arm
    uv run python -m experiments.sg_ground_truth --arm probe_v4 --seed 2 --injection-scale 0   # no_sg dynamics
    uv run python -m experiments.sg_ground_truth --experiment xmaze_sg_sweep --index 9 --batches 2000  # any experiment
"""
import argparse
import dataclasses
import json
import os
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import DataLoader

import importlib

import experiments.xmaze_c50 as c50
from trainers.BaseTrainer import BaseTrainer
from trainers.EpisodeTrainer import SyntheticGradientExtension
from trainers.EpisodeTrainer.SyntheticGradientExtension import SG_ModuleManager
from trainers.TrainingContracts import TrainingExtension
from train import train

PASSES = ("G", "L", "T", "H")


def flat(state: dict[str, Tensor]) -> Tensor:
    return torch.cat([t.flatten(1) for t in state.values()], dim=1)


# ---------------------------------------------------------------- the three passes

def chunk_start_gradients(trainer: BaseTrainer, manager: SG_ModuleManager, batch, cut: bool, inject: bool):
    """Replays EpisodeTrainer.iter on one batch without an optimiser step.

    Returns the gradient at every chunk start ([rows, 2P], rows = chunks x batch, chunk-major), and the tracked
    states with their positions and contexts.
    """
    s, a, r, t, m = batch
    model = trainer.model
    C, T = trainer.model_config.context_len, s.shape[1]
    steps = [(i, min(i + C, T)) for i in range(0, T, C)]
    per_window = trainer.train_config.detach_every or len(steps)
    windows = [steps[i:i + per_window] for i in range(0, len(steps), per_window)]
    n_total = m.sum()

    model.reset_states(s.shape[0])
    manager.start_episode()
    data, total = [], torch.zeros((), device=s.device)
    for i, window in enumerate(windows):
        preds = []
        for lo, hi in window:
            manager.track_state()
            preds.append(model(r[:, lo:hi], s[:, lo:hi], a[:, lo:hi], t[:, lo:hi]))
        lo, hi = window[0][0], window[-1][1]
        m_w = m[:, lo:hi]
        loss_w = model.loss(a[:, lo:hi], torch.cat(preds, dim=1), m_w) * (m_w.sum() / n_total) if m_w.sum() > 0 else 0
        if not cut:
            total = total + loss_w
            continue
        if inject and i < len(windows) - 1:
            loss_w = loss_w + manager.future_loss()
        if torch.is_tensor(loss_w) and loss_w.requires_grad:
            loss_w.backward()
        data.append(manager.window_data())
        manager.tracked_states = []
        model.detach_states()
    if not cut:
        total.backward()
        data.append(manager.window_data())
        manager.tracked_states = []
    model.zero_grad(set_to_none=True)
    return data


def concat(data, field):
    values = [getattr(d, field) for d in data]
    if isinstance(values[0], dict):
        return {n: torch.cat([v[n] for v in values]) for n in values[0]}
    return torch.cat(values)


# ---------------------------------------------------------------- accumulating the comparison

class PositionStats:
    """Sums over held-out rows at one chunk position. Cue means are kept per half of the rows (even/odd batches),
    so the reliability of a cue difference can be measured."""

    def __init__(self) -> None:
        self.n = 0
        self.energy = {k: 0.0 for k in ("G", "L", "F", "T", "H", "h")}
        self.cos = {k: 0.0 for k in ("H_G", "T_G", "TL_F")}
        self.cue_sum: dict[tuple[str, int, int], Tensor] = {}
        self.cue_n = torch.zeros(2, 2)

    def add(self, x: dict[str, Tensor], cue: Tensor, half: int) -> None:
        self.n += cue.numel()
        for k, v in x.items():
            self.energy[k] += v.pow(2).sum().item()
        self.cos["H_G"] += F.cosine_similarity(x["H"], x["G"], dim=1).sum().item()
        self.cos["T_G"] += F.cosine_similarity(x["T"], x["G"], dim=1).sum().item()
        self.cos["TL_F"] += F.cosine_similarity(x["T"] - x["L"], x["F"], dim=1).sum().item()
        for c in (0, 1):
            rows = cue == c
            self.cue_n[half, c] += rows.sum().item()
            for k, v in x.items():
                key = (k, half, c)
                self.cue_sum[key] = self.cue_sum.get(key, 0) + v[rows].sum(0)

    def cue_diff(self, k: str, halves=(0, 1)) -> Tensor:
        """Mean over cue-1 rows minus mean over cue-0 rows."""
        def mean(c):
            return sum(self.cue_sum[(k, h, c)] for h in halves) / self.cue_n[list(halves), c].sum().clamp(min=1)
        return mean(1) - mean(0)

    def summary(self) -> dict[str, float]:
        e, n = self.energy, max(self.n, 1)
        n0, n1 = self.cue_n[:, 0].sum().item(), self.cue_n[:, 1].sum().item()

        def cue_frac(k):    # between-cue energy / total energy
            return (n0 * n1 / max(n0 + n1, 1)) * self.cue_diff(k).pow(2).sum().item() / max(e[k], 1e-30)

        def cue_cos(a, b):
            return F.cosine_similarity(a, b, dim=0).item()

        d = {k: self.cue_diff(k) for k in ("G", "L", "F", "T", "H")}
        return {
            "rows": self.n,
            "rms_G": (e["G"] / n) ** 0.5,
            "F_frac": e["F"] / max(e["G"], 1e-30),
            "H_over_G": (e["H"] / max(e["G"], 1e-30)) ** 0.5,
            "cos_H_G": self.cos["H_G"] / n,
            "cos_T_G": self.cos["T_G"] / n,
            "cos_TL_F": self.cos["TL_F"] / n,
            **{f"cue_frac_{k}": cue_frac(k) for k in ("G", "F", "L", "T", "H")},
            "state_cue_sep": self.cue_diff("h").norm().item() / max(e["h"] / n, 1e-30) ** 0.5,
            "cue_cos_H": cue_cos(d["H"], d["G"]),
            "cue_cos_T": cue_cos(d["T"], d["G"]),
            "cue_cos_TL_F": cue_cos(d["T"] - d["L"], d["F"]),
            "cue_rel_G": cue_cos(self.cue_diff("G", (0,)), self.cue_diff("G", (1,))),
        }


# ---------------------------------------------------------------- the extension that pauses training

class GroundTruthProbe(TrainingExtension):
    """Runs the comparison in before_batch at the chosen batches. Insert it before the SG extension."""

    def __init__(self, sg: SyntheticGradientExtension, at: list[int], eval_batches: int, out: str) -> None:
        self.sg, self.at, self.eval_batches, self.out = sg, set(at), eval_batches, out
        self.batch = -1
        self.held_out: list = []
        self.results: list[dict] = []

    def attach(self, trainer) -> None: pass
    def before_chunk(self, trainer) -> None: pass
    def after_batch(self, trainer, primary_loss) -> None: pass
    def post_backward(self, trainer) -> None: pass
    def modify_loss(self, trainer, loss, is_episode_end): return loss

    def before_batch(self, trainer: BaseTrainer) -> None:
        self.batch += 1
        if self.batch not in self.at:
            return
        with preserved_rng():
            if not self.held_out:
                self.held_out = held_out_batches(trainer, self.eval_batches)
            self.results.append({"batch": self.batch, "positions": self.measure(trainer)})
        print_table(self.results[-1])
        os.makedirs(os.path.dirname(self.out), exist_ok=True)
        with open(self.out, "w") as f:
            json.dump(self.results, f, indent=1)

    def measure(self, trainer: BaseTrainer) -> dict[int, dict]:
        manager = self.sg.managers[0]
        assert isinstance(manager, SG_ModuleManager)
        stats: dict[int, PositionStats] = {}
        gate_sums: dict[int, Tensor] = {}
        for i, batch in enumerate(self.held_out):
            true = chunk_start_gradients(trainer, manager, batch, cut=False, inject=False)
            local = chunk_start_gradients(trainer, manager, batch, cut=True, inject=False)
            with GateRecorder(manager.tracked) as gates:
                sg = chunk_start_gradients(trainer, manager, batch, cut=True, inject=True)
            for k, row in enumerate(gates.rows):
                gate_sums[k] = gate_sums.get(k, 0) + row
            position = concat(sg, "position")
            for other in (true, local):     # same rows, same forward values in every pass
                assert torch.equal(concat(other, "position"), position)
                assert torch.allclose(flat(concat(other, "state")), flat(concat(sg, "state")), atol=1e-5)
            G, L, T = (flat(concat(d, "target")) for d in (true, local, sg))
            with torch.no_grad():
                H = torch.cat([flat(manager.predictor(d.state, d.context, d.context_mask))
                               * manager.g_scale[d.position].unsqueeze(1) for d in sg])
            cue = batch[0][:, 0, :2].argmax(-1).repeat(len(position) // batch[0].shape[0])
            x_all = {"G": G, "L": L, "F": G - L, "T": T, "H": H, "h": flat(concat(sg, "state"))}
            for k in position.unique().tolist():
                rows = position == k
                stats.setdefault(k, PositionStats()).add({n: v[rows] for n, v in x_all.items()}, cue[rows], i % 2)
        manager.start_episode()
        result = {k: s.summary() for k, s in sorted(stats.items())}
        for k, total in gate_sums.items():
            gate_m, gate_s, gate_lr = (total / len(self.held_out)).tolist()
            result.setdefault(k, {}).update(gate_m=gate_m, gate_s=gate_s, gate_lr=gate_lr)
        return result


class GateRecorder:
    """Records each write's mean retention gates and write step size (one write per chunk), without changing it."""

    def __init__(self, memory) -> None:
        self.memory, self.rows = memory, []

    def __enter__(self):
        original = self.memory.write

        def write(x, k, v, lr):
            with torch.no_grad():
                self.rows.append(torch.stack([self.memory.m_retain_proj(x).mean(), self.memory.s_retain_proj(x).mean(),
                                              lr.mean()]))
            return original(x, k, v, lr)

        self.memory.write = write
        return self

    def __exit__(self, *exc):
        del self.memory.write


class preserved_rng:
    """Save and restore every RNG, so pausing for the comparison does not change the training trajectory."""

    def __enter__(self):
        self.state = (random.getstate(), np.random.get_state(), torch.get_rng_state(),
                      torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)

    def __exit__(self, *exc):
        py, npy, cpu, cuda = self.state
        random.setstate(py), np.random.set_state(npy), torch.set_rng_state(cpu)
        if cuda is not None:
            torch.cuda.set_rng_state_all(cuda)


def held_out_batches(trainer: BaseTrainer, n: int) -> list:
    """Fixed batches from a separate sample stream (same dataset, own seed), so every measurement uses the same episodes."""
    source = trainer.env_config.get_datasource()
    dataset = trainer.dataset_config.get_dataset(source, trainer.env_config.reward_scaling)
    generator = torch.Generator().manual_seed(12345)
    # The dataset seeds itself from torch.initial_seed(): one worker with its own generator gives an independent stream
    loader = DataLoader(dataset, batch_size=trainer.train_config.batch_size, num_workers=1, generator=generator,
                        collate_fn=trainer.dataset_config.get_collate_fn())
    batches = []
    for batch, _ in zip(loader, range(n)):
        batches.append(tuple(x.to(trainer.train_config.device) for x in batch))
    s = torch.cat([b[0] for b in batches])
    cue = s[:, 0, :2].argmax(-1)
    print(f"held-out: {len(s)} episodes, cue balance {cue.float().mean():.2f}, "
          f"cue-channel spread after t=0: {s[:, 1:, :2].std(0).max():.3g} (0 = cue only at t=0)")
    return batches


def print_table(result: dict) -> None:
    cols = ["rms_G", "F_frac", "H_over_G", "cos_H_G", "cos_T_G", "cos_TL_F", "cue_frac_G", "cue_frac_F",
            "cue_frac_L", "cue_frac_T", "cue_frac_H", "state_cue_sep", "gate_m", "gate_s", "gate_lr", "cue_cos_H", "cue_cos_T", "cue_cos_TL_F"]
    print(f"\n=== batch {result['batch']} ===")
    print("pos " + " ".join(f"{c.removeprefix('cue_'):>11}" for c in cols))
    for k, row in result["positions"].items():
        print(f"{k:>3} " + " ".join(f"{row.get(c, float('nan')):>11.3g}" for c in cols))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", default="xmaze_c50", help="module in experiments/ with make_config(index)")
    parser.add_argument("--index", type=int, default=None, help="run index for --experiment (default: --arm/--seed in c50)")
    parser.add_argument("--arm", default="probe_v4", choices=[a for a, (_, sg) in c50.ARMS.items() if sg is not None])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--injection-scale", type=float, default=None, help="override (0 = no_sg dynamics)")
    parser.add_argument("--batches", type=int, default=4000)
    parser.add_argument("--at", default="0,250,500,1000,1500,2000,2500,3000,3500,3999")
    parser.add_argument("--eval-batches", type=int, default=8)
    args = parser.parse_args()

    if args.index is None:
        config = c50.make_config(c50.index_of(args.arm, args.seed))
    else:
        config = importlib.import_module(f"experiments.{args.experiment}").make_config(args.index)
    if config.trainer.synthetic_grads is None:
        raise SystemExit("the oracle needs an SG arm; use --injection-scale 0 for no_sg dynamics")
    synthetic_grads = config.trainer.synthetic_grads
    if args.injection_scale is not None:
        synthetic_grads = dataclasses.replace(synthetic_grads, injection_scale=args.injection_scale)
    config.trainer = dataclasses.replace(config.trainer, batches=args.batches, do_wandb=False,
                                         synthetic_grads=synthetic_grads)
    tag = config.trainer.run_name + (f"_inj{args.injection_scale:g}" if args.injection_scale is not None else "")
    out = f"results/sg_ground_truth/{tag}.json"

    # Hook in before training starts: wrap get_trainer so the probe is inserted ahead of the SG extension
    get_trainer = type(config.trainer).get_trainer

    def get_trainer_with_probe(self, *a, **k):
        trainer = get_trainer(self, *a, **k)
        sg = next(e for e in trainer.training_extensions if isinstance(e, SyntheticGradientExtension))
        trainer.training_extensions.insert(0, GroundTruthProbe(sg, [int(b) for b in args.at.split(",")], args.eval_batches, out))
        return trainer

    type(config.trainer).get_trainer = get_trainer_with_probe
    train(config)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
