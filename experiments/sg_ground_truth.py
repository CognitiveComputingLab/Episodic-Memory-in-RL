"""Ground truth for the synthetic gradient: does ghat carry the credit that full BPTT would?

Trains an arm exactly as experiments/xmaze_c50_stream.py does (wandb off). At chosen batches it pauses and, on fixed held-out
episodes with the current weights, plays the episodes' windows in order in three passes that differ only in how gradients
flow back to the state h_k entering each window (k: the window's first chunk; the first window is left out):

    true   no cuts (full BPTT)          G_k  = dL_total / dh_k               what an SG should ideally supply
    local  cuts, nothing injected       L_k  = gradient from h_k's own window  what no_sg gets
    sg     cuts, ghat injected          T_k  = the predictor's training target (bootstrapped through the next ghat)

plus the predictor's own prediction H_k = g_scale[k] * ghat(h_k) (same units as G). F_k = G_k - L_k is the credit from
beyond the window: the only part the SG adds. All passes use the training loss, sum over steps / (rows x window length).
Unlike in training, the weights don't change from one window to the next. The pause leaves the run as it was.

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

    uv run python -m experiments.sg_ground_truth --arm probe_bal --seed 1
    uv run python -m experiments.sg_ground_truth --arm probe_bal --seed 2 --injection-scale 0   # no_sg dynamics
"""
import argparse
import dataclasses
import json
import os

import torch
import torch.nn.functional as F
from torch import Tensor

import experiments.xmaze_c50_stream as c50
from datahandling.datasets.configs import EpisodeStreamConfig
from datahandling.WindowBatch import WindowBatch
from experiments.probing import PauseAt, cues, held_out_episodes, windows_of
from train import train
from trainers import Trainer
from trainers.synthetic_gradients import SyntheticGradientExtension


def flat(state: dict[str, Tensor]) -> Tensor:
    return torch.cat([t.flatten(1) for t in state.values()], dim=1)


# ---------------------------------------------------------------- the three passes

def tap(memory) -> dict[str, Tensor]:
    """The state entering a window, set up so that each tensor's .grad becomes the gradient through its later uses only.

    After a cut the tensors are leaves and have that already. Attached tensors are rebound to identity nodes: without
    this, the momentum's .grad would also collect the path through the memory that was computed from it."""
    def node(t: Tensor) -> Tensor:
        if not t.requires_grad:
            return t.requires_grad_()
        t = t.view_as(t)
        t.retain_grad()
        return t

    memory.memory_state, memory.momentum_state = memory.memory_state.apply(node), memory.momentum_state.apply(node)
    return memory.sg_state()


def entering_state_gradients(trainer: Trainer, extension: SyntheticGradientExtension, windows: list[WindowBatch],
                             cut: bool, inject: bool) -> dict[str, Tensor]:
    """Plays one batch of episodes, without any update. Rows of the result: (windows - 1) x episodes, window by window.

    grad: the gradient at the state entering each window.  state, position: that state and its chunk index.
    ghat: the prediction for it, in the gradient's units (with inject only)."""
    model, (manager,) = trainer.model, extension.managers
    model.reset_states(len(windows[0].starts))
    entered, ghats, total = [], [], torch.zeros((), device=windows[0].mask.device)
    for i, window in enumerate(windows):
        if i > 0:
            entered.append((window.timesteps[:, 0] // model.context_len, tap(manager.tracked)))
        pred = model.unroll(window.returns, window.states, window.actions, window.timesteps)
        if window.mask.any():
            loss = model.loss(window.actions, pred, window.mask) * window.mask.mean()
        else:
            loss = pred.sum() * 0
        if inject:
            loss = loss + extension.auxiliary_loss(window)
            if i < len(windows) - 1:
                next_cut = manager.next_cut
                with torch.no_grad():
                    ghat = flat(manager.predictor(next_cut.inputs, next_cut.context))
                ghats.append(ghat * manager.g_scale[next_cut.position][:, None])
        if cut:
            loss.backward()
            model.detach_states()
        else:
            total = total + loss
    if not cut:
        total.backward()
        model.detach_states()
    model.zero_grad(set_to_none=True)
    result = {
        "position": torch.cat([position for position, _ in entered]),
        "state": torch.cat([flat({n: t.detach() for n, t in state.items()}) for _, state in entered]),
        "grad": torch.cat([flat({n: t.grad if t.grad is not None else torch.zeros_like(t) for n, t in state.items()})
                           for _, state in entered]),
    }
    if inject:
        result["ghat"] = torch.cat(ghats)
    return result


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


# ---------------------------------------------------------------- measuring during a pause

class GroundTruth:
    """Runs the comparison and saves it, each time it is called."""

    def __init__(self, trainer: Trainer, eval_batches: int, out: str) -> None:
        dataset = trainer.dataset_config
        if not isinstance(dataset, EpisodeStreamConfig):
            raise ValueError("the oracle needs an arm with cuts between windows")
        self.trainer, self.out = trainer, out
        self.extension = next(e for e in trainer.extensions if isinstance(e, SyntheticGradientExtension))
        self.window_len = dataset.window_chunks * trainer.model_config.context_len
        self.held_out = held_out_episodes(trainer, eval_batches)
        self.results: list[dict] = []

    def __call__(self, batch: int) -> None:
        self.results.append({"batch": batch, "positions": self.measure()})
        print_table(self.results[-1])
        os.makedirs(os.path.dirname(self.out), exist_ok=True)
        with open(self.out, "w") as f:
            json.dump(self.results, f, indent=1)

    def measure(self) -> dict[int, dict]:
        stats: dict[int, PositionStats] = {}
        gate_sums: dict[int, Tensor] = {}
        for i, episodes in enumerate(self.held_out):
            windows = windows_of(episodes, self.window_len)
            passes = {}
            with GateRecorder(self.extension.managers[0].tracked) as gates:
                for name, cut, inject in (("sg", True, True), ("true", False, False), ("local", True, False)):
                    passes[name] = entering_state_gradients(self.trainer, self.extension, windows, cut, inject)
                    if name == "sg":
                        for k, row in enumerate(gates.rows):
                            gate_sums[k] = gate_sums.get(k, 0) + row
            sg, true, local = passes["sg"], passes["true"], passes["local"]
            for other in (true, local):     # same rows, same forward values in every pass
                assert torch.equal(other["position"], sg["position"])
                assert torch.allclose(other["state"], sg["state"], atol=1e-5)
            G, L, T, H = true["grad"], local["grad"], sg["grad"], sg["ghat"]
            cue = cues(episodes.states).repeat(len(windows) - 1)
            x_all = {"G": G, "L": L, "F": G - L, "T": T, "H": H, "h": sg["state"]}
            for k in sg["position"].unique().tolist():
                rows = sg["position"] == k
                stats.setdefault(k, PositionStats()).add({n: v[rows] for n, v in x_all.items()}, cue[rows], i % 2)
        result = {k: s.summary() for k, s in sorted(stats.items())}
        for k, total in gate_sums.items():
            gate_m, gate_s, gate_lr = (total / len(self.held_out)).tolist()
            result.setdefault(k, {}).update(gate_m=gate_m, gate_s=gate_s, gate_lr=gate_lr)
        return dict(sorted(result.items()))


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


def print_table(result: dict) -> None:
    cols = ["rms_G", "F_frac", "H_over_G", "cos_H_G", "cos_T_G", "cos_TL_F", "cue_frac_G", "cue_frac_F",
            "cue_frac_L", "cue_frac_T", "cue_frac_H", "state_cue_sep", "gate_m", "gate_s", "gate_lr", "cue_cos_H", "cue_cos_T", "cue_cos_TL_F"]
    print(f"\n=== batch {result['batch']} ===")
    print("pos " + " ".join(f"{c.removeprefix('cue_'):>11}" for c in cols))
    for k, row in result["positions"].items():
        print(f"{k:>3} " + " ".join(f"{row.get(c, float('nan')):>11.3g}" for c in cols))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm", default="probe_bal", choices=[a for a, arm in c50.ARMS.items() if arm.synthetic_grads])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--injection-scale", type=float, default=None, help="override (0 = no_sg dynamics)")
    parser.add_argument("--batches", type=int, default=c50.BATCHES)
    parser.add_argument("--at", type=int, nargs="*", help="batches to measure at (default: 11, evenly spaced)")
    parser.add_argument("--eval-batches", type=int, default=8)
    args = parser.parse_args()

    config = c50.make_config(c50.index_of(args.arm, args.seed))
    synthetic_grads = config.trainer.synthetic_grads
    if args.injection_scale is not None:
        synthetic_grads = dataclasses.replace(synthetic_grads, injection_scale=args.injection_scale)
    config.trainer = dataclasses.replace(config.trainer, batches=args.batches, do_wandb=False, checkpoint_path=None,
                                         synthetic_grads=synthetic_grads)
    tag = config.trainer.run_name + (f"_inj{args.injection_scale:g}" if args.injection_scale is not None else "")
    out = f"results/sg_ground_truth/{tag}.json"
    at = set(args.at or [round(i * (args.batches - 1) / 10) for i in range(11)])

    train(config, lambda trainer: trainer.extensions.insert(
        0, PauseAt(trainer, at.__contains__, GroundTruth(trainer, args.eval_batches, out))))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
