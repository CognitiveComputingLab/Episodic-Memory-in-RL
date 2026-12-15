"""Titans memory gates of saved experiments.xmaze_c50_d1 checkpoints, per token within a c50 episode.

Each checkpoint is resumed for one training batch with experiments.retention_trace.RetentionTrace attached (wandb off,
no checkpointing, no evaluation), so the gates are those of the checkpoint's weights in the same training-mode forward
that experiments/retention_trace.py records. Traces are cached in results/checkpoint_gates/<run>_b<batch>.json.
Note checkpoint_0.pt is saved after batch 0's update, i.e. one optimiser step after initialisation.

Figures (results/checkpoint_gates/):
    gates_heatmap.png   per-token m, s and lr (cue-averaged), averaged over seeds; one panel per (arm, checkpoint)
    gates_heatmap_lowest_cue_lr.png   the same for one seed: the one whose cue token starts with the lowest write lr
    gates_heatmap_change.png   per-token change of m, s and lr from the first to the last checkpoint, seed mean
                        (green -1, white 0, blue +1)
    gates_heatmap_change_d2.png   (--detach2) the same for detach_every=2, from what exists: the replays saved in
                        results/retention_trace (1-2 seeds per arm, batch 0 to 4750; xmaze_c50 saved no checkpoints)
    gates_by_seed.png   chunk-mean gates per seed at the last checkpoint, held vs not held, with the first
                        checkpoint's seed mean for reference

    uv run python -m experiments.checkpoint_gates
    uv run python -m experiments.checkpoint_gates --arms probe_m95 full_m95 --checkpoints 0 2000 4999
    uv run python -m experiments.checkpoint_gates --detach2
"""
import argparse
import dataclasses
import json
import os

import numpy as np

import experiments.xmaze_c50_d1 as d1
from experiments.retention_trace import RetentionTrace
from train import train
from trainers.EpisodeTrainer import EpisodeTrainConfig

OUT = "results/checkpoint_gates"
HELD = 0.006        # "held": mean train loss over the last 100 batches below this (log convention)
BLUES = ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]     # sequential ramp, as retention_trace's heatmap
HELD_COLOUR, FAILED_COLOUR, REF_COLOUR = "#257de0", "#f47230", "#666666"


def trace(arm: str, seed: int, batch: int) -> str:
    config = d1.make_config(d1.index_of(arm, seed))
    path = f"{OUT}/{config.trainer.run_name}_b{batch}.json"
    if os.path.exists(path):
        return path
    checkpoint = os.path.join(config.trainer.checkpoint_path, f"checkpoint_{batch}.pt")
    config.trainer = dataclasses.replace(config.trainer, resume_from=checkpoint, batches=batch + 2, do_wandb=False,
                                         checkpoint_path=None, eval_every=10**9)
    config.dataset = dataclasses.replace(config.dataset, workers=0)
    get_trainer, traces = EpisodeTrainConfig.get_trainer, []

    def get_trainer_with_trace(self, *a, **k):
        trainer = get_trainer(self, *a, **k)
        traces.append(RetentionTrace(trainer, path, every=1))
        return trainer

    EpisodeTrainConfig.get_trainer = get_trainer_with_trace
    try:
        train(config)
    finally:
        EpisodeTrainConfig.get_trainer = get_trainer
    traces[0].save()
    return path


def final_losses(arms: list[str], seeds: range) -> dict[str, float]:
    """Mean train/loss over each run's last 100 batches, from wandb (cached)."""
    cache = f"{OUT}/final_losses.json"
    losses = json.load(open(cache)) if os.path.exists(cache) else {}
    names = [f"{arm}_s{seed}" for arm in arms for seed in seeds]
    if any(n not in losses for n in names):
        import wandb
        api = wandb.Api()
        for run in api.runs(f"{api.default_entity}/{d1.PROJECT}"):
            if run.name in names and run.name not in losses:
                h = run.history(keys=["train/loss"], samples=100000, pandas=False)
                last = sorted(h, key=lambda x: x["_step"])[-100:]
                losses[run.name] = float(np.mean([x["train/loss"] for x in last]))
        json.dump(losses, open(cache, "w"), indent=1)
    return losses


def gates(path: str) -> dict[str, np.ndarray]:
    """Per-token gates of the traced batch: m_A, m_B, s, lr as [writes, tokens] arrays (s and lr cue-averaged)."""
    return snapshot_gates(next(iter(json.load(open(path))["snapshots"].values())))


def snapshot_gates(snapshot: dict) -> dict[str, np.ndarray]:
    writes = snapshot["writes"]
    g = lambda name, cue: np.array([w[name][cue] for w in writes])
    return {"m_A": g("m", 0), "m_B": g("m", 1), "s": (g("s", 0) + g("s", 1)) / 2, "lr": (g("lr", 0) + g("lr", 1)) / 2}


CUE_TOKEN = 1      # chunk 0, token 1: the state token of step 0, i.e. the cue observation (largest input by far)


def lowest_cue_lr_seed(arm: str, seeds, batch: int) -> int:
    """The seed whose cue token starts with the smallest write lr (seeds share their initial weights across arms)."""
    return min(seeds, key=lambda s: gates(f"{OUT}/{arm}_s{s}_b{batch}.json")["lr"][0, CUE_TOKEN])


def heatmap(arms, seeds, batches, losses, out, note=""):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("blues", BLUES)
    panels = [(arm, b) for arm in arms for b in batches]
    fig, axes = plt.subplots(len(panels), 1, figsize=(11, 1.0 * len(panels) + 1.2), squeeze=False, sharex=True,
                             gridspec_kw={"hspace": 0.65})
    for ax, (arm, b) in zip(axes[:, 0], panels):
        runs = [gates(f"{OUT}/{arm}_s{s}_b{b}.json") for s in seeds]
        mean = {k: np.mean([r[k] for r in runs], axis=0) for k in runs[0]}
        writes, tokens = mean["m_A"].shape
        m = (mean["m_A"] + mean["m_B"]) / 2
        grid = np.stack([m.ravel(), mean["s"].ravel(), mean["lr"].ravel()])
        image = ax.imshow(grid, aspect="auto", cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
        for i in range(1, writes):
            ax.axvline(i * tokens - 0.5, color="white", lw=2)
        ax.set_yticks(range(3), ["m", "s", "lr"], fontsize=8)
        ax.set_xticks([(i + 0.5) * tokens - 0.5 for i in range(writes)], ["0 cue"] + [str(i) for i in range(1, writes)],
                      fontsize=8)
        if len(seeds) == 1:
            loss = losses[f"{arm}_s{seeds[0]}"]
            status = f"seed {seeds[0]}; {'held' if loss < HELD else 'not held'} at the end, final loss {loss:.4f}"
        else:
            status = f"mean of {len(seeds)} seeds; {sum(losses[f'{arm}_s{s}'] < HELD for s in seeds)}/{len(seeds)} " \
                     f"held at the end"
        ax.set_title(f"{arm}, checkpoint {b}   ({status})", fontsize=9, loc="left")
        ax.tick_params(length=0, labelbottom=ax is axes[-1, 0])
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[-1, 0].set_xlabel("written chunk within the episode (15 tokens each, 3 per step; the junction is in chunk 10, "
                           "which is read but not written)", fontsize=9)
    fig.suptitle(f"Titans memory gates per token within a c50 episode (detach_every=1), by checkpoint{note}",
                 fontsize=11, x=0.01, ha="left", y=0.995)
    bar = fig.colorbar(image, ax=axes[:, 0], fraction=0.02, pad=0.01)
    bar.set_label("gate value", fontsize=9)
    fig.text(0.01, 0.0, "m: memory retention, s: momentum retention, lr: write step size (all averaged over the two "
             "cues). The memory applies each gate's mean over the chunk. Checkpoint 0 is one optimiser step after "
             "initialisation.", fontsize=8, color="#555555")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved {out}")


def change_heatmap(arms, seeds, first, last, losses, out):
    """Per-token change of each gate from checkpoint `first` to `last`, averaged over seeds; one panel per arm."""
    panels = [checkpoint_panel(arm, seeds, first, last, losses) for arm in arms]
    plot_change(panels, f"from checkpoint {first} to checkpoint {last}, c50 detach_every=1",
                f"gate at {last} minus gate at {first}", "", out)


def checkpoint_panel(arm, seeds, first, last, losses):
    """(title, [(gates at first, gates at last) per seed]) for a d1 arm."""
    held = sum(losses[f"{arm}_s{s}"] < HELD for s in seeds)
    return (f"{arm}   (mean of {len(seeds)} seeds; {held}/{len(seeds)} held at the end)",
            [tuple(gates(f"{OUT}/{arm}_s{s}_b{b}.json") for b in (first, last)) for s in seeds])


DETACH2 = {     # label -> (xmaze_c50 arm, seeds with a saved replay in results/retention_trace)
    "no_sg": ("no_sg", [0, 1]), "no_sg_m95": ("no_sg_m95", [1, 3]),
    "probe_bal": ("probe_memcond_balanced_v4", [0, 3]), "probe_bal_m95": ("probe_memcond_balanced_v4_m95", [3]),
    "full_bal": ("full_cin_bal_v4", [0, 2]),
}


def detach2_change_heatmap(out):
    """change_heatmap for detach_every=2. Full BPTT has no cuts, so its panels are d1's checkpoints."""
    bptt = ["bptt", "bptt_m95"]
    losses = final_losses(bptt, range(d1.SEEDS))
    panels = [checkpoint_panel(arm, range(d1.SEEDS), 0, 4999, losses) for arm in bptt]
    for label, (arm, seeds) in DETACH2.items():
        runs, status = [], []
        for s in seeds:
            data = json.load(open(f"results/retention_trace/{arm}_s{s}.json"))
            snapshots = sorted(data["snapshots"], key=int)
            runs.append(tuple(snapshot_gates(data["snapshots"][b]) for b in (snapshots[0], snapshots[-1])))
            held = np.mean([r["loss"] for r in data["rows"][-100:]]) < HELD
            status.append(f"seed {s} {'held' if held else 'failed'}")
        panels.append((f"{label}   ({f'mean of {len(seeds)} seeds' if len(seeds) > 1 else '1 seed only'}: "
                       f"{', '.join(status)})", runs))
    plot_change(panels, "over training, c50 detach_every=2", "gate at the end minus gate at the start",
                "\nTruncated arms: batch 0 to 4750, only the seeds with a saved trace (none for full_bal_m95). bptt arms: "
                "checkpoint 0 to 4999 of the detach_every=1 set (no cuts, so the same runs apply).", out)


def plot_change(panels, what, bar_label, note, out):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("green_white_blue", ["#008a17", "#ffffff", "#1b64be"])
    fig, axes = plt.subplots(len(panels), 1, figsize=(11, 1.0 * len(panels) + 1.2), squeeze=False, sharex=True,
                             gridspec_kw={"hspace": 0.65})
    for ax, (title, runs) in zip(axes[:, 0], panels):
        delta = []
        for a, b in runs:
            delta.append(np.stack([((b["m_A"] + b["m_B"]) - (a["m_A"] + a["m_B"])) / 2, b["s"] - a["s"], b["lr"] - a["lr"]]))
        delta = np.mean(delta, axis=0)                               # [gate, writes, tokens]
        writes, tokens = delta.shape[1:]
        image = ax.imshow(delta.reshape(3, -1), aspect="auto", cmap=cmap, vmin=-1, vmax=1, interpolation="nearest")
        for i in range(1, writes):
            ax.axvline(i * tokens - 0.5, color="#bbbbbb", lw=1.5)
        ax.set_yticks(range(3), ["m", "s", "lr"], fontsize=8)
        ax.set_xticks([(i + 0.5) * tokens - 0.5 for i in range(writes)], ["0 cue"] + [str(i) for i in range(1, writes)],
                      fontsize=8)
        ax.set_title(title, fontsize=9, loc="left")
        print(title, "| mean change m, s, lr:", delta.mean(axis=(1, 2)).round(2), "| cue token lr:", delta[2, 0, CUE_TOKEN].round(2))
        ax.tick_params(length=0, labelbottom=ax is axes[-1, 0])
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[-1, 0].set_xlabel("written chunk within the episode (15 tokens each, 3 per step; the junction is in chunk 10, "
                           "which is read but not written)", fontsize=9)
    fig.suptitle(f"Change in Titans memory gates per token {what}", fontsize=11, x=0.01, ha="left", y=0.995)
    bar = fig.colorbar(image, ax=axes[:, 0], fraction=0.02, pad=0.01, ticks=[-1, -0.5, 0, 0.5, 1])
    bar.set_label(bar_label, fontsize=9)
    fig.text(0.01, 0.0, "m: memory retention, s: momentum retention, lr: write step size (all averaged over the two "
             "cues). Blue: the gate rose during training; green: it fell." + note, fontsize=8, color="#555555", va="top" if note else "baseline")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved {out}")


def by_seed(arms, seeds, batches, losses, out):
    import matplotlib.pyplot as plt
    first, last = batches[0], batches[-1]
    names = {"m": "memory retention m", "s": "momentum retention s", "lr": "write step size lr"}
    fig, axes = plt.subplots(3, len(arms), figsize=(3.1 * len(arms), 7.2), sharex=True, sharey="row", squeeze=False)
    for col, arm in enumerate(arms):
        for row, gate in enumerate(names):
            ax = axes[row, col]
            chunk_mean = lambda g: ((g["m_A"] + g["m_B"]) / 2 if gate == "m" else g[gate]).mean(axis=1)
            ref = np.mean([chunk_mean(gates(f"{OUT}/{arm}_s{s}_b{first}.json")) for s in seeds], axis=0)
            x = np.arange(len(ref))
            ax.plot(x, ref, color=REF_COLOUR, lw=1.5, ls=":", label=f"checkpoint {first}, seed mean")
            for s in seeds:
                held = losses[f"{arm}_s{s}"] < HELD
                ax.plot(x, chunk_mean(gates(f"{OUT}/{arm}_s{s}_b{last}.json")), lw=1.5, alpha=0.85,
                        color=HELD_COLOUR if held else FAILED_COLOUR, ls="-" if held else "--")
            ax.set_ylim(0, 1)
            ax.grid(axis="y", color="#e6e6e6", lw=0.8)
            ax.tick_params(labelsize=8, length=0)
            for spine in ("top", "right"):
                ax.spines[spine].set_visible(False)
            if row == 0:
                held_n = sum(losses[f"{arm}_s{s}"] < HELD for s in seeds)
                ax.set_title(f"{arm}  ({held_n}/{len(seeds)} held)", fontsize=9)
            if col == 0:
                ax.set_ylabel(names[gate], fontsize=9)
            if row == 2:
                ax.set_xlabel("written chunk (0 = cue)", fontsize=9)
                ax.set_xticks(x)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=HELD_COLOUR, lw=1.5, label=f"checkpoint {last}, held seed"),
               Line2D([], [], color=FAILED_COLOUR, lw=1.5, ls="--", label=f"checkpoint {last}, not held"),
               Line2D([], [], color=REF_COLOUR, lw=1.5, ls=":", label=f"checkpoint {first}, seed mean")]
    fig.legend(handles=handles, loc="upper left", ncol=3, fontsize=8, frameon=False, bbox_to_anchor=(0.01, 0.995))
    fig.suptitle(f"Chunk-mean Titans gates per seed, c50 detach_every=1 (held: final 100-batch loss < {HELD})",
                 fontsize=11, x=0.01, ha="left", y=1.03)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arms", nargs="+", default=["bptt", "bptt_m95", "no_sg_m95", "probe_bal", "probe_bal_m95", "full_bal",
                                                         "full_bal_m95"])
    parser.add_argument("--checkpoints", nargs="+", type=int, default=[0, 4999])
    parser.add_argument("--seeds", type=int, default=d1.SEEDS)
    parser.add_argument("--detach2", action="store_true", help="only the detach_every=2 change heatmap, from saved replays")
    args = parser.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if args.detach2:
        return detach2_change_heatmap(f"{OUT}/gates_heatmap_change_d2.png")
    seeds = range(args.seeds)
    for arm in args.arms:
        for seed in seeds:
            for b in args.checkpoints:
                trace(arm, seed, b)
    losses = final_losses(args.arms, seeds)
    heatmap(args.arms, seeds, args.checkpoints, losses, f"{OUT}/gates_heatmap.png")
    low = lowest_cue_lr_seed(args.arms[0], seeds, args.checkpoints[0])
    heatmap(args.arms, [low], args.checkpoints, losses, f"{OUT}/gates_heatmap_lowest_cue_lr.png",
            note=f": the seed whose cue token starts with the lowest write lr")
    change_heatmap(args.arms, seeds, args.checkpoints[0], args.checkpoints[-1], losses, f"{OUT}/gates_heatmap_change.png")
    by_seed(args.arms, seeds, args.checkpoints, losses, f"{OUT}/gates_by_seed.png")


if __name__ == "__main__":
    main()
