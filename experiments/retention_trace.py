"""Per-chunk trace of the Titans memory's gates on c50: does the memory forget along the corridor?

Replays a c50 arm exactly as experiments/xmaze_c50.py trains it (training is deterministic per seed), with wandb off.
Any arm works, no_sg included. For every training write it records, by write index within the episode (chunk 0 holds
the cue, the last chunk the junction):
    m, s, lr        mean over rows of the memory retention, momentum retention and write step-size gates
                    (the module averages the per-token gate over the chunk; m and s here are that average)
    sep             distance between the two cues' memory states after the write, relative to the memory's RMS:
                    the cue's share of the memory, which uniform decay leaves unchanged
    new             size of the write (memory after minus what the decay kept) relative to the memory
and, by chunk (the memory state that chunk's reads see: chunk 0 sees W_0, chunk j the state after write j-1), the cue
recall measures. A = cue A's rows, B = cue B's; k_c, v_c = the cue token's key and v_norm(value) at write 0 (the token
whose input differs most between the cues: the cue observation's state token); M_c(k) = the raw memory output (no out_norm), averaged over cue c's rows:
    store_diff      storage: cos(M_A(k) - M_B(k), v_A - v_B), averaged over k in {k_A, k_B}. Both memories at the same
                    key, so only what was written differs; 0 for identical memories. Is the cue-specific part of the
                    value still stored at the cue's key?
    store_own       cos(M_c(k_c), v_c) - cos(M_other(k_c), v_c), averaged over the cues: own memory against the other cue's
    store_err       the inner loss on the cue pair, mean((M_c(k_c) - v_c)^2) averaged over the cues (Euclidean; it also
                    falls with decay, which shrinks the output)
    read_diff       retrieval: cos(M_A(q_A) - M_B(q_B), v_A - v_B) at the model's own queries, per token; the chunk mean
                    in rows. Does what the model actually reads carry the cue's value?
    read_sep        RMS(r_A - r_B) / RMS(r) of the out_norm-ed reads r, per token: how much of the read differs by cue,
                    in any direction
Snapshots every --every batches hold the per-token gates split by cue and the per-token read_diff / read_sep (rows are
grouped by their chunk-0 input: c50 has one episode per cue).

    uv run python -m experiments.retention_trace --arm no_sg --seed 0
    uv run --with pandas python -m experiments.retention_trace --show results/retention_trace/no_sg_s0.json
    uv run python -m experiments.retention_trace --heatmap results/retention_trace/*.json --at 4750
    uv run python -m experiments.retention_trace --heatmap results/retention_trace/*.json --kind recall --out ...
"""
import argparse
import dataclasses
import json
import os
from collections import defaultdict

import torch
import torch.nn.functional as F
from torch.func import vmap

import experiments.xmaze_c50 as c50
from models.modules.TTT.TitansMemory import TitansMemory
from train import train


def flat(state) -> torch.Tensor:
    return torch.cat([t.flatten(1) for t in state.values()], 1)


class RetentionTrace:
    def __init__(self, trainer, out: str, every: int) -> None:
        self.out, self.every = out, every
        self.rows: list[dict] = []
        self.snapshots: dict[int, dict] = {}
        self.cur: dict[str, list] = defaultdict(list)
        self.write_index, self.cue = 0, None
        self.chunk, self.queries, self.cue_kv = 0, [], None     # read chunk index, its buffered queries, (keys, values)
        mems = [m for m in trainer.model.modules() if isinstance(m, TitansMemory)]
        assert len(mems) == 1, "one Titans layer expected"
        self._wrap(trainer, mems[0])

    def _wrap(self, trainer, mem: TitansMemory) -> None:
        reset, write, iterate, read = mem.reset_state, mem.write, trainer.iter, mem.forward

        def reset_state(batch):
            self._flush_reads(mem)      # the last chunk's reads, if an evaluation reset comes before traced_iter
            self.write_index, self.cue = 0, None
            self.chunk, self.queries, self.cue_kv = 0, [], None
            return reset(batch)

        def traced_read(q):
            if mem.training:
                self.queries.append(q.detach())
            return read(q)

        def traced_write(x, k, v, lr):
            if not mem.training:
                return write(x, k, v, lr)
            with torch.no_grad():
                self._record(x, mem, lr)
                if self.write_index == 0:
                    self._set_cue(x, k, mem.v_norm(v))
                self._flush_reads(mem)   # this chunk's reads saw the state before this write
                before = flat(mem.memory_state) * mem.m_retain_proj(x).mean(dim=1)     # what the decay keeps
            result = write(x, k, v, lr)
            with torch.no_grad():
                self._record_state(before, flat(mem.memory_state))
            self.write_index += 1
            return result

        def traced_iter():
            loss = iterate()
            self._flush_reads(mem)      # the last chunk reads the final state and is not written
            batch = len(self.rows)
            self.rows.append({"batch": batch, "loss": loss, **{k: v for k, v in self.cur.items()}})
            self.cur.clear()
            if batch % 50 == 0:
                self.save()
            return loss

        mem.reset_state, mem.write, trainer.iter, mem.forward = reset_state, traced_write, traced_iter, traced_read

    def _record(self, x, mem: TitansMemory, lr) -> None:
        m = mem.m_retain_proj(x).squeeze(-1)        # [rows, tokens]
        s = mem.s_retain_proj(x).squeeze(-1)
        lr = lr.reshape(lr.shape[0], -1)
        if self.write_index == 0:                   # group rows by their chunk-0 input: one group per cue on c50
            _, self.cue = torch.unique(x.flatten(1).round(decimals=4), dim=0, return_inverse=True)
        for name, g in (("m", m), ("s", s), ("lr", lr)):
            self.cur[name].append(g.mean().item())
        batch = len(self.rows)
        if batch % self.every == 0:
            snap = self.snapshots.setdefault(batch, {"groups": int(self.cue.max()) + 1, "writes": []})
            snap["writes"].append({name: [g[self.cue == c].mean(0).tolist() for c in range(snap["groups"])]
                                   for name, g in (("m", m), ("s", s), ("lr", lr))})

    def _record_state(self, kept, after) -> None:
        # sep: distance between the two cues' memories, relative to the memory's size. Uniform decay leaves it
        # unchanged (the read is RMS-normalised); new shared content written on top lowers it.
        # new: size of this write (memory after minus what the decay kept, i.e. the momentum added) relative to the memory
        rms = after.pow(2).mean().sqrt()
        groups = [after[self.cue == c].mean(0) for c in range(int(self.cue.max()) + 1)]
        sep = (groups[0] - groups[1]).pow(2).mean().sqrt() / rms if len(groups) == 2 else torch.tensor(float("nan"))
        self.cur["sep"].append(sep.item())
        self.cur["new"].append(((after - kept).pow(2).sum(1).sqrt() / after.pow(2).sum(1).sqrt()).mean().item())

    def _set_cue(self, x, k, v) -> None:
        groups = int(self.cue.max()) + 1
        if groups != 2:
            return
        xs = torch.stack([x[self.cue == c].mean(0) for c in range(2)])         # [2, tokens, d]
        token = int((xs[0] - xs[1]).norm(dim=-1).argmax())                     # the token that differs most: the cue's state
        keys = torch.stack([k[self.cue == c, token].mean(0) for c in range(2)])
        values = torch.stack([v[self.cue == c, token].mean(0) for c in range(2)])
        self.cue_kv = keys, values
        self.cur["cue_token"] = token

    def _flush_reads(self, mem: TitansMemory) -> None:
        if not self.queries:
            return
        if self.cue_kv is not None:
            with torch.no_grad():
                self._record_recall(mem, torch.cat(self.queries, dim=1))
        self.queries = []
        self.chunk += 1

    def _record_recall(self, mem: TitansMemory, q) -> None:
        state, (keys, values) = mem.memory_state, self.cue_kv
        raw = vmap(lambda params, query: mem.read_state(params, query, out_norm=False))
        by_cue = lambda t: torch.stack([t[self.cue == c].mean(0) for c in range(2)])
        dv = values[0] - values[1]
        cos = lambda a, b: F.cosine_similarity(a, b, dim=-1)

        if self.chunk == 0:     # W_0: the memories are identical, so storage is undefined
            store = dict(store_diff=float("nan"), store_own=float("nan"), store_err=float("nan"))
        else:
            out = by_cue(raw(state, keys.expand(len(self.cue), -1, -1)))       # [memory cue, key cue, d]
            store = dict(store_diff=cos(out[0] - out[1], dv).mean().item(),
                         store_own=((cos(out[0, 0], values[0]) - cos(out[1, 0], values[0])
                                     + cos(out[1, 1], values[1]) - cos(out[0, 1], values[1])) / 2).item(),
                         store_err=(((out[0, 0] - values[0]) ** 2).mean() + ((out[1, 1] - values[1]) ** 2).mean()).item() / 2)
        r = raw(state, q)                                                       # [rows, tokens, d]
        read_diff = cos(r[self.cue == 0].mean(0) - r[self.cue == 1].mean(0), dv)           # [tokens]
        rn = mem.out_norm(r)
        read_sep = (by_cue(rn)[0] - by_cue(rn)[1]).pow(2).mean(-1).sqrt() / rn.pow(2).mean((0, 2)).sqrt()
        for name, value in {**store, "read_diff": read_diff.mean().item(), "read_sep": read_sep.mean().item()}.items():
            self.cur[name].append(value)
        batch = len(self.rows)
        if batch % self.every == 0:
            self.snapshots.setdefault(batch, {"groups": 2, "writes": []}).setdefault("chunks", []).append(
                {"store_diff": store["store_diff"], "read_diff": read_diff.tolist(), "read_sep": read_sep.tolist()})

    def save(self) -> None:
        os.makedirs(os.path.dirname(self.out), exist_ok=True)
        with open(self.out, "w") as f:
            json.dump({"rows": self.rows, "snapshots": self.snapshots}, f)


def show(path: str, every: int = 250) -> None:
    import pandas as pd     # not a project dependency: uv run --with pandas ... --show
    data = json.load(open(path))
    pd.set_option("display.width", 250)
    rows = data["rows"]
    for name in ("m", "s", "lr", "sep", "new", "store_diff", "store_own", "store_err", "read_diff", "read_sep"):
        if name not in rows[0]:
            continue
        df = pd.DataFrame([r[name] for r in rows])
        df.columns = [f"{'w' if name in ('m', 's', 'lr', 'sep', 'new') else 'c'}{i}" for i in df.columns]
        df["loss"] = [r["loss"] for r in rows]
        if name == "m":     # how much of chunk 0's memory survives to the last write: product of the later m's
            df["survive"] = df[[c for c in df.columns if c.startswith("w") and c != "w0"]].prod(axis=1)
        print(f"=== {name}: mean over rows, by write index (rolling {every})")
        print(df.rolling(every, min_periods=1).mean().iloc[every - 1::every].to_string(float_format=lambda x: f"{x:.3g}"))


def heatmap(paths: list[str], batch: int, out: str) -> None:
    """Per-token gates within an episode at one snapshot batch, one panel per trace."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    blues = LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
    fig, axes = plt.subplots(len(paths), 1, figsize=(11, 1.35 * len(paths) + 1.0), squeeze=False,
                             sharex=True, gridspec_kw={"hspace": 0.45})
    for ax, path in zip(axes[:, 0], paths):
        data = json.load(open(path))
        writes = data["snapshots"][str(batch)]["writes"]
        per_token = lambda name, cue: [t for w in writes for t in w[name][cue]]
        grid = [per_token("m", 0), per_token("m", 1),
                [(a + b) / 2 for a, b in zip(per_token("s", 0), per_token("s", 1))],
                [(a + b) / 2 for a, b in zip(per_token("lr", 0), per_token("lr", 1))]]
        image = ax.imshow(grid, aspect="auto", cmap=blues, vmin=0, vmax=1, interpolation="nearest")
        tokens = len(writes[0]["m"][0])
        for i in range(1, len(writes)):
            ax.axvline(i * tokens - 0.5, color="white", lw=2)
        ax.set_yticks(range(4), ["m, cue A", "m, cue B", "s", "lr"], fontsize=8)
        ax.set_xticks([(i + 0.5) * tokens - 0.5 for i in range(len(writes))],
                      ["0 cue"] + [str(i) for i in range(1, len(writes))], fontsize=8)
        rows = data["rows"]
        end = sum(r["loss"] for r in rows[-100:]) / 100
        ax.set_title(f"{os.path.basename(path)[:-5]}  ({'held' if end < 0.006 else 'not held'}, final loss {end:.4f})",
                     fontsize=9, loc="left")
        ax.tick_params(length=0, labelbottom=ax is axes[-1, 0])
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[-1, 0].set_xlabel("written chunk within the episode (15 tokens each, 3 per step; "
                           "the junction is in chunk 10, which is read but not written)", fontsize=9)
    fig.suptitle(f"Titans memory gates per token within a c50 episode, at training batch {batch}", fontsize=11, x=0.01, ha="left")
    bar = fig.colorbar(image, ax=axes[:, 0], fraction=0.02, pad=0.01)
    bar.set_label("gate value", fontsize=9)
    fig.text(0.01, 0.005, "m: memory retention, s: momentum retention (cue-averaged), lr: write step size (cue-averaged). "
             "The memory applies each gate's mean over the chunk.", fontsize=8, color="#555555")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved {out}")


def recall_heatmap(paths: list[str], batch: int, out: str) -> None:
    """Cue storage (per chunk) and retrieval (per token) within an episode at one snapshot batch, one panel per trace."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, LogNorm
    diverging = LinearSegmentedColormap.from_list("green_white_blue", ["#008a17", "#ffffff", "#1b64be"])
    diverging.set_bad("#bdbdbd")
    violets = LinearSegmentedColormap.from_list("violets", ["#f3eefc", "#b79ce8", "#7a4fcf", "#4b1f8f"])
    sep_norm = LogNorm(vmin=0.01, vmax=2)     # read_sep spans 0.01 (no_sg's tiny cue) to about 2: log scale, clipped
    height = 1.2 * len(paths) + 1.2
    fig, axes = plt.subplots(len(paths), 1, figsize=(11, height), squeeze=False, sharex=True,
                             gridspec_kw={"hspace": 0.6, "top": 1 - 0.6 / height, "bottom": 0.95 / height, "right": 0.86})
    for ax, path in zip(axes[:, 0], paths):
        data = json.load(open(path))
        chunks = data["snapshots"][str(batch)]["chunks"]
        sizes = [len(c["read_diff"]) for c in chunks]
        grid = [[c["store_diff"] for c, n in zip(chunks, sizes) for _ in range(n)],
                [x for c in chunks for x in c["read_diff"]]]
        width = len(grid[1])
        image = ax.imshow(grid, aspect="auto", cmap=diverging, vmin=-1, vmax=1, interpolation="nearest",
                          extent=(-0.5, width - 0.5, 1.5, -0.5))
        sep = [min(max(x, 0.01), 2) for c in chunks for x in c["read_sep"]]
        size_image = ax.imshow([sep], aspect="auto", cmap=violets, norm=sep_norm, interpolation="nearest",
                               extent=(-0.5, width - 0.5, 2.5, 1.5))
        ax.set_ylim(2.5, -0.5)
        edges = [sum(sizes[:i]) for i in range(len(sizes) + 1)]
        for e in edges[1:-1]:
            ax.axvline(e - 0.5, color="#6b6b6b", lw=0.8)
        ax.set_yticks(range(3), ["stored at cue key", "read at model's queries", "read_sep (size)"], fontsize=8)
        ax.set_xticks([(a + b) / 2 - 0.5 for a, b in zip(edges, edges[1:])],
                      ["0 cue"] + [str(i) for i in range(1, len(chunks) - 1)] + [f"{len(chunks) - 1} junction"], fontsize=8)
        end = sum(r["loss"] for r in data["rows"][-100:]) / 100
        ax.set_title(f"{os.path.basename(path)[:-5]}  ({'held' if end < 0.006 else 'not held'}, final loss {end:.4f})",
                     fontsize=9, loc="left")
        ax.tick_params(length=0, labelbottom=ax is axes[-1, 0])
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[-1, 0].set_xlabel("chunk within the episode (the memory state its reads see; 15 tokens each, 3 per step)", fontsize=9)
    fig.suptitle(f"Cue storage and retrieval in the Titans memory, c50, training batch {batch}", fontsize=11, x=0.01, ha="left", y=1 - 0.15 / height)
    bar = fig.colorbar(image, cax=fig.add_axes((0.875, 0.55, 0.012, 0.3)))
    bar.set_label("cos with v_A - v_B (rows 1-2)", fontsize=9)
    size_bar = fig.colorbar(size_image, cax=fig.add_axes((0.875, 0.15, 0.012, 0.3)), extend="both")
    size_bar.set_label("read_sep (row 3, log scale)", fontsize=9)
    fig.text(0.01, 0.12 / height, "stored: cos(M_A(k) - M_B(k), v_A - v_B) at the cue token's key (grey: W_0, nothing stored yet). "
             "read: cos(M_A(q_A) - M_B(q_B), v_A - v_B) at each token's query.\n"
             "read_sep: size of the cue difference in the out_norm-ed read, in any direction. The junction's action token "
             "(its last) differs by cue in its input, so its read_sep is not memory alone.", fontsize=8, color="#555555", va="bottom")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm", default="no_sg", choices=list(c50.ARMS))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batches", type=int, default=5000)
    parser.add_argument("--every", type=int, default=250, help="batches between per-token, per-cue snapshots")
    parser.add_argument("--show", help="print a saved trace instead of running")
    parser.add_argument("--heatmap", nargs="+", help="plot per-token gates of saved traces at --at instead of running")
    parser.add_argument("--kind", choices=["gates", "recall"], default="gates", help="what --heatmap plots")
    parser.add_argument("--at", type=int, default=4750, help="snapshot batch for --heatmap")
    parser.add_argument("--out", default="results/retention_trace/gates.png")
    args = parser.parse_args()
    if args.show:
        return show(args.show)
    if args.heatmap:
        return (heatmap if args.kind == "gates" else recall_heatmap)(args.heatmap, args.at, args.out)

    config = c50.make_config(c50.index_of(args.arm, args.seed))
    config.trainer = dataclasses.replace(config.trainer, batches=args.batches, do_wandb=False)
    out = f"results/retention_trace/{config.trainer.run_name}.json"

    get_trainer = type(config.trainer).get_trainer
    traces = []

    def get_trainer_with_trace(self, *a, **k):
        trainer = get_trainer(self, *a, **k)
        traces.append(RetentionTrace(trainer, out, args.every))
        return trainer

    type(config.trainer).get_trainer = get_trainer_with_trace
    try:
        train(config)
    finally:
        if traces:
            traces[0].save()
            print(f"Saved {len(traces[0].rows)} batches to {out}")


if __name__ == "__main__":
    main()
