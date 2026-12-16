# Training contracts

How the parts of a training run fit together, and what each may assume about the others. Read this before changing the trainer, a dataset, a memory module or the synthetic gradients. The tests named here check each contract.

**The idea:** a batch is one window from each of B episodes, and the trainer makes one update per batch. The model's memory is carried from batch to batch, and gradients are cut between batches. How long windows are, and where they come from, is the dataset config's decision alone.

## 1. The batch

`datahandling/WindowBatch.py`. Tensors are `[B, L, ...]`: states, actions, returns-to-go, timesteps and a padding mask. Two flags per row, `[B]`:

- `starts`: the row's episode begins in this window, so its memory must be reset first.
- `ends`: the row's episode finishes in this window, so no later loss depends on its memory.

Rules:
- Row `b` of the next batch continues the same episode, unless it `starts` there. If a row `ends`, it `starts` in the next batch.
- Padding is only at the end of a window, and only in an episode's last window.
- A row with nothing to play is an empty episode: it starts and ends, and its mask is 0.

The flags can't be worked out from the mask: an episode may finish exactly at the end of a window.

`DatasetConfig.get_batches` returns an endless iterator of these:

| Config | A row of a batch is | Training is |
|---|---|---|
| `EpisodeStreamConfig(window_chunks=k)` | the next k chunks of the row's episode | truncated BPTT |
| `EpisodeDatasetConfig` | a whole episode (starts and ends) | full BPTT |
| `SubsequenceDatasetConfig` | a random window (starts and ends) | for models without memory |

**Streams** (`datahandling/datasets/WindowStream.py`):
- Rows are spread evenly over the episode by starting them one after the other, so the first few batches have idle rows. With equal-length episodes, choose a `batch_size` divisible by the number of windows per episode: every batch then has the same number of rows at each position.
- Episodes are drawn uniformly. Long ones already give more windows.
- Windows are cut in the main process. DataLoader workers only supply episodes: consecutive batches come from different workers, so streams inside them would mix up episodes.

*Tests: `tests/test_data.py`.*

## 2. The model

`models/BaseModel.py`.

- `forward(r, s, a, t)` takes **at most one chunk** (`context_len` steps). Sampling relies on this, one token group at a time.
- `unroll(r, s, a, t)` takes a window of any length that starts on a chunk boundary, and calls `forward` per chunk. Training uses only this. Chunking lives in the model because the chunk length and the memory's write timing are part of the architecture.
- Training on whole chunks and sampling with caches must give the same predictions, and no prediction may depend on its own or later actions.

*Tests: `tests/test_token_contract.py`.*

**Two kinds of mutable state, never mixed:**

| | `Stateful` | `Cacheful` |
|---|---|---|
| What | the memory carried between chunks and batches | intra-chunk buffers that speed up sampling |
| Used in | training and sampling | sampling only |
| Gradients | flow within a window | none |

`Stateful` modules rebind their state and never modify it in place. They implement `reset_state`, `reset_state_where(mask)`, `get_state`, `set_state` and `detach_state`.

**The learnt initial state (W_0).** A reset state stays attached to its parameters, and that is the only way W_0 trains. So nothing may detach between a reset and the next forward pass. `reset_state_where` gives gradient to W_0 only from the rows it resets.

Wrap anything that plays other episodes in the middle of training, such as evaluation, in `model.preserved_state()`.

*Tests: `tests/test_state.py`.*

## 3. The training step

`Trainer.train_step`, in order:

1. `extension.begin_window`. The carried states are detached.
2. Reset the starting rows.
3. `model.unroll`, then the loss.
4. `extension.auxiliary_loss`, added to the loss.
5. One backward.
6. `extension.after_backward`. It must leave no gradient on the model's parameters.
7. Clip, one optimiser step.
8. Detach all states: the only detach.

**The loss is a sum over steps divided by B x L**, not a mean over unpadded steps. A step then weighs the same however much padding its batch has. Synthetic gradients need this, because the gradient injected in one batch stands in for a loss computed in the next. The logged `train/loss` is still the mean per unpadded step.

Extensions (`trainers/TrainingExtension.py`) are optional, and the trainer doesn't know what they do.

*Tests: `tests/test_trainer.py`, and `tests/test_parity.py` against the pre-refactor trainer.*

## 4. Synthetic gradients

`trainers/synthetic_gradients/`. One `CutManager` per tracked memory, all trained by `SyntheticGradientExtension`.

For one row, let `S_i` be the state entering window i, `L_i` that window's loss and `P` the predictor. `P(S_i)` estimates the gradient of all loss from window i onwards with respect to `S_i`. Its target is

```
dL_i/dS_i + (dS_{i+1}/dS_i)^T P(S_{i+1})        (second term 0 if the episode ends in window i)
```

In the batch that plays window i:

1. `begin_window`: `S_i` becomes a leaf.
2. `auxiliary_loss`: add `<S_{i+1}, P(S_{i+1})>` for rows that don't end. Remember the predictor's inputs as the next `Cut`.
3. The backward leaves exactly the target above in `S_i.grad`.
4. `after_backward`: train `P(S_i)` on it, with the inputs remembered one batch earlier.

Rules:
- Only rows that crossed the cut count: for injection, training, batch means, `g_scale`, `rho` and metrics.
- Chunk positions are per row. `g_scale` and `rho` are indexed by them.
- The context is the tokens of the last chunk before the cut, however long the window is.

A memory takes part by implementing `SG_Trackable`. Its `sg_state()` must return the very tensors it will use next.

*Tests: `tests/test_synthetic_gradients.py`, `tests/test_sg_predictors.py`, `tests/test_parity.py`.*

## 5. Checkpoints and reproducibility

- A checkpoint holds the model, both optimisers, the predictors with `g_scale` and `rho`, the random streams and the configs.
- It does **not** hold the carried memory or the place in the data. A resumed run starts fresh episodes from a new, deterministic seed, so it doesn't repeat an uninterrupted run exactly.
- Checkpoints from before the refactor are rejected. They resume on git tag `pre-training-refactor`.
- The same seed and config reproduce a run exactly when launched as its own process. On the GPU, a second run inside the same process can differ by rounding.

## 6. Measuring during a run

Training batches no longer hold whole episodes. A diagnostic that follows episodes must play its own, with `experiments/probing.py`: `held_out_episodes` gives fixed data, and `PauseAt` runs a measurement and leaves the run as it was.

*Tests: `tests/test_probing.py`.*

## 7. Known gaps

- **`DecisionTransformer.sample` crashes** (the TO-DO in `_embed_and_stack`), so a plain DT can't be evaluated and `Trainer.train` fails at its first evaluation.
- **TBD's auxiliary losses** cover only the last chunk of a window and ignore the padding mask.
- **`EpisodeDatasetConfig` draws episodes in proportion to their length** and also gives every step equal weight, so long episodes count twice. Kept so that full-BPTT runs match older ones. It makes no difference when all episodes have the same length.
