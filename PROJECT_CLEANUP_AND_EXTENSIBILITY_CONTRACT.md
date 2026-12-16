# Project Cleanup and Extensibility Contract

## Status and scope

This document is an audit and implementation contract for the Episodic-Memory-in-RL
repository. It describes the behavior that cleanup work must preserve and the
interfaces that future work, including synthetic gradients, must use. It does not
authorize or specify an implementation change by itself.

The repository has pre-existing modified and untracked files. An implementation pass
must start from and preserve those edits. The named worktree changes include
`configs/TrainConfig.py`, `datahandling/datasets/EpisodeDataset.py`,
`experiments/tmaze.py`, `models/TBD/TBD_Block.py`, `train.py`,
`trainers/BaseTrainer.py`, `reproducibility.py`, `pyproject.toml`, and `uv.lock`.

> **Update, 2026-12-16.** The training refactor replaced the trainer, state, data and synthetic-gradient sections of this
> document (1.3 to 1.6, 2, 3 and 4.3) with [`docs/training_contracts.md`](docs/training_contracts.md), which is authoritative.
> What remains here covers entry points, configuration, batch dispatch and general cleanup.

## 1. Current behavior

### 1.1 Experiment entry points

The supported batch entry point is:

1. `dispatch_runs.py` parses an experiment module and seed count.
2. Without `--no-slurm`, it submits `run_experiment.sh` as a Slurm array.
3. The array script activates the configured environment and runs
   `python3 run_experiment.py "$1"`.
4. `run_experiment.py` imports the named experiment module and calls `run(index)`.
5. The seed index comes from `--index` when supplied, otherwise
   `SLURM_ARRAY_TASK_ID`.

There is no file named `run_experimenty.py` in the repository. This is treated as
a typo in the request unless one is created explicitly. `run_experiment.py` is the
Python entry point and `run_experiment.sh` is the Slurm wrapper.

The no-Slurm branch of `dispatch_runs.py` is currently broken: it imports
`run_experiment` as a function, but `run_experiment.py` currently only exposes a
module guard and a CLI `run` call.

### 1.2 Configuration and construction

Dataclasses in `configs/` and model-specific config modules are used as factories.

- `RunConfig` aggregates model, environment, dataset, and training configuration.
- `ModelConfig.get_model()` constructs a complete model.
- Layout registration in `models/DTi/Config.py` dynamically assembles blocks.
- `DTi/layouts.py` selects ordinary Transformer blocks or Titans-style memory blocks.
- `train.py` seeds work, constructs the model, optionally compiles it, and starts the
  trainer.
- `Trainer.train()` owns the run: data, evaluation environment, WandB, checkpoints and the batch loop.
  `Trainer.train_step()` owns one update.

### 1.3 Training, state and synthetic gradients

See [`docs/training_contracts.md`](docs/training_contracts.md).

## 4. Batch and supercomputer contract

The batch system must have stable and independently callable interfaces.

### 4.1 Required CLI

Add a Python API:

```python
run_experiment(experiment: str, index: int) -> None
```

and preserve the CLI:

```bash
python3 run_experiment.py EXPERIMENT_MODULE [--index INDEX]
```

The CLI must resolve an index in this order:

1. `--index`, if present.
2. `SLURM_ARRAY_TASK_ID`, if present.
3. A clear error if neither is available.

The no-Slurm dispatcher must call the Python API directly and must not require
`SLURM_ARRAY_TASK_ID`.

`run_experiment.sh` must:

- verify required environment variables and arguments,
- create `logs/` before Slurm opens output/error files,
- pass both the experiment module and array index explicitly,
- fail with a non-zero exit code on experiment failure,
- avoid silently succeeding after a missing module or missing seed.

The script may remain institution-specific, but the settings should be overridable
through environment variables or CLI arguments instead of hard-coded credential,
partition, GPU, memory, or module assumptions when practical.

### 4.2 Seed and reproducibility

Each array element must receive a unique, explicit seed derived from `index`.
The seed must be written to checkpoint and WandB metadata. Resume and multi-worker
reproducibility must use the same seed policy.

### 4.3 Checkpoints

See [`docs/training_contracts.md`](docs/training_contracts.md), Section 5.

## 5. Coding smells and cleanup priorities

### P0: correctness and reproducibility

1. Fix `dispatch_runs.py` importing a nonexistent `run_experiment` function.
2. ~~Correct `envionment` to `environment` in `RunConfig` and `train.py`.~~ Done.
3. ~~Make runtime state explicit.~~ Done differently: modules own their state, behind the `Stateful` contract.
4. Replace ambiguous bare asserts as runtime validation in public APIs where invalid
   state is possible. Assertions should not be the only cache/state initialization
   contract.
5. Add tests for:
   - no-Slurm dispatch,
   - Slurm index fallback,
   - missing index/module errors,
   - reset/partial reset/get/set/detach state,
   - cache reset/wipe/enable,
   - chunk and episode boundaries,
   - synthetic loss shape and no-synthetic baseline.

### P1: design and separation

1. ~~Split the training lifecycle from the batch algorithm.~~ Done: `Trainer.train` and `Trainer.train_step`.
2. ~~Introduce a small training-loop protocol.~~ Done: `WindowBatch` and `TrainingExtension`.
3. ~~Separate the primary objective, the synthetic-gradient objective and the BPTT boundary policy.~~ Done.
4. Replace layout `inspect.signature` reflection with explicit layout dataclasses or
   typed layout registration. The current signature matching is convenient but fragile
   and produces opaque missing-field errors.
5. The public name for memory update frequency is now `memory_update_interval`: it
   is the number of residual-stream tokens processed between fast-memory writes.
   `mini_batch_size` remains as a backward-compatible constructor/config name for
   existing call sites, but it does not mean a training batch size.
6. Remove or replace wildcardish mutable defaults:
   - `mem_module` is a factory object used as a default argument.
   - mutable runtime objects are represented as optional fields initialized outside
     constructors and validated later.

### P1: state and cache correctness

Done. See [`docs/training_contracts.md`](docs/training_contracts.md), Section 2.

### P2: API and maintainability

1. Add module and public API docstrings for training contracts.
2. Avoid comments that describe uncertainty as implementation decisions, including
   "worth further investigation" or "I am not sure" in block constructors.
3. ~~`SG_Block`~~ is gone. Replace duplicate `MAL_Block` and `TBD_Block` structure with shared read/write/cache
   machinery and an optional objective/predictor component.
4. Remove unused imports and variables as cleanup proceeds.
5. Pin and document the package-manager workflow used to create `uv.lock`.
6. Add a repository test suite and a minimal CPU-smoke test so CUDA-only code does
   not prevent baseline validation.

## 6. Acceptance criteria

Cleanup is complete when:

- Existing DT, Titans/MAL, TBD, episode, and subsequence behavior is covered by tests.
- Batch dispatch works with and without Slurm and reports invalid arguments clearly.
- State and cache lifecycle APIs are explicit and serializable.
- Synthetic gradients can be enabled or disabled without editing block internals.
- Synthetic-gradient training supports a configurable horizon and at least two
  unrolled steps.
- Predictor targets and outputs have validated, versioned shapes.
- Primary loss, synthetic loss, clipping, and optimizer updates are independently
  visible in logs and metrics.
- A checkpoint can restore model, optimizers, runtime state, and synthetic predictor
  state.
- The project can run a CPU smoke test in an environment without a GPU.
- No production behavior depends on module traversal alone for required state.

## 7. Recommended implementation order

Steps 1 to 7 are done. Step 8 was dropped: the traversal-based state API stays.

1. Add tests and repair the batch entry point and configuration typo.
2. Extract immutable forward/training batch data and explicit runtime-state context.
3. Preserve existing `Stateful`/`Cacheful` implementations behind adapters.
4. Extract the optimization step and loss decomposition from trainer subclasses.
5. Add synthetic-gradient interfaces as opt-in components with a disabled baseline.
6. Implement the Titans predictor and TD-style future-gradient target.
7. Add checkpoints and Slurm metadata for the new stateful components.
8. Remove traversal-based state APIs only after all call sites have migrated.
