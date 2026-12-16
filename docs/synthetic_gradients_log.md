# Synthetic Gradients for Titans Memory — Research Log

A running record of the synthetic-gradient (SG) work: what we're trying to do, how the system works now, what went wrong, how it was diagnosed and what fixed it.

**How to use this file**
- **Section 2, "Current design"**, describes the system *as it is now*. Edit it in place whenever the design changes.
- **Section 3, "Log"**, is append-only. Add a new dated entry at the bottom for each work session. Don't rewrite old entries; correct them in a later entry.
- **Section 5, "Open issues"**, is the to-do and future-work list. Strike items through and point to the log entry that resolved them.
- When starting a new session with Claude, point it at this file first.

---

## 1. Goal

Long-term dependencies in RL need credit assignment over long horizons. Full backpropagation through time (BPTT) over a whole episode is expensive and doesn't scale to long episodes. We train a **Decision Transformer with a Titans neural memory** (DTi), and **truncate backpropagation** into windows. To propagate credit across the cut, we use **synthetic gradients (DNI, Jaderberg et al. 2017)**: a learned predictor estimates the gradient of the future loss with respect to the memory state carried across the boundary.

The test bed is a T-maze (XMaze env). A cue at the start of the episode decides the correct turn at the junction at the end. The cue and the decision fall in *different* truncation windows, so the task can only be solved if the SG carries credit across the cut.

Research question: can SGs on a fast-weight / test-time-training memory replace long BPTT for long-horizon dependencies in RL, and what is needed to make that stable?

---

## 2. Current design (living section — keep up to date)

*Last updated: 2026-12-16, after the training refactor (one window per batch). Entries before that date describe the old trainer: their code is on git tag `pre-training-refactor`. The contracts between trainer, data and model are in [`training_contracts.md`](training_contracts.md).*

### 2.1 Task and model

| Item | Value | Where |
|---|---|---|
| Env | XMaze / T-maze, corridor 11–12, 1–2 instructions of 2 possible, `onehot_repeat` encoding | `experiments/tmaze.py` |
| Episode length | 12 timesteps (all episodes; 3 tokens each: R, s, a). The harder testbed, `experiments/xmaze_c50_stream.py`, has 51 | `EpisodeDataset` |
| Model | DTi, 3 layers, `embed_dim=32`, 1 head, `context_len=5` timesteps (15 tokens), `titan_layers=[1]`, 1 persistent token | `DTi_Config`, layout `sg_blocks` |
| Memory block | `MAL_Block`: read (before attention) → attention → write (after attention, once per chunk) | `models/DTi/MAL_Block.py` |
| Memory | `TitansMemory` wrapping a 2-layer MLP 32→128→32 (GELU); P = 8352 params | `models/modules/TTT/TitansMemory.py`, `MemoryFactory.titans_mlp` |
| Outer optimiser | AdamW, lr 1e-4, grad clip 1, batch 64, 6000 batches (one window per row each) | `TrainConfig` |
| Run | `uv run run_experiment.py experiments.tmaze --index <seed>` | |

### 2.2 Where the cut is

- The 12-step episode is split into chunks of `context_len=5` timesteps: [0–4], [5–9], [10–11].
- `EpisodeStreamConfig(window_chunks=2)` cuts it into **windows** of 2 chunks: W0 = chunks 0–1, W1 = chunk 2. There is **one cut**, between timesteps 9 and 10.
- **Each batch holds one window per row and makes one update.** The rows are spread evenly over the episode, and each carries its memory to the next batch. So one batch trains W0 for some rows and W1 for others.
- `Trainer.train_step`: reset the rows that start an episode → forward the window → loss → backward → optimiser step → `detach_states()`.
- The detach comes after the step and the reset after the detach, so a freshly reset state stays attached to the memory MLP's parameters. That makes **W_0, the initial memory state, learnable**; it is the `memoryModule` parameters.
- The junction decision is in W1 and the cue is in W0. The only gradient path from the decision to the cue is the SG at the end of W0.
- A training loss plateau of about ln 2 / 12 ≈ 0.058 means a coin-flip at the junction. The "breakthrough" is when the loss drops below this.
- **However, this config does not need the SG** (2026-12-04 Phase 1 entry). With `injection_scale=0`, 10/10 seeds still break through. The untrained-for-the-cue writes in W0 keep enough of the cue for W1 to learn to decode it. Credit across the cut is never required, so solve rate and breakthrough here say nothing about SG quality.

### 2.3 Synthetic-gradient mechanism

*Updated 2026-12-16 (one pending cut per memory; only states that crossed a cut are tracked).*

The code is in `trainers/synthetic_gradients/`: `SyntheticGradientExtension` (the hooks and the predictors' optimiser), `CutManager` (one per tracked memory: injection, targets, `g_scale`, ρ, metrics) and `Predictors`. The tracked module implements `SG_Trackable` (`sg_track=True` via `titans_mlp(..., sg_track=True)`). The probe predictor also needs it to be a `MemoryModule` and a `ProbeableMemory`.

- **State:** a dict of named `[b, …]` tensors (`SG_Trackable.sg_state()`). For Titans it is `memory.<param>` (the weights) and `momentum.<param>`; 2P = 16 704 values per sample. `sg_shapes()` gives the per-sample shapes.
- **Configuration:** `TrainConfig.synthetic_grads: Optional[SyntheticGradientConfig]`, where None means off.
  - `predictor` is `"full"` or `"probe"`.
  - The probe predictor only: `n_probes` (16), `probe_d_model`, `probe_layers`, `probe_context` (cross-attention to the context), `probe_memory_conditioning` and `probe_out_norm` (read with the output norm, default True).
  - The full predictor only: `full_centre_input`.
  - `predictor_lr` (1e-3) and `predictor_steps` (1): the predictor's optimiser.
  - `injection_scale` (1.0) multiplies the surrogate in the *model's* loss. **It is also the bootstrapping discount:** credit k cuts ahead is weighted by `injection_scale`^k.
  - `inject_balanced`: scale the shared part of ĝ by ρ (2026-12-10).
  - **Removed on 2026-12-16:** `train_rows` (now always cut rows only), `inject_centred`, `inject_orthogonal`, `injection_warmup`, `injection_ramp`, `bootstrap_discount`, `gate_grads` and `output_clamp`.
- **Predictor contract (`SG_Predictor`):** `forward(state, context)` → ĝ per state tensor, bounded at about 5, in `g_scale` units. The probe predictor bounds each sample's RMS (the old `output_clamp="norm"`), the full predictor each element (`"element"`): the better choice for each on c50 d1 (2026-12-15). No predictor normalises the state per sample; see the 2026-12-02 entry for why.
- **`FullStatePredictor` (`"full"`):** flattens the state and applies an MLP 2P → 32 → GELU → 2P. The last layer is zero-initialised, so ĝ = 0 at the start. About 1.09M parameters. It ignores the context.
- **`ProbePredictor` (`"probe"`):** ĝ = ∇_h Σ_i ⟨M_h(p_i), u_i⟩. See [`sg_scalable_predictor_plan.md`](sg_scalable_predictor_plan.md).
  - **Probe tokens:** z_i are learnt. With `probe_context`, they pass through a pre-norm decoder layer: self-attention, then cross-attention to the context tokens plus a learnt null token (W_0 has no context), then an FFN.
  - **Probe queries:** p_i = `probe_proj(z_i)`, with no bias. Without context the probes are shared across samples.
  - **Reads:** r_i = `TitansMemory.read_state(h, p_i, detach_norms=True)`. This is the same function the real read uses, with detached norm gains. With `probe_out_norm` (the default), the read's output norm makes ĝ orthogonal to growing the memory's output layer, so the surrogate can't reward that.
  - **Cotangents:** `trunk(z + read_in(r))`, then zero-initialised heads give u (memory) and u_mom (momentum).
  - **The grad operation:** `probe_gradients`. It runs `torch.func.vjp` of the read with respect to the memory weights, then applies the pullback to u and to u_mom, all under `vmap`. Both use the memory-state Jacobian.
  - Its parameter count doesn't depend on P: about 16k for d = 32 without context, against 1.09M for full; about 27k for d = 128, against 17.1M.
  - Per training step it is slower at this size (about 190 GPU kernels against 23). At larger sizes both predictors cost O(rows × P), because ĝ and its loss are P-sized; see the 2026-12-08 entry.
- **Using the SG:** for every row whose episode goes on after the window, the loss gets an added surrogate `injection_scale * g_scale[pos] * <h, ĝ(h.detach(), ctx)>`. Here h is the state leaving the window, which starts chunk `pos` of that row's episode, and ctx is the tokens written by the last chunk. Backprop of this injects ĝ as dL_future/dh.
- **Targets and context:** the state leaving a window is detached and enters the next one, one batch later, as a leaf. Its `.grad` after that batch's backward is the target. The predictor is trained on the very inputs it injected from: the manager keeps them as the pending `Cut`, with each row's position and whether it crossed the cut.
- **Target scaling: per chunk position.** `g_scale` is a vector over chunk positions, with `ceil(max_ep_len / context_len) + 1` entries. Gradients near the decision are orders of magnitude larger than far from it, so a single scale put the important boundary targets far outside the ±5 clamp (2026-12-08 entry).
  - Each position's EMA (decay 0.99, spike cap `min(rms, 2*g_scale)`) steps **once per batch**. A batch is now one window per row, so per episode played it steps several times more often than before 2026-12-16.
  - A position is initialised from its first targets. Everything avoids GPU syncs.
- **Loss:** **MSE** over all state elements, not Huber. The SG must estimate the *conditional mean* gradient, and Huber pulls towards the median.
- **Optimiser:** a separate AdamW over the predictor parameters only: default lr 1e-3, betas (0.9, 0.99), weight decay 0, `fused=True`, grad clip 1.0. It takes `predictor_steps` steps per batch, after the model's backward and before the model's own step.
- **Checkpointing:** predictor weights, `g_scale`, ρ and the optimiser state are saved in the extension state. The pending cut is not: a resumed run starts fresh episodes.

### 2.4 Memory module (stability-critical parts)

The inner loop is one GD step per write on `ℓ(W) = gate · mean((v̂ − M_W(k̂))²)`, with momentum and retention:

```
mom ← s_ret · mom − lr_global · ∇ℓ(W)
W   ← m_ret · W + mom
```

- `m_ret`, `s_ret`: sigmoid gates computed from `x`, averaged over the chunk's tokens.
- write gate: `lr_proj(x)`, a sigmoid.
- **`lr_global = 0.5`**, set in `MemoryFactory`. It was 1.0, which is exactly the linear-memory stability boundary; see the 2026-12-03/04 entry.

Normalisation:

| Norm | Applied to | In inner loss? | Gain |
|---|---|---|---|
| `qk_norm` | queries (read) and keys (write), **shared** | yes, on k | learnable |
| `v_norm` | write targets v | yes | **parameter-free** |
| `out_norm` | memory read output, before it's added to the residual | **no**, reads only | learnable |

Reasons:
- Normalising k and v bounds the inner-loss curvature and the write strength.
- The output norm bounds what the memory can inject into the residual stream.
- The output norm is deliberately kept *out* of the inner loss; see the "scale-invariant inner loss" result in the log.

---

## 3. Log (append-only; newest at the bottom)

### 2026-12-02 (and earlier) — Initial SG instability: predictor fixes

**Problem.** 10 seeds with SG; seeds 3, 7 and 9 crashed with a non-finite loss.

**Diagnosis.**
- The predictor normalised its input per sample (`rms_norm(h)`), making ĝ(h) = ĝ(h/‖h‖) scale-invariant.
- The surrogate `<h, ĝ>` is then **linear in ‖h‖**. Whenever ĝ had a component opposed to h, the model could lower the surrogate without limit by *growing the memory state*.
- So the retention and momentum gates were driven to 1, the memory became an undamped integrator, and it diverged.
- Huber loss also biased ĝ towards the median of heavy-tailed targets.

**Fixes.**
- Removed the input normalisation from the predictor.
- Huber → MSE.
- `g_scale` EMA target normalisation, with a spike cap, and a soft tanh clamp on the output.

**Result.** 10/10 seeds stable at 2k and at 5k steps.

**Also tried and rejected at the time.** q/k normalisation in the memory gave 9/10 on top of the fix, and was worse with the old predictor. This was revisited later, when the root cause turned out to be different.

**Engineering notes.**
- SG overhead is about 20–28%. Training is CPU kernel-launch bound (GPU about 18% busy), so the cost is launch count, not FLOPs.
- An apparent 2× slowdown was a false comparison: 3-window runs against older 2-window runs.
- `fused=True` AdamW is used for the predictor.
- tqdm: `pbar.unpause()` after eval and checkpointing keeps batch/s honest, and evaluation now has its own nested progress bar.

### 2026-12-02 — W_0 was never learnt

**Bug.**
- `detach_states()` was called at the *start* of every window, including window 0, straight after `reset_states()`.
- That cut the fresh state off from `memoryModule`'s parameters, so the initial memory W_0 never received gradient. It was confirmed with `grad = None` on all four parameters.
- Separately, `SG_Trackable.__init__` never ran, because `nn.Module.__init__` doesn't call `super().__init__()`, so the `sg_track` flag was silently dropped.

**Fix.**
- Moved the detach to the end of each window.
- `SG_Trackable` became an ABC with a `sg_track` attribute that implementers set themselves.
- Removed `SG_Block`; the memory state itself is now the tracked object.

**Consequence.** Instability came back: seeds 1, 6, 7 and 8 failed.
- 1 and 7 crashed with a non-finite loss.
- 6 and 8 hit a finite state explosion and their returns collapsed.

### 2026-12-03 — Root cause: inner-loop gradient descent overshoot

**What we ruled out.** Each was tested on the failing seeds, with W_0 learnt unless stated:

| Hypothesis | Test | Result |
|---|---|---|
| W_0 itself blows up | log ‖W_0‖ | No: 7.39 → 7.66 only |
| W_0 learning is the trigger | freeze W_0 | 4/4 stable, so yes, it's the trigger |
| The SG surrogate's gradient into W_0 | remove only that part of W_0's grad (exact, via `autograd.grad` + subtract) | 4/4 still diverge |
| The true loss's gradient into W_0 | remove only that part | 4/4 still diverge |
| The predictor being trained on W_0 / bootstrapped targets | train the predictor only on window-boundary states | 3/4 still diverge |

So W_0 isn't the cause. Learning it perturbs a trajectory that is already marginal.

**Key diagnostic: the inner after/before ratio.**
- After each write, evaluate the inner loss on the *same* (k, v) and take `ratio = ℓ_after / ℓ_before`.
- ratio < 1 means the write is a descent step; ratio > 1 means it overshot.
- Around the breakthrough (step ~550–650), writes began overshooting in **almost every run, frozen W_0 included**. Frozen seed 7 survived while overshooting on 100% of writes.
- Failing runs went from ratio of about 5 to 10⁸ and above within about 100 steps.

**Mechanism.**
1. Each write is one GD step with α = `lr_global × gate`. GD on curvature λ multiplies the error by (1 − αλ) and diverges when αλ > 2, or αλ > 2(1 + β) with momentum β.
2. The outer loop drives the write gate and the retention gates towards 1, because the T-maze needs strong, persistent writes. The outer loss never directly sees αλ > 2.
3. λ is unbounded. Two positive-feedback loops follow:
   - **Through the residual:** `write` used the raw residual `x`, so k = kv_proj(x). Overshoot makes the memory larger, so reads get larger, so x gets larger, so k gets larger, so λ ∝ ‖k‖² rises, so the overshoot gets worse.
   - **Inside the memory:** for the MLP memory, λ ∝ ‖W₂‖²‖k‖² (layer 1) and ‖gelu(W₁k)‖² (layer 2). Overshoot makes W larger, which raises λ, which makes the overshoot worse.
4. Retention (`m_ret < 1`) is already inner weight decay, and it does **not** fix this. With decay m, stability needs αλ < 1 + m, which is a *tighter* limit. It is curvature-independent, so it can't cancel an error that grows with λ. Runs diverged with `m_ret` around 0.6–0.7.

### 2026-12-03/04 — Normalisation and inner learning-rate fixes

Each change was tested on the hard seeds (1, 6, 7, 8 and later 0, 4), with W_0 learnt.

| Change | Result | Notes |
|---|---|---|
| RMS-norm the write input x | 3/4 | the residual loop is cut, but ‖k‖ still grows through the `kv_proj` weights |
| + RMS-norm k | 8/10 (all seeds) | ‖k‖² pinned at d; seeds 0 and 4 still diverge through the inner-memory loop |
| + `lr_global` 0.5 | 9/10 no divergence | 2 runs near the edge |
| + `lr_global` 0.25 | **0/10 diverge** | 8/10 solved in 3k; inner ratio still 2–5 in some runs |
| User variant: norm on memory output (reads only) + k, v un-normalised | 1 and 8 fixed; 6 and 7 slower blow-up | `v` RMS grows 0.8 → 148: once the gate saturates, ‖v‖ is the remaining unbounded write-strength knob |
| **Fully scale-invariant inner loss** (norm inside ℓ, v normalised) | 0/2 learn | overshoot gone, but W drifts along its scale (0.5 → 250), true grads grow 10⁴×, and the SG surrogate (linear in h) exploits the free direction. **Don't put the output norm inside the inner loss** |
| Normalise `v` in the inner loss (parameter-free) | 4/4 solved to 3k | seeds 6 and 7 still overshoot on half their writes (ratio 10–70, creeping) |
| User variant: learnable `v` gain → seed 7 creeps at ~2k | | norm gains stay at ~1.01 until the creep, so they're **not** the cause; the creep is overshoot visible from step ~600 (ratio 9 → 112), ‖W‖ 7 → 437 |
| Seed 7: parameter-free norms | survives | still ratio 12–25, so a different trajectory, not a fix |
| Seed 7: cap `s_ret` at 0.9 | creep starting by ~2.9k | not a fix |
| Seed 7: **`lr_global` 0.5** | **only variant with descent writes** (ratio 0.55 → 0.92) | ‖W‖ flat at 6.3; the task is learnt just as fast |

**Theory behind `lr_global`.**
- For a linear memory, the inner loss `mean_j (Wk − v)_j²` has curvature λ = 2‖k‖²/d. With RMS-normalised k, ‖k‖² = d, so **λ = 2**.
- `lr_global = 1` therefore puts αλ = 2 at gate 1, *exactly* on the stability boundary.
- `lr_global = 0.5` is the one-shot jump to the optimum, αλ = 1, in the linear case.
- The MLP's extra factors (W₂, GELU') shift this, which is why 0.5 measured near the edge rather than safely inside it.
- General principle: the outer loop *will* push the gate to its maximum, so the maximum step `lr_global × 1` must be below the stability limit. Normalisation helps only because it makes that limit predictable.
- Smaller steps also help memory capacity. A full jump to fit the latest (k, v) overwrites earlier associations; partial steps let many associations build up.

**Current committed state (`2c05b0c`):** `lr_global = 0.5`; shared learnable `qk_norm`; parameter-free `v_norm` on targets; learnable `out_norm` on reads only.

**Design notes on gains.**
- A post-norm gain mostly adds *overall scale*, because relative channel weighting is already learnable through the projections before the norm.
- On the inner-loop path (k, v), scale is a write-strength / curvature knob, so it should be parameter-free, or used only with a safe `lr_global`.
- A k gain can act as a learned per-direction inner preconditioner, a possible upside.
- On the read path, a gain is useful: it sets the memory's "volume" in the residual stream, and has no stability cost.
- Sharing one norm for q and k is correct, because reads should see inputs scaled the same way as writes.

### 2026-12-04 — Design: a scalable predictor via memory probes (no code yet)

**Question.** How can the predictor scale to large memories while still "seeing" the state, the way a critic sees it?

**Considered: write-interface SGs.** Predict dL/dk_t, dv_t, dlr_t, dm_ret, ds_ret per write, with a token-aligned transformer. **Rejected.**
- The decisive reason: the write function h_out = F(h_in; k, v, lr, m, s) gets gradients for every argument except h_in. Under the product rule the gate's share is the scalar ⟨h_in, g⟩, while the P-vector m·g belongs to h_in.
- So with more than one cut, the retention path (a cue that survives a window and is read later) gets no credit, and the bootstrap chain breaks.
- Also: targets need the window's write Jacobian (two-window BPTT on the memory path), and W_0 loses credit across the cut.
- The single-cut T-maze would not reveal any of this.

**Clarified.** The writes before a cut never need targets of their own. The target lives on the boundary state, which becomes a leaf at the start of the next window. The write's error is Jᵀ(ĝ − g_true), with J exact.

**Decision.** Keep the SG on the state, with structure ĝ_h = ∇_h Σ_i⟨M_h(p_i), u_i⟩.
- The predictor outputs probes p_i and cotangents u_i, and reads the state only through M_h(p_i).
- The form is exact for a linear memory (the true gradient is Σ δ_j q_jᵀ) and an inductive bias for the MLP memory.
- Parameters are independent of P. The target pipeline is unchanged.
- Full plan, pitfalls and phases (Phase 0 = oracle representability test; Phase 4 = multi-cut test with `detach_every=1`): [`sg_scalable_predictor_plan.md`](sg_scalable_predictor_plan.md).

### 2026-12-04 — Probe predictor implemented; Phase 0 oracle passes the gate

**Change (uncommitted at time of writing; base `2c05b0c`).**
- `ProbePredictor` (`predictor="probe"`) sits next to `FullStatePredictor` (`"full"`, still the default in `tmaze.py`). Both follow one contract: flat state in, clamped flat ĝ out. The manager only gained the boundary flag and the metrics.
- SG settings now live in `SyntheticGradientConfig`. `EpisodeTrainConfig.synthetic_grads` is `Optional[SyntheticGradientConfig]`.
- Model side:
  - `FlattenableState.flat_layout()` and `split_flat()`;
  - `ProbeableMemory.probe_read()`;
  - `TitansMemory` leaves now follow one canonical parameter-name order.
- SG metrics moved to `sg/…`, and new ones were added (§6). `sg/loss` is now a mean over all rows, not a sum over windows.
- Tests are in `tests/test_sg_probe.py`:
  - the exact linear-memory form, and agreement with autograd for the MLP;
  - zero start;
  - **no gradient leakage into the model**, with the check confirmed to fail when `qk_norm.weight` is not detached;
  - boundary flags;
  - a checkpoint round trip.

**Phase 0 method.**
- `uv run python -m experiments.sg_oracle collect`, then `fit`.
- Seed 0, tmaze config, full predictor, 1500 batches. The final train loss was 0.0031, so the run was well past the breakthrough.
- Recorded every 25th batch from 1000 to 1500: 3840 tracked rows (1280 boundary, 2560 inner).
- Score: Σ‖ĝ − g‖² / Σ‖g‖², on targets / `g_scale`.
- Fits used Adam (lr 1e-2, 2000 steps) and the real `probe_read`. The memory's final weights were used for the `qk_norm` gain.

**Result.** The bar is the full predictor on the same rows: **0.983 overall, 0.987 boundary, 0.697 inner**. It explains only about 1–2% of the boundary target energy, yet the task is solved.

| n | (a) per-sample p | (b) shared p | (c) SVD rank-n |
|---|---|---|---|
| 1 | 0.681 | 0.708 | 0.245 |
| 2 | 0.502 | 0.572 | 0.022 |
| 4 | 0.306 | 0.371 | 0.001 |
| 8 | 0.126 | 0.223 | 0.000 |
| 16 | 0.029 | 0.079 | 0.000 |
| 32 | 0.003 | 0.023 | 0.000 |

The columns are the "all rows" score. Boundary rows carry nearly all the target energy, so the boundary scores match "all" to within 0.003. Inner rows at n = 16: (a) 0.063, (b) 0.082.

**Reading.**
- **Gate passed by a wide margin.** Even n = 1 beats the bar.
- **Shared, constant probes lose little.** (b) is close to (a) from n ≥ 8, so Phase 1's unconditioned probes are representationally adequate.
- **The targets are very low rank per layer.** Rank 2 already captures 98% (c). The probe form needs more n because one (p, u) set must serve both layers *and* both memory and momentum through the memory Jacobian.
- **Caveat: this is representability, not learnability.** The u here are fitted freely per sample. The predictor has to infer them from the reads, and the bar is a predictor *generalising*, not an oracle fit. The bar is also low partly because the boundary targets may be hard to predict, i.e. mostly noise, from the state alone.

**Decision.**
- Default `n_probes = 16`.
- Quick smoke runs on seed 0 (300 batches, two processes in parallel): the probe predictor ran at about 40 batch/s against 54 for full. Its `rel_sq_err` was still ≈ 1 at batch 300, while full was at 0.77–0.95.

**Follow-ups.** The Phase 1 comparison: 10 seeds × 3000 batches, probe vs full, on solve rate, breakthrough, divergences, `sg/rel_sq_err`, batch/s and parameter count. Watch for whether the probe predictor's error ever falls below 1 on boundary states.

### 2026-12-04 — Phase 1: probe vs full, and a no-SG control that also solves

**Question.** Does the probe predictor (`n_probes=16`, 1 trunk layer) match `FullStatePredictor` on the tmaze config?

**Method.**
- `experiments/tmaze_sg_compare.py`, wandb project `tmaze_new`, group `sg_probe_phase1`.
- 10 seeds × 3000 batches per arm. The full and probe runs were interleaved, 4 in parallel.
- A **control** arm: full predictor with `injection_scale=0`. The predictor still trains, but the model never sees ĝ.
- Solved means a final 100-batch mean loss < ln 2 / 12. Breakthrough is the first batch where the 50-batch rolling mean is below that.
- "Fit" is `sg/rel_sq_err`, averaged over the memory or momentum tensors: early = batches 100–1000, late = the last 500.

**Result.**

| Arm | Solved | Diverged | Breakthrough (median) | Fit, early mem / mom | Fit, late mem / mom | Runtime |
|---|---|---|---|---|---|---|
| full | 10/10 | 0 | 612 | 0.94 / 0.61 | 0.76 / 0.34 | 91 s |
| probe | 10/10 | 0 | 465 | 0.85 / 0.97 | 0.69 / 0.84 | 113 s (+24%) |
| **control (no SG)** | **10/10** | 0 | **531** | — | 0.56 / 0.55 | 87 s |

- **The probe runs split into two groups.**
  - Seeds 3, 4, 7, 8 and 9 fit *better* than full early on (memory 0.66–0.80, against 0.86–1.0). Their probes spread out: cosine 0.08–0.33, ‖u‖ about 2–4.
  - Seeds 0, 1 and 6 do *worse than predicting zero* (memory ≈ 1.02–1.04, momentum 1.0–2.5; seed 6 late momentum 3.8). The boundary MSE is huge (16–92) and `sg/hat` is small (0.02–0.05). Their probes stay near-orthogonal (cosine ≈ −0.03) with smaller ‖u‖ (about 1.1–2.8).
  - Those three seeds still broke through fastest (464–550).
- No divergence or state growth in any arm: `sg/state_in` max ≤ 0.036.
- The momentum fit is the probe's weak spot (0.97 against 0.61 early). This answers open question 1 of the plan in part: sharing the memory Jacobian for the momentum ĝ fits worse than the full predictor.

**Diagnosis: the control solves.** The cue is only in the observation at t = 0 (checked by stepping the env), so the task does need memory. But the generic write in W0 already stores enough of the cue, and W1's read/decode path is trained with full gradient inside W1. The SG is therefore unnecessary on this config. Breakthrough timing differences between arms reflect trajectory noise (control 415–939, full 396–1279), not credit assignment.

**Decision.**
- Phase 1's success criterion (solve rate and stability no worse than full) is met: 10/10 and no divergences. **But it is uninformative**, because the control also passes.
- The probe predictor works mechanically and is stable. Its fit is mixed across seeds, and it is about 24% slower.
- **A valid testbed needs a config where the control fails.**

**Follow-ups.** Added to Section 5.

### 2026-12-08 — Corridor-50 testbed: SG diverges or does not help; read refactor, per-position scaling, context probes

**Question.** On a config where truncation actually hurts, does the SG (full or probe) recover what full BPTT gets?

**Method.**
- `experiments/xmaze_c50.py`, wandb project `xmaze_c50_sg`. Corridor length 50–51 (the existing c50 dataset), `detach_every=2`, 5000 batches.
- **Layout:** one project per experiment, `group` = arm, run name `{arm}_s{seed}`. The full nested config is logged via `asdict`, so runs can also be grouped by `train.synthetic_grads.*`.
- Arm index i runs `ARMS[i % 6]` on seed `i // 6`, so a 4-process queue interleaves the arms.
- **Baselines:**
  - `bptt`: `detach_every=None`;
  - `no_sg`: `detach_every=2`, no extension. This is truncated BPTT with no injected gradient, which is the same as `injection_scale=0`.
- **Solved** means a final 100-batch mean loss < 0.005. Unsolved runs plateau at about 0.0137 = ln 2 / 51, a coin flip at the junction, meaning the memory is not used.

**Result 1: this is a valid testbed.** `bptt` solves 8/8 (breakthrough about 600 batches) and `no_sg` 4/9 (about 3000; seed 1 ends borderline at 0.0127).

**Result 2: v1 SG (the 2026-12-04 code).** Groups `full` and `probe`. Seeds 7–8 of each were killed when the v2 code was ready, and are excluded.

| Arm | Solved | Diverged (non-finite loss) | Breakthrough |
|---|---|---|---|
| full | 3/7 (s0, s4, s7) | 4 (s1, s2, s3, s5; s2/s3 had solved first) | 1147–3072 |
| probe | 1/6 | 1 (s5); s3/s4 fit worse than zero (rel_sq_err 2.8, 1.3) | 3183 |

**Diagnosis of v1.**
- **Bootstrapping runaway.** Before divergence, `sg/hat` saturates at the clamp, `g_scale` grows ×1000 and `sg/state_in` reaches 1e6–1e15.
  - The per-window EMA stepped 6× per batch, so with the 2×-spike cap `g_scale` could chase escalating targets at about 6% per batch.
  - Escalating targets come from the TD-like loop: each window's targets include the next boundary's injected ĝ.
- **One scale for all positions.** Target RMS differs by orders of magnitude between chunks near the decision and far from it. Boundary rows sat far outside the ±5 clamp (`sg/loss_boundary` 1e2–1e6) while inner rows were fine.
- **Separate read path.** The probe predictor read memory through its own copy of the read, without the output norm. That leaves ĝ a component along scaling the output layer, which is a free direction (Lesson 1).

**Changes made (uncommitted, on top of `2c05b0c`).**
1. **One read path.**
   - `TitansMemory.read_state(params, q, detach_norms, out_norm)` is the only read. `forward()` vmaps it, and the probe predictor calls it with detached norm gains (no gradient leaks into the norms).
   - `ProbePredictor` asserts that the trackable is a `MemoryModule` and a `ProbeableMemory`.
   - The SG state is a dict of named tensors (`sg_state()`, `sg_shapes()`), not a flat vector, and `FlattenableState` was deleted.
   - With `probe_out_norm=True` (the default), ĝ is orthogonal to scaling the output layer: cosine about 1e-6, against up to 0.13 for the raw read (test).
2. **Stability.**
   - `g_scale` is a vector over chunk positions, and its EMA steps **once per batch** (`end_batch`).
   - New metric `sg/g_scale_spread` (max/min over positions).
   - `injection_scale` is documented as the bootstrapping discount (credit k cuts ahead × `injection_scale`^k), and the dead `bootstrapping_discount` field was removed.
3. **Context-conditioned probes** (`probe_context=True`).
   - `TitansMemory.write` stashes its `x`. Each tracked state is paired with the tokens of the chunk that produced it (`take_sg_context`), and `future_loss` sees the same tokens (`peek_sg_context`).
   - Probe tokens pass through a `TransformerDecoderLayer` (self-attention, cross-attention to the context plus a learnt null token for W_0, FFN), then `probe_proj`, then the read.
   - The predictor still has **no chunk-position input**; position is used only for `g_scale`.
- **Tests:** `tests/test_sg_probe.py`, 19 passing. They cover no gradient leakage for all four predictor variants, context/position pairing, per-batch `g_scale` with the spike cap, and a checkpoint round trip.
- **Oracle:** `experiments/sg_oracle.py` was ported to the new API, with an `--out-norm` flag.

**Throughput (one predictor step, measured in isolation).**

| Memory width d | full | probe | Parameters (full / probe) |
|---|---|---|---|
| 32 | 0.34 ms | 2.5 ms | 1.09M / 16k |
| 256 | 43.9 ms | 48.4 ms | 68M / 42k |

- At small d the probe predictor is slower because it launches about 190 GPU kernels against 23 (vjp under vmap plus the trunk), and training is launch-bound.
- At scale both cost O(rows × P), because ĝ and its MSE are P-sized. The probe predictor's parameters stay roughly flat.

**Result 3: v2 SG.** Groups `full_v2`, `probe_v2`, `probe_ctx_v2` and `probe_ctx_disc0.8_v2` (`injection_scale=0.8`). All use `n_probes=16`, `probe_d_model=32` and `probe_layers=1`. **Provisional:** the queue (seeds 0–9) is still running.

| Arm | Solved | Diverged | Breakthrough | rel_sq_err memory (run mean) |
|---|---|---|---|---|
| full_v2 | 2/5 | **3** (s2, s3, s4; `state_in` about 1e9) | 705, 2365 | 0.75 |
| probe_v2 | 2/4 | 0 | 815, 2875 | 0.53 |
| probe_ctx_v2 | 1/3 | 0 | 2200 | 0.49 |
| probe_ctx_disc0.8_v2 | 1/3 | 0 | 1734 | 0.54 |
| *no_sg* | *4/9* | *0* | *about 3000* | — |
| *bptt* | *8/8* | *0* | *about 600* | — |

The same seed gives the same initialisation and data order, so a paired comparison is meaningful:
- **Seed 0:** every arm solves.
- **Seeds 1–2:** `no_sg` solves (or nearly), and every probe arm fails.
- **Seed 3:** `no_sg` fails, and `probe_v2` solves.

**Conclusions (so far).**
- **The probe predictor is stable; the full predictor is not.** There were 0 divergences in 11 probe runs, against 3/5 for full_v2 even with per-position, per-batch `g_scale`. Restricting ĝ to the range of the read's Jacobian, read through the output norm, removes the free directions that the full predictor's surrogate can exploit (Lesson 1). Better scaling of the targets alone does not.
- **No SG arm beats `no_sg` yet.** Solve rates are within noise at n = 3–5, and all are far from `bptt`. Context conditioning and the 0.8 discount change neither the fit nor the outcome measurably.
- **Fit quality does not predict usefulness.** The probe predictor fits its targets better than full (0.5 against 0.75), and the context version slightly better again, with no gain in solves.
- **Hypothesis (refuted in the next entry): the loss rewards the wrong part of the target.**
  - The useful part of dL/dh at a cut is the *episode-dependent* part (how to steer this episode's state given its cue). Before the model reads memory, that part is probably a small fraction of the target energy.
  - MSE over the whole target is dominated by the part shared across episodes. A predictor explaining 50% of the energy can be pure noise in the cue direction. Injecting that noise could plausibly hurt seeds that `no_sg` solves.
- **Capacity (16 probes, d = 32, one layer) is not yet shown to be the limit,** given the point above. It is cheap to test as a config-only arm.

**Follow-ups.** Added to Section 5:
- the centred-fit metric;
- a capacity arm;
- full-predictor divergence;
- a chunk-position input.

**Update (same day): v2 queue stopped, v3 launched.**
- **v2 stopped:** the v2 queue was stopped after the numbers above. Its runs in progress (probe_v2 s4, the probe_ctx arms s3) show as killed or crashed.
- **New metrics:** `sg/cos`, `sg/cos_centred` and `sg/target_centred_frac` (Section 6), tested in `test_alignment_metrics_separate_shared_and_episode_specific_parts`.
- **v3 groups:**
  - `full_v3`, `probe_v3` and `probe_ctx_v3`: the same behaviour as v2, plus the new metrics.
  - `probe_ctx_big_v3`: `n_probes=64`, `probe_d_model=64`, `probe_layers=2`. It runs at about 8.7 batches/s alone.
- **Dropped:** the 0.8 discount arm, which made no difference.
- **Queue:** 10 seeds × 4 arms, then the missing baselines (`bptt` s8–s9, `no_sg` s9).

### 2026-12-08 — v3: predictors do fit the episode-specific part; capacity is not the limit; suspect the bootstrapped targets

**Question.**
- Is the SG failing on c50 because the predictor fits only the part of the target shared across episodes (the hypothesis in the previous entry)?
- Or because it lacks capacity?

**Method.**
- v3 groups in `xmaze_c50_sg`, as set up above.
- The new metrics are computed on boundary rows only, where ĝ is injected. "Pre-breakthrough" means from batch 100 until the 50-batch rolling loss falls below 0.005, or the whole run if it never does.
- Seeds 0–3 so far; s3–s4 of some arms are still running.

**Result.**

| Arm | Solved | `sg/cos`, pre | `sg/cos_centred`, pre | `sg/target_centred_frac`, pre |
|---|---|---|---|---|
| full_v3 | s0, s1 (s2, s3 diverged) | 0.65–0.66 | 0.19–0.34 | ~0.40 |
| probe_v3 | s0, s3 | 0.60–0.83 | 0.47–0.90 | 0.30–0.63 |
| probe_ctx_v3 | s0 (s1, s2 stuck) | 0.61–0.74 | 0.49–0.78 | 0.30–0.47 |
| probe_ctx_big_v3 | s0 (s1, s2 stuck) | 0.50–0.68 | 0.39–0.71 | 0.27–0.48 |

- **The hypothesis is refuted.**
  - 30–60% of the boundary target energy is episode-specific, so it is not a small share.
  - The probe predictors track that part with a centred cosine of about 0.5–0.9, well above full's 0.2–0.3.
- **Capacity is not the limit.** On s1 and s2, `probe_ctx_big_v3` fails exactly where `probe_ctx_v3` does, with no better centred fit. Its only gain is a faster s0 breakthrough (1206 against 2265 batches).
- **Outcome depends on the seed, not the predictor.**
  - s0 solves in every arm.
  - s1 and s2 fail in every probe arm.
  - `no_sg` solves s2 (and ends borderline on s1).

  With those seeds, the SG injection steers training into a run that never learns to use memory.
- **Training is bit-for-bit deterministic per seed.** The v3 runs exactly reproduce v2 on seeds 0–3; for example, `full` s2 and s3 diverge at batches 1361 and 2324 both times. So paired comparisons by seed are reliable, but rerunning an unchanged arm on the same seed adds no outcome information. That happened here: the v3 reruns of seeds 0–3 for the three unchanged arms added only the new metrics.

**Diagnosis (hypothesis).** The predictor fits **bootstrapped** targets, not the true gradient.
- The target at cut k is the gradient through window k *plus the ĝ injected at cut k+1*. On c50 the cue and the junction are 5 cuts apart, and only the last window contains the decision loss, so cue credit must pass through about 5 chained predictions.
- A cosine of 0.7 against a target made mostly of the next prediction can be self-consistent yet carry no information about the cue.
- The "episode-specific" energy may come from corridor position, action history and similar, not the cue.
- No current metric compares ĝ with the true full-BPTT gradient, so these cases can't be told apart yet.

**Decision.**
- Stop treating predictor fit (`rel_sq_err`, `cos`, `cos_centred`) as evidence of useful credit.
- Next, build a ground-truth comparison: at checkpoints of an SG run, compute the true total-loss gradient at each cut with full BPTT on the same batch and weights. Compare it with ĝ and with the bootstrapped target:
  - per chunk position;
  - cue-conditionally: the cue-A − cue-B difference of mean ĝ against the same difference of the true gradient.

**Follow-ups.** Updated in Section 5.

### 2026-12-08 — Ground-truth oracle; bug: momentum targets on attached states double-counted the memory gradient

**Method.** New script `experiments/sg_ground_truth.py`.
- It trains a c50 arm exactly as `xmaze_c50.py` does, with wandb off.
- At chosen batches it pauses, saving and restoring every RNG, and measures on 8 fixed batches. It runs three passes with the same per-window loss:

| Pass | Gradient at each chunk start k |
|---|---|
| true | full BPTT: **G** |
| local | cut, nothing injected (what `no_sg` gets): **L** |
| sg | cut, ĝ injected: the training target **T** |

- It also records the prediction **H** = `g_scale` × ĝ, and **F** = G − L, the credit from beyond the window.
- Metrics, per chunk position: how much of each quantity's energy the cue explains, cosines (row-wise, and for the cue-1 − cue-0 difference of means), and the cue separation of the state itself (`state_cue_sep`).

**Data fact.** The c50 dataset has only **2 distinct episodes**: one per cue, with identical length (51) and identical actions except the turn at t = 50.
- The cue is a one-hot in observation channels 0–1 at t = 0 only.
- So every difference between episodes is the cue, and the "episode-specific" part measured in v3 is exactly the cue-dependent part.
- With `context_len=5` and `detach_every=2`, the decision (t = 50) is chunk 10, a window by itself. The cue is in chunk 0, and the cuts are at chunks 2, 4, 6, 8 and 10.

**Bug found** (pre-existing since the extension was written; affects every SG run v1–v3).
- **The cause.** At a chunk start the memory is computed *from* the momentum (`memory = m_retain * memory + momentum`).
  - For an *attached* tracked state (W_0 and every mid-window state, about half the training rows), `retain_grad()` on the momentum returned the total derivative, *including the path through the memory* tracked at the same chunk start.
  - Boundary states are fresh leaves, so they got the correct partial derivatives.
- **How it showed.** At position 10 (nothing follows) the oracle gave `G_mom == G_mem` exactly, while `L_mom = 0`.
- **The consequence.** The inner rows' momentum targets were about true + the memory gradient. The predictor has no position input, so it learnt a mixture, and at the cuts it injected the memory gradient a second time through the momentum.
- **The fix.** In `TitansMemory.get_trackable`, attached tensors are rebound to identity nodes (`view_as`) before `retain_grad()`. The model's own gradients are unchanged.
- **The test.** `test_targets_are_partial_derivatives_whether_or_not_the_state_is_attached`; it fails without the fix.
- **Status.** All earlier SG results (v1–v3) were trained with contaminated inner-row momentum targets. Oracle results from before the fix are kept in `results/sg_ground_truth/pre_fix/`.

**Result (with the fix).** 5 runs, 4000 batches each, measured at 10 points on 8 fixed batches (512 episodes). Positions 2, 6 and 10 are representative.

| Run | Outcome | `state_cue_sep` (pos 2 / 6 / 10) over training | `cue_frac_H` at pos 10, batches 250 / 1000 / 2000 |
|---|---|---|---|
| probe s0 | solved (~1000) | **stable**: 0.012–0.016 / 0.015–0.020 / 0.021–0.026 | 0.96 / 0.87 / 0.97 |
| probe s1 | failed | **collapses about 100×**: 0.006→0.0002 / 0.007→0.0002 / 0.010→0.0002 | 4e-5 / 1e-5 / 3e-6 |
| probe s2 | failed | **collapses**: 0.031→0.0001 / 0.034→0.0001 / 0.035→0.0001 | 0.004 / 3e-4 / 4e-4 |
| probe s2, `injection_scale=0` (`no_sg` dynamics) | solved (~3500) | **stable**: ~0.012 / ~0.022 / ~0.027 | 0.08 / 0.99 / 0.99 |
| full s1 | failed (it had solved before the fix) | dips, then 0.02–0.05; `cue_frac_H` ≈ 1e-15: the full predictor's output ignores its input | — |

- **Credit across the cuts exists and is almost entirely the cue.** From about batch 250 in every run, the true gradient at every cut is 80–100% cue-dependent (`cue_frac_G`). Nearly all of it comes from beyond the window (`F_frac` ≈ 1).
- **At the last cut (position 10) the target is exact** (`cos_T_G` = 1: no bootstrapping there). Its cue share is about 0.99, and there are only 2 distinct inputs.
  - Succeeding runs fit it (s0: cue cosine about 0.93; `injection_scale=0`: about 0.85).
  - Failing runs never do (`cue_frac_H` about 1e-5).
- **In failing runs the injected ĝ is as large as the truth but points the wrong way.**
  - Its size is `H_over_G` 0.1–1.5, yet its cue share is about 1e-5. It is almost entirely a direction *shared by both cues*, while the truth has almost no shared part (`cue_frac_G` ≈ 1).
  - The bootstrapped targets are the same: `cue_frac_T` about 1e-4–1e-8.
- **The SG actively erases the cue from memory.**
  - With ĝ injected, the cue separation of the memory state collapses about 100× over training (s1, s2).
  - With the same seed and `injection_scale=0`, it stays put and the run solves.

**Diagnosis: a feedback loop.**
- At the start the cue moves the state by only a few percent, and the zero-initialised predictor first learns the shared component of its targets.
- Injecting that cue-free ĝ (which has no counterpart in the true gradient) pushes the writes in a way that shrinks the cue separation. The predictor can then distinguish the cues even less, so ĝ stays cue-free.
- Without a position input, and with discount 1, the shared component can sustain itself through bootstrapping: a shared ĝ at k+1 becomes a shared target at k.
- Where the predictor picks up the cue part early (s0: cue share 0.69 at position 2 by batch 250), the loop runs the other way and the SG beats `no_sg` (about 1000 batches against about 3500).

**Decision.** Capacity, context and fit quality are not the problem. The problem is the cue-free component that the SG injects early in training. Candidate remedies to test:
1. inject ĝ centred over the batch at each position (remove the shared part);
2. warm up: `injection_scale` 0 until the predictor fits the cue part, then ramp it up;
3. a lower discount, to damp a self-sustaining shared component.

**v4 launched (2026-12-09).**
- **New config options** in `SyntheticGradientConfig`:
  - `inject_centred`: inject ĝ minus its batch mean;
  - `injection_warmup` and `injection_ramp`: the schedule, implemented in `injection_schedule()` and logged as `sg/injection_scale`.
- **Tests:** 23 pass.
- **Groups:**
  - `probe_v4`: the fix only;
  - `probe_centred_v4`;
  - `probe_warmup_v4`: injection 0 for 1000 batches, then a linear ramp over 500;
  - `probe_disc0.5_v4`: `injection_scale` 0.5.
- **Runs:** each group uses the probe predictor without context, 10 seeds × 5000 batches. The missing baselines follow (`bptt` s8–s9, `no_sg` s9).

### 2026-12-09 — v4 on c50; where SG starts to fail (corridor sweep); the c11 failure is the shared push acting through the write gates

**v4 on c50 (partial: seeds 0–2 complete when the queue was cancelled for the sweep).**

Batches to solve; ✗ means not solved.

| Arm | s0 | s1 | s2 |
|---|---|---|---|
| `probe_v4` (the fix only) | 1206 | ✗ | ✗ |
| `probe_warmup_v4` | 3443 | ✗ | ✗ |
| `probe_disc0.5_v4` | 1758 | ✗ | ✗ |
| **`probe_centred_v4`** | 1199 | **4633** | **1825** |
| *`no_sg`* | *1899* | *(0.0127)* | *3354* |

- **Centred injection is the only SG variant that solved s1 and s2.** On s2 it beat `no_sg` by about 1500 batches.
- **A caution for centred:** s1 had a transient `state_in` spike to 77 at batch 4901, after it had solved; it recovered.
- **The `state_in` jump** (to about 0.033) happens in successful runs too, usually at the breakthrough. In `probe_warmup_v4` all three seeds jump exactly when injection ramps up (batches 1000–1500), so the jump is a change in how hard the memory writes, and the injected ĝ can trigger it. See below for what it is.

**Corridor sweep** (`experiments/xmaze_sg_sweep.py`, project `xmaze_sg_sweep`): 2000 batches, `detach_every=1`, seeds 0–4.

Batches to solve:

| Setting | Arm | s0 | s1 | s2 | s3 | s4 |
|---|---|---|---|---|---|---|
| corridor 6 (7 steps, 2 chunks, **1 cut**) | `bptt` | 1210 | 1277 | 833 | 884 | 1327 |
| | `no_sg` | 1178 | 1468 | 963 | 929 | 1362 |
| | `probe_v4` | 1241 | 1540 | 927 | 915 | 1539 |
| corridor 11 (12 steps, 3 chunks, **2 cuts**) | `bptt` | 1129 | 1217 | 774 | 829 | 1263 |
| | `no_sg` | 1207 | 1407 | 839 | 908 | 1430 |
| | `probe_v4` | 1212 | 1252 | 778 | 848 | **✗** (stuck at ln 2/12) |

- **`bptt` solve time does not depend on corridor length** (6, 11, and about 600 at c50).
- **With 1–2 cuts, truncation costs little.** `no_sg` is only about 5–15% slower than `bptt`, and the seed matters more than the arm.
- **The SG neither helps nor hurts, except that it fails corridor 11, s4,** where both baselines solve.
- **The transition** (where `no_sg` starts failing) lies between 2 cuts (corridor 11, `no_sg` 5/5) and 5 cuts (c50, `no_sg` 4/9).

**Oracle on the corridor-11 failure.**
- **Oracle changes:**
  - `experiments/sg_ground_truth.py` now takes `--experiment <module> --index <i>`.
  - It also records each write's mean gates: `gate_m` (memory retention), `gate_s` (momentum retention) and `gate_lr` (the per-token write step from `MAL_Block.lr_proj`).
- **Runs:** measured every 100 batches on
  - `probe_v4` corridor 11, s4 (the failure);
  - the same seed with `injection_scale=0` (`no_sg` dynamics; solves at about 850);
  - `probe_v4` corridor 11, s0 (solves at 1212);
  - `probe_v4` corridor 6, s4.
- **Geometry:** corridor 11 has positions 0 (W_0), 1 and 2, with cuts at 1 and 2. Position 2's target is exact. Chunk 0's write stores the cue, and the 2-step last chunk (6 tokens < `mini_batch_size` 15) never writes.

**Result.**
- **The true gradient at both cuts is about 100% cue-dependent** from batch 100 in every run, so its batch mean is about 0.
- **In the failure, ĝ is about as large as the truth** (`H_over_G` 0.8–1.5), **but almost entirely shared:** its cue share falls from about 0.4 (batches 100–300) to about 0.04 (batch 400) and about 1e-6 (batch 2000). That happens even at position 2, where the target is exact.
- **The shared push drives the write gates.** For chunk 0's write, ∂h₁/∂m_retain = W_0, identical for every episode, so the surrogate's gradient on the gate is ⟨W_0, Σ_b ĝ_b⟩: *only ĝ's batch mean reaches it*. That is exactly the part the truth lacks. Chunk 0's write over training:

| Run | `gate_m` | `gate_lr` | cue separation at position 2 | Outcome |
|---|---|---|---|---|
| `probe_v4` s4 | 0.59 → 0.83 → **0.97** | 0.19 → 0.73 (batch 1600) → **0.03** | 0.012 → 0.007 → **0.002** | fails |
| s4, `injection_scale=0` | about 0.50–0.54, steady | about 0.43, steady | about 0.011, steady | solves (~850) |
| `probe_v4` s0 | 0.38 → 0.89 | 0.45 → 0.13 | 0.017 → **0.04** | solves (1212) |

- **The failure.** The step size first rises (the `state_in` jump at batches 1600–1700), then collapses to 0.03 while retention goes to 0.97. **The cue-storing write is switched off.** That state is absorbing: no cue in memory, so nothing for the readout to learn or for ĝ to depend on.
- **The success (s0).** The same kind of push moved the gates in a harmless direction (keep more, write less). ĝ then picked up the cue part (cue share 0.9 at both cuts by batch 600), and cue separation *doubled*: the SG working.
- **Which way the shared push goes is down to the seed.**
- **Corridor 6 (1 cut).** The decision reads the state one write after the cue, and cue separation there is about 0.08–0.25, 10× that at corridor 11. ĝ carries almost no cue (cue share about 0.003–0.02), and the gates move (retention about 0.8), yet the run solves. **With 1 cut the SG is not doing the work, and the cue is too strong for the push to erase.** At 2 cuts the cue must survive another write, arrives about 10× weaker, and becomes fragile.

**Diagnosis.**
- The SG's error is dominated by a shared (episode-independent) component that the true gradient does not have.
- Parameters that act on every episode alike (the write gates: retention and step size) receive *only* that component.
- So the injected surrogate applies a spurious force to the gates that the task gradient does not.
- Depending on the seed it can switch off the cue-storing write, which leaves the model on the memoryless plateau.
- The same mechanism fits c50, with more writes and an even weaker cue.

**c50 conclusions to date** (5 cuts, `detach_every=2`):
1. **c50 is the regime where truncation costs:** `bptt` 8/8 at about 600 batches, `no_sg` 4/9 at about 3000.
2. **Uncentred SG never beat `no_sg`,** whatever the predictor (full or probe), capacity, context conditioning, discount or warm-up. It fails on seeds `no_sg` solves, and the full predictor also diverges.
3. **The mechanism is the shared ĝ component:** oracle on c50 (cue-free ĝ, cue separation collapses about 100× with injection and not without) and on corridor 11 (acting through the gates).
4. **Centred injection, which removes the shared push, was the only remedy that worked:** 3/3, n small.

**Changes.**
- `SG_Trackable.sg_gate_parameters()` (Titans: the retention projections).
- `write_gate_parameters()` and `SyntheticGradientConfig.gate_grads`:
  - in `modify_loss`, the surrogate's gradient on the gates is computed with `autograd.grad` and summed over the batch;
  - "block" subtracts it in `post_backward`;
  - at the last window, before the optimiser's clip, `sg/gate_grad_injected` and `sg/gate_grad_task` are logged.
- Test: `test_gate_grads_block_removes_exactly_the_injected_part`. 24 tests pass.

**Corridor 11, 20 seeds** (sweep indices 30–99; seeds 0–4 of `probe_v4` and `no_sg` reused).

| Arm | Solved | Failed seeds (all at the ln 2/12 plateau) | Median batches to solve |
|---|---|---|---|
| `no_sg` | **20/20** | — | 1052 |
| `probe_v4` | 16/20 | s4, s9, s16, s18 | 1148 |
| `probe_gateblock_v4` | 18/20 | s4, s18 (s9, s16 rescued; s15, s17 slow: 1762, 1831) | 1164 |
| `probe_centred_v4` | **20/20** | — | 1044 |

- **`gate_grads="log"` does not change training.** A local rerun of `probe_v4` s4 with "log" ended at exactly the original loss (0.0602).
- **New fact: with `detach_every=1`, the write path gets no task gradient at all.**
  - `sg/gate_grad_task` is exactly 0 in every run, confirmed locally: total gate gradient = injected, to 0 difference.
  - The reason: each window is one chunk, and a chunk's write happens after its reads. The state it produces is only read in the next window, behind a cut.
  - So **every parameter that acts only through writes** (the retention gates, `lr_proj`, `kv_proj`) **is trained by ĝ alone**. With `no_sg` those parameters stay at their initial values, yet the run still solves: at 2 cuts the *untrained* write stores enough of the cue.
  - At c50 with `detach_every=2`, half the writes (the first chunk of each window) are read inside their window and do get task gradient.

**Conclusions.**
- **The SG is the only teacher of the write path at `detach_every=1`.** When ĝ's error is a shared push, nothing counterbalances it.
- **Blocking it on the gates rescues 2 of 4 failures.** The rest (s4, s18) must go through the other write-only parameters (`kv_proj`), which receive the same shared push.
- **Centring removes the push from all of them** and gives 20/20.
- **Correction (same day): the solve threshold above was wrong.** A loss of 0.005 measures late fine-tuning confidence. The task is solved, the turn made correctly, once the 50-batch mean loss is below about **0.025** (eval return reaches 0 there). At 0.025 (first batch below):

| Setting | `bptt` | `no_sg` | `probe_centred_v4` | `probe_gateblock_v4` | `probe_v4` |
|---|---|---|---|---|---|
| corridor 11 (2 cuts), median | **343** (5/5) | 648 (20/20) | **319** (20/20) | 594 (18/20) | 544 (17/20) |
| corridor 6 (1 cut), median | 330 | 630 | — | — | 373 (5/5) |

  - **Centred SG solves at almost `bptt` speed** (paired seeds 0–4: 5–12% slower than `bptt`). It is about 2× faster than `no_sg` and faster on all 20 paired seeds. **The SG does carry credit at 2 cuts once its shared error is removed.**
  - **At 1 cut even uncentred `probe_v4` is close to `bptt`.** The earlier claims that "the SG is not doing the work at 1 cut" and that "centred is indistinguishable from `no_sg`" were artefacts of the 0.005 threshold.
  - **Use 0.025 for c6/c11** (and, for c50, a cutoff near half its plateau, about 0.006; outcome counts there are unaffected).

**Next.**
- c50 with `detach_every=1` (10 cuts; the write path is trained only by ĝ, so `no_sg` keeps a random write) and `detach_every=2`.
- Arms `no_sg`, `bptt` and `probe_centred_v4`, at 2000 batches.

### 2026-12-09 — Context conditioning doesn't remove the shared push; the full predictor carries no cue credit at all

**Question.** Is the shared push *aliasing*: the predictor can't tell W_0 and the cuts apart, so it learns their mean, and bootstrapping keeps that mean alive? Is it absent from the full-state predictor, and if so, why?

**Method.**
- Two new arms in `experiments/xmaze_sg_sweep.py`:
  - `probe_context_v4`: the probes cross-attend to the tokens that wrote the state (W_0: the null token only). Corridor 11, 20 seeds, indices 100–119.
  - `full_v4`: indices 120–139, defined but only seed 4 run, through the oracle (`results/sg_ground_truth/full_v4_c11_d1_s4.json`).
- Caveat: at cut 1, the context is chunk 0's tokens, which *contain the cue*. So this arm gives the cue as well as the position there. At cut 2 the context is corridor only.

**Result 1: context, corridor 11, 20 seeds** (0.025 cutoff).

| Arm | Solved | Failed seeds | Median batches (solvers) | Early `sg/cos` / `sg/cos_centred` (batches 50–300) |
|---|---|---|---|---|
| `probe_v4` | 17/20 | s4, s9, s16 | 544 | 0.60 / 0.71 |
| `probe_context_v4` | 16/20 | s4, s16, s17, s18 | 431 | 0.59 / 0.73 |
| `probe_centred_v4` | **20/20** | — | **319** | 0.71 / 0.72 |

- The gap between `cos` and `cos_centred` (the shared error) is unchanged.
- The failures are mostly the same seeds.
- Context makes the solvers somewhat faster, but doesn't remove the push.

**Result 2: full-state predictor, c11 s4 oracle** (compared with `probe_v4` s4).

| | `probe_v4` s4 | `full_v4` s4 |
|---|---|---|
| ĝ cue fraction at cut 2 (exact target, ~92–99% cue), batches 100–300 | **0.39–0.45** | **≤ 3e-5** |
| ĝ cue fraction at cut 1 | 0.13–0.20 | ≤ 3e-5 |
| ĝ cue fraction later | collapses after about batch 400 | ≈ 0 throughout |
| Chunk-0 write gates at the end (retention / write lr) | 0.97 / **0.03** (write switched off) | 1.00 / **1.00** (write maximal) |
| Outcome | fails (plateau) | solves late, about batch 1770 (`no_sg` median 648) |

- **The full predictor's ĝ is entirely shared.** It contains no cue information at either cut, at any point.
- It "succeeds" on s4 because its shared push happens to drive the write gates towards *write harder and retain everything*. The probe's push drives them towards *stop writing*. Neither is credit assignment.
- **The same holds on c50.**
  - The existing oracle `full_v3_s1` (a full-predictor success) shows ĝ cue fraction 0.000 at every checkpoint.
  - Yet the cue separation of the state *grows* (0.01 → 0.04), while in `probe_v3_s1` it collapses (0.007 → 0.0002).

**Conclusions.**
- **The full predictor's successes so far were luck in the direction of the shared push,** not credit carried across cuts. The earlier explanation ("it sees every weight, so it can see the cue") is wrong in practice.
- **The probe predictor is the one that does carry cue credit** (39–45% at cut 2 early on c11). That is why centring it gives near-`bptt` speed.
- **Position or cue context alone doesn't stop the shared component from forming,** so position aliasing (W_0 versus the cuts) is not a sufficient explanation. ĝ's shared part is far larger than the targets' own mean at cut 2: at batch 200, ~0.8|G| against ~0.05|G|. So it is produced inside the predictor/bootstrapping loop, not inherited from the exact targets. The context arm has not been run through the oracle, so where its shared part sits per position is unmeasured.

**Follow-ups.**
- Oracle on `probe_context_v4` s4 (per-position cue fractions).
- Train on the cut rows only.
- Measure the size of ĝ's shared component with bootstrapping off (`injection_scale` as the discount is coupled; decouple it).
- Add the probe/next-window query alignment metric.

### 2026-12-09 — The shared push comes from the W_0 rows: training on cut rows only gives 20/20 without centring

**Question.** Where does ĝ's shared part come from?
- (a) **Generalisation from rows whose ĝ is never injected.** At `detach_every=1` the only such rows are W_0's.
- (b) **The bootstrapping loop.**
- Also run: the oracle on the context arm, seed 4.

**Changes.**
- `SyntheticGradientConfig.train_rows` ("all" | "cuts"): "cuts" trains the predictor only on states that crossed a cut.
- `SyntheticGradientConfig.bootstrap_discount`, decoupled from `injection_scale`. None keeps the old coupled behaviour.
  - `SG_ModuleManager.future_loss` computes the backprop of the unit-scaled surrogate into the window's tracked states with `autograd.grad`.
  - It stores `(discount − injection_scale) ×` that backprop on `TrackedState.target_correction`, which `window_data` adds to the target.
- **Bug found and fixed:** in torch 2.15, `torch.autograd.grad` also fires `retain_grad` hooks.
  - Any auxiliary `autograd.grad` call therefore adds its gradient into the `.grad` (the predictor target) of every tracked state on its path.
  - That includes the `gate_grads="log"/"block"` call, whenever an attached mid-window state lies on the path (`detach_every ≥ 2`).
  - **No completed run was affected.** All gate-grad runs were at `detach_every=1`, where W_0 isn't on the path to the gates; this fits the earlier bit-identical "log" rerun.
  - Fix: a `grads_preserved(tensors)` context manager that restores `.grad` around both auxiliary calls.
- Tests (27 pass):
  - `test_bootstrap_discount_reweights_only_the_injected_part`
  - `test_train_rows_cuts_ignores_non_cut_rows`
  - `test_gate_grads_log_leaves_predictor_targets_unchanged`
  - The first and third fail with the guard disabled.
- Sweep arms `probe_cuts_v4` and `probe_noboot_v4` (bootstrap discount 0, injection 1), indices 140–179.

**Result: corridor 11, 20 seeds** (0.025 cutoff; early cos = batches 50–300, against each arm's own targets).

| Arm | Solved | Failed seeds | Median batches (solvers) |
|---|---|---|---|
| `bptt` (5 seeds) | 5/5 | — | 343 |
| `probe_centred_v4` | **20/20** | — | **319** |
| `probe_cuts_v4` | **20/20** | — | 424 |
| `probe_context_v4` | 16/20 | 4, 16, 17, 18 | 431 |
| `probe_v4` | 17/20 | 4, 9, 16 | 544 |
| `probe_gateblock_v4` | 18/20 | 4, 18 | 594 |
| `probe_noboot_v4` | 18/20 | 1, 4 | 632 |
| `no_sg` | **20/20** | — | 648 |

**Oracle, seed 4, cut 2.** The target there is exact (no bootstrapping) and about 92–99% cue-dependent. Each cell gives the cue fraction of ĝ / the shared amplitude √(1 − cue fraction)·|H|/|G|.

| Batch | `probe_v4` | `probe_context_v4` | `probe_cuts_v4` | `probe_noboot_v4` | `full_v4` |
|---|---|---|---|---|---|
| 100 | 0.39 / 0.44 | 0.15 / 0.49 | 0.55 / 0.45 | 0.70 / 0.30 | 0.00 / 0.22 |
| 200 | 0.39 / 0.80 | 0.28 / 0.36 | 0.65 / 0.45 | 0.98 / 0.09 | 0.00 / 0.05 |
| 300 | 0.44 / 0.78 | 0.02 / 0.27 | **0.98 / 0.13** | 0.97 / 0.12 | 0.00 / 0.54 |
| 400 | 0.04 / 0.15 | 0.00 / 2.11 | **0.92 / 0.27** | 0.97 / 0.11 | 0.00 / 6.87 |
| Outcome | fails | fails | **solves at 588** | fails | solves at about 1770 |

**Conclusions.**
- **(a) is the main source.**
  - The W_0 targets are only 15–21% cue-dependent (batches 100–300 in `probe_v4` s4).
  - All episodes share the identical input W_0, so the predictor can only fit those targets' mean there.
  - That mean reaches the cuts through parameters shared by every row: the probes, and the heads' biases (a constant cotangent). The bias route is a hypothesis; it is consistent with context not helping, since no amount of context removes a shared bias.
  - Dropping the W_0 rows lets ĝ at cut 2 reach 92–98% cue-dependent by batch 300. It **rescues every failure seed** (4, 9, 16, 17, 18) and **gives 20/20**, 1.3× faster than `probe_v4` and 1.5× faster than `no_sg`.
- **It is a general fix, unlike centring.**
  - It assumes nothing about the true gradient's mean.
  - It only stops training on states whose ĝ is never injected: W_0, and at `detach_every ≥ 2` the mid-window states.
  - It is still about 1.3× slower than centred and `bptt`. At cut 1 early on (batches 100–200), ĝ's shared amplitude is still 0.5–0.7|G| (the bootstrapped residue below).
- **(b) also contributes, but bootstrapping can't be removed.**
  - With discount 0, ĝ is almost purely cue-dependent at both cuts: shared amplitude ≤ 0.2 at cut 1 from batch 200.
  - But the cue credit at cut 1 comes from the decision in chunk 2, which only bootstrapping can carry. So noboot is slow (median 632) and still fails 2 seeds.
  - Keep bootstrapping; remove the rows that seed the error.
- **Context:** on seed 4 the context arm's ĝ loses its cue fraction by batch 300, and its shared amplitude reaches 2–4|G| later. Context gives the predictor the means to separate W_0, but gradient descent takes the shared-parameter route anyway.

**Decision.** Use `train_rows="cuts"` for subsequent probe runs (left as an option, not yet the default).

**Follow-ups.**
- c50 at `detach_every=1` and 2 with `probe_cuts_v4`. At `detach_every=2` this also drops the mid-window rows, and the setting needs the SG.
- Whether cuts + centring is any faster than centring alone (would centring still be needed at all).

### 2026-12-09 — Cut rows only does not transfer to c50

**Method.** `probe_cuts_v4` was added to `experiments/xmaze_c50.py`: corridor 50, `detach_every=2` (5 cuts), 5000 batches, seeds 0–9. At `detach_every=2` it drops the W_0 rows and the mid-window rows.

**Result.** Solve batch, defined as the first batch where the 50-batch rolling train loss is below 0.006 (about half the ln 2/51 plateau). "—" means not solved within 5000 batches; blank means not run.

| Seed | `bptt` | `no_sg` | `probe_v4` | `probe_centred_v4` | `probe_cuts_v4` |
|---|---|---|---|---|---|
| 0 | 1067 | 1965 | 1084 | 1090 | 1974 |
| 1 | 1064 | — | — | 4628 | — |
| 2 | 646 | 3708 | — | 1818 | — |
| 3 | 747 | — | — | 3251 | 4185 |
| 4 | 1048 | 3605 | — | 2814 | — |
| 5 | 956 | — | — | 1076 (run crashed at 1307) | — |
| 6 | 883 | 1341 | | | — |
| 7 | 986 | 3232 | | | — |
| 8 | | — | | | 2121 |
| 9 | | | | | 4045 |
| **Solved** | 8/8 | 5/9 | 1/6 | **6/6** | 4/10 |

**Conclusions.**
- **On c50, cut rows only is no better than `no_sg`.**
  - It solves 4/10 seeds, with no paired advantage: on seeds 0–8 it solves 0, 3 and 8, while `no_sg` solves 0, 2, 4, 6 and 7.
  - Its solve times (about 2000–4200) are `no_sg`-like.
  - It is slightly better than `probe_v4` (2/5 against 1/5 on seeds 0–4).
- **Centring is still the only arm that works on c50.**
- So dropping the never-injected rows is not enough at 5 cuts. The obvious candidate for the remaining shared error is the bootstrapping chain: on corridor 11 with bootstrapping off, the shared part nearly vanished, and at c50 every cut's target is bootstrapped through up to 4 further cuts. This is unmeasured.
- The early `sg/cos` / `sg/cos_centred` (batches 100–1000) can't separate the arms: probe_v4 0.68 / 0.60, cuts 0.70 / 0.63, centred 0.61 / 0.65. They are measured against the bootstrapped targets, which are themselves contaminated at c50.

**Next.**
- Oracle on `probe_cuts_v4` at a seed `no_sg` solves but cuts fails (s2 or s4). Get the per-position cue fraction and shared amplitude of ĝ and of the targets, to see where along the chain the shared part appears.

### 2026-12-10 — Warm-up with bootstrapping on fails (1/10): the bootstrap chain makes the shared part on its own

**Method.** `probe_cuts_warmboot_v4` on c50 (`detach_every=2`), seeds 0–9:
- `train_rows="cuts"`;
- injection 0 for 1000 batches, then a linear ramp to 1 over 500;
- `bootstrap_discount=1` throughout. So the predictor learns the bootstrapped chain while the model trains exactly as `no_sg`.

It is the paired control for `probe_warmup_v4`, whose discount followed the injection, so its warm-up fitted local-only targets. Seeds 8 and 9 stopped at about batch 4480 (the session ended), both still on the plateau.

**Result.**
- **1/10 solved** (s0 at 2756), against `probe_cuts_v4` 4/10, `no_sg` 5/9 and centred 6/6.
- It fails on every seed that `no_sg` solves after batch 1000 (s2, s4, s6, s7). During the warm-up the model *is* `no_sg`, so injecting the warmed-up ĝ actively stopped solves that would otherwise have happened.

Per-phase means over seeds. "Cut-target episode-specific share" is `sg/target_centred_frac`, the share of the cut targets' energy that differs between episodes:

| Batches | Episode-specific share: `cuts_warmboot` | Episode-specific share: `cuts` | Episode-specific share: centred | `cuts_warmboot` `cos` / `cos_centred` |
|---|---|---|---|---|
| 100–500 | 0.60 | 0.64 | 0.75 | 0.74 / 0.55 |
| 500–1000 (warmboot: no injection) | **0.40** | 0.42 | 0.78 | 0.65 / 0.51 |
| 1000–1500 | 0.23 | 0.30 | 0.78 | 0.63 / 0.43 |
| 1500–2500 | 0.33 | 0.34 | 0.85 | 0.70 / 0.56 |

**Conclusions.**
- **At 5 cuts the bootstrap chain produces the shared part by itself, with no injection into the model.**
  - During the warm-up the model is untouched (`no_sg`), so the true gradient at the cuts is the `no_sg` one, almost all cue-dependent on the c50 oracles.
  - Yet the bootstrapped targets fall from 60% to 40% episode-specific, exactly as in `probe_cuts_v4`, where injection is on.
  - So the feedback through the model isn't what contaminates the targets at c50. The predictor–target loop does.
- **This is the classic TD fixed-point error under function approximation.**
  - TD with a function approximator converges to the fixed point of the *projected* Bellman operator, not the truth.
  - Its error is bounded by the best approximation error times a factor that grows as the discount approaches 1 (Tsitsiklis & Van Roy, 1997).
  - Here the predictor can barely represent the cue-dependent part: the states at the cuts are ~1% apart. Its projection keeps the shared part, and with discount 1 over 5 links the error compounds. At 2 cuts (c11) the compounding was mild.
  - A longer warm-up just lets the chain converge further to that biased fixed point, so injection then delivers a well-fitted shared push. That's why warmboot is worse than plain cuts.
  - *Confirmed and sharpened by the oracle (below): the chain does not compound gradually; the cue credit fails to enter it at the first link.*
- **Why centring works at c50:** with centring, the bootstrapped part of every target is the backprop of the *centred* ĝ. So no shared component ever enters the chain, and the targets stay 75–85% episode-specific. Centring removes the mean from the bootstrap as well as from the injection.

**Implications.**
- The root constraint is **representability: cue separation in the state at the cuts.** It sets the size of the predictor's approximation error, and the chain amplifies that error.
- That makes the gate-initialisation idea (start memory retention near 0.9) directly relevant. At the current initialisation retention is about 0.59 per chunk, so the cue is about 0.59¹⁰ ≈ 0.005 of its written size by the junction.
- A discount below 1 shrinks the compounding, at the cost of long-range credit.

**Oracle confirmation** (`probe_cuts_warmboot_v4` s2, batches 0–1000, i.e. all inside the warm-up: nothing injected; `results/sg_ground_truth/probe_cuts_warmboot_v4_s2.json`). There are 11 chunk starts; at `detach_every=2` the cuts are 2, 4, 6, 8 and 10. Position 10 starts the last window, so its target is exact.

| Batch | True gradient G cue fraction (positions 1–9) | Target T cue fraction (positions 1–9) | cos(T, G) (positions 1–9) | Position 10 (exact target): T / ĝ cue fraction | State cue separation |
|---|---|---|---|---|---|
| 250 | 0.87–0.91 | ≤ 0.007 | 0.09–0.29 | 0.93 / 0.004 | 0.012–0.030 |
| 500 | 0.99–1.00 | ≤ 0.0005 | ≈ 0 (−0.007 to 0.03) | 1.00 / 0.0005 | 0.011–0.029 |
| 1000 | 0.999 | ≤ 0.0002 | ≈ 0 | 1.00 / 0.0006 | 0.011–0.027 |

- **The truth is entirely cue-dependent at every cut, and entirely from beyond the window** (F fraction ≈ 1). **The bootstrapped targets are entirely shared** and, from batch 500, orthogonal to the truth.
- **The break is at the first link, not gradual compounding.**
  - At position 10 the target is exact and 93–100% cue-dependent, but ĝ there is ≤ 0.4% cue-dependent, about 0.3–0.6× the truth's size, and all shared.
  - Cut 8's target bootstraps from that ĝ, so no cue credit ever enters the chain. Every earlier target inherits only the shared part.
- **Likely why position 10 can't be fit:** one predictor serves 5 cut positions whose states are about 2–3% apart in cue (and similar across positions). Only position 10 has a cue-dependent target; positions 2–8 have shared, bootstrapped ones. Aliased across positions, the MSE-optimal output is close to their common shared part.
  - This is the TD-aliasing/projection picture: position aliasing between the cuts (not W_0, which `train_rows="cuts"` already removed) plus weak cue separation.
  - It points to a chunk-position input, alongside better cue separation (the retention initialisation).

### 2026-12-10 — Memory-conditioned probes: the first link now works, but injection still erases the cue (shrinkage imbalance)

**Change.** `SyntheticGradientConfig.probe_memory_conditioning`: a `MemoryConditioning` block runs before `probe_proj`, so the probes can depend on what is in the memory:

    z = z + CrossAttn(LN z, [null; context])     (if probe_context)
    z = z + read_out(M_h(query(LN z)))           (differentiable in the query, not in h)
    z = z + SelfAttn(LN z)
    z = z + FFN(LN z)

- The rest of the predictor is unchanged.
- Tests (31 pass): the config joins the parametrised zero-start, no-leak and checkpoint tests, plus `test_memory_conditioning_makes_probes_depend_on_the_memory`.
- Arm `probe_memcond_cuts_v4`: `probe_context=True`, `probe_memory_conditioning=True`, `train_rows="cuts"`. It runs in both `experiments/xmaze_sg_sweep.py` (indices 180–199) and `experiments/xmaze_c50.py`.

**Results.**

| Setting | `probe_memcond_cuts_v4` | `probe_cuts_v4` | Others |
|---|---|---|---|
| Corridor 11, 20 seeds (cutoff 0.025) | 20/20, median **395** | 20/20, median 424 | centred 319, `bptt` 343 |
| Corridor 50, 10 seeds (cutoff 0.006) | 4/10 (s0, s5, s8, s9), median 2356 | 4/10, median 3083 | `no_sg` 5/9, centred 6/6 |

- On corridor 11 it is faster than cuts on 13 of 20 paired seeds. The median paired difference is −29 batches: small, not significant.
- On corridor 50 it still fails the seeds `no_sg` solves (2, 4, 6, 7).

**Oracle, c50 s2** (`results/sg_ground_truth/probe_memcond_cuts_v4_s2.json`, injection on from the start), against the warmboot run:

| Batch | Position 10: target / ĝ cue fraction | cos(ĝ, G) at position 10 | Cuts 2–8: target cue fraction (max), cos(T, G) (mean) | Cue separation at position 10 | Write lr gate (mean) |
|---|---|---|---|---|---|
| 250 | 0.94 / **0.49** | **0.68** | 0.39, **0.32** | 0.049 | 0.33 |
| 500 | 1.00 / **0.71** | **0.63** | 0.68, **0.34** | 0.036 | 0.28 |
| 1000 | 1.00 / 0.0005 | 0.005 | 0.001, 0.003 | 0.012 | 0.13 |
| 1500 | 1.00 / 0.0000 | ≈ 0 | 0.000, 0.001 | 0.003 | 0.15 |
| *warmboot (no injection), 500–1000* | *1.00 / ≤ 0.0006* | *≈ 0* | *≤ 0.0004, ≈ 0* | *0.027–0.029* | *0.58–0.61* |

- **Memory conditioning fixes the first link.** ĝ at the exact last cut is 49–71% cue-dependent, and cue credit enters the chain: the earlier cuts' targets are now positively aligned with the truth. Without it, nothing cue-dependent ever entered.
- **Then the old mechanism takes over.** The write lr gate falls from 0.33 to 0.13 while retention rises from 0.75 to 0.95. Cue separation collapses about 16×, from 0.049 to 0.003. Once the cue is gone from the state, ĝ loses its cue part everywhere. In the warmboot run (no injection) the write lr *rises* to 0.6 under the task gradient. So the injection is what turns the write down, as on c11 s4.

**Interpretation: shrinkage imbalance** (hypothesis; seed 2, position 10, batch 250).
- ĝ ≈ **all of the target's shared part, plus about 28% of its cue part.**
  - In units of |G|, the shared amplitude is ĝ ≈ 0.28 against the target's 0.24. The cue amplitude is ĝ ≈ 0.27 against the target's 0.97.
- This is what MSE regression does when the input only weakly reveals the cue. The conditional mean keeps the shared part and shrinks the uncertain, cue-dependent part.
- So the injected push has roughly the true shared part (a small, real "write less" signal), but only a fraction of the "write the cue" signal that outweighs it in true BPTT. The balance tips, the write is turned down, the cue is erased, and the predictor's input loses the cue. A self-reinforcing collapse.
- Centring works because it removes the shared part, which restores the balance.

**Proposed general fix: balanced injection.**
- Inject ĝ_c + ρ·ḡ, where ḡ is ĝ's batch mean at the cut's position and ĝ_c = ĝ − ḡ.
- ρ = an EMA, per position, of ⟨ĝ_c, T_c⟩ / ‖T_c‖²: the fraction of the target's episode-specific part that ĝ captures, clipped to [0, 1].
- This scales the shared part down by the same factor as the episode-specific part is shrunk, so ĝ keeps the targets' shared:specific ratio.
- It is centring when nothing episode-specific is captured (ρ = 0), and plain injection when it all is (ρ = 1). No assumption that the true mean is 0.
- The bootstrapped part follows it (discount = injection), as with centring.

### 2026-12-10 — Balanced injection: c50 9/10; the oracle shows cue credit reaching every cut and the write turned up

**Change.** `SyntheticGradientConfig.inject_balanced` (an alternative to `inject_centred`; setting both is rejected):
- **Injection:** ĝ_c + ρ[pos]·ḡ. The bootstrapped part uses the same ĝ.
- **ρ:** a per-position buffer, starting at 0 (so the run begins centred).
  - Each batch, `predictor_loss` accumulates ⟨ĝ_c, T_c⟩ and ‖T_c‖² over the cut rows.
  - `end_batch` updates ρ ← 0.95ρ + 0.05·clamp(num/den, 0, 1).
  - ρ is checkpointed and logged as `sg/balance_rho`.
- `centre_per_position` is factored out and shared with the alignment metrics.
- **Tests:** 33 pass. They check:
  - ρ = 0 gives centred, ρ = 1 gives plain, and ρ = 0.25 scales only the shared part;
  - the estimate is 1 when ĝ = T, 0.3 for 30% of the specific part, and 0 for the shared part only.

**Arms** (all on top of `probe_memcond_cuts_v4`):
- `probe_memcond_balanced_v4`
- `probe_memcond_balanced_warm_v4`: bootstrapping on and injection off for a warm-up, then a ramp.
  - c50: warm-up 1000, ramp 500. c11: warm-up 200, ramp 100.
  - Indices: c11 sweep 200–219 / 220–239. c50 balanced = 9 + 11·seed, warm = 10 + 11·seed.

**Results.**

| Setting | balanced | balanced + warm | memcond_cuts | centred (no memcond) | others |
|---|---|---|---|---|---|
| Corridor 11, 20 seeds (cutoff 0.025) | 20/20, median **348** | 20/20, median 388 | 20/20, 395 | 20/20, 319 | `bptt` 343, `no_sg` 648 |
| Corridor 50, 10 seeds (cutoff 0.006) | **9/10** (all but s3), median 2206 | 4/10 (s0, s2, s4, s7), median 2456 | 4/10, 2356 | 6/6 (s0–5), 2316 | `bptt` 8/8 971, `no_sg` 5/9 3232 |

- **c11, paired by seed:**
  - balanced is faster than memcond_cuts on 16/20 (median −48 batches);
  - it is slower than centred on 15/20 (median +24);
  - the warm start is slower than balanced on 18/20 (median +40).
- **c50:**
  - balanced solves every seed that `no_sg` solves, plus 1, 5, 8 and 9. Its only failure, s3, is also a `no_sg` failure, but centred solved it (3251).
  - On the six seeds shared with centred: balanced is faster on s1 (2814 vs 4628), s2 (978 vs 1818) and s4; about equal on s0; slower on s5; and fails s3.
  - So balanced is **at least as good as centring** here, but not yet shown to be better. The clean control, memcond_cuts + centred, has not been run.
  - Still about 2.3× slower than `bptt`.
- **ρ (`sg/balance_rho`, mean over the cut rows):**
  - c50 balanced: median 0.41 at batch 100, then 0.56–0.60 at 250–500, 0.42 at 1000, and 0.60 → 0.71 later. Per seed, from 0.04 to 0.87. s6 sat low (0.04–0.33) and still solved, at 4132.
  - c11: 0.35 at batch 50, 0.74 at 200, then 0.5–0.6.
  - So ρ settles well away from both 0 (centred) and 1 (plain). ρ does not predict which seeds fail: s3 had about 0.5.
- **Warm start hurts on c50 again** (4/10, as warmboot 1/10 did before). Before injection begins, ρ is already 0.4–0.6, so calibration was not the bottleneck. The likely cost is 1000 batches of `no_sg`-like dynamics during the warm-up.

**Oracle, c50 s2** (`results/sg_ground_truth/probe_memcond_balanced_v4_s2.json`; this run solved at 978). Each cell is ĝ cue fraction / cos(ĝ, G):

| Batch | Gates (retention / write lr) | Cue separation (position 2) | Position 2 | Position 4 | Position 6 | Position 8 | Position 10 |
|---|---|---|---|---|---|---|---|
| 250 | 0.78 / 0.34 | 0.010 | 0.04 / 0.00 | 0.12 / −0.01 | 0.40 / 0.03 | 0.42 / 0.10 | 0.58 / **0.76** |
| 500 | 0.83 / 0.38 | 0.007 | 0.55 / **0.38** | 0.90 / **0.55** | 0.92 / **0.63** | 0.94 / **0.51** | 0.91 / **0.70** |
| 1000 | 0.92 / **0.59** | **0.198** | 0.61 / 0.18 | 0.67 / 0.23 | 0.64 / 0.30 | 0.57 / 0.30 | 0.57 / 0.65 |
| 1500 | 0.94 / 0.52 | 0.109 | 0.62 / 0.49 | 0.72 / 0.57 | 0.78 / 0.62 | 0.83 / 0.68 | 0.75 / 0.71 |
| *memcond_cuts s2, 1000* | *0.87 / 0.11* | *0.003* | *0.00 / −0.01* | *0.00 / −0.01* | *0.00 / 0.00* | *0.00 / 0.00* | *0.00 / 0.01* |

- **The chain now carries credit end to end.** By batch 500, ĝ at every cut is 55–94% cue-dependent and positively aligned with the true gradient, cos 0.38–0.70. Before this, nothing beyond the last cut ever exceeded cos 0.23.
- **The write gate goes the other way.** The write lr rises from 0.34 to 0.59 rather than falling from 0.33 to 0.13, and cue separation grows about 20× (0.010 → 0.198) rather than collapsing. This confirms the shrinkage-imbalance hypothesis for this seed: with the shared push scaled to match what ĝ captures, the "write the cue" signal outweighs the "write less" one.

### 2026-12-10 — Full-predictor divergence: ĝ points against the state; injecting it orthogonally to the state fixes it (0/10 diverge, from 9/10)

**Question.** The full predictor still crashed (v2/v3: 3/5 on c50). Is it a scaling problem, and does it still happen after the v4 fixes?

**Reproduction.**
- `full_v4` on c50: `SyntheticGradientConfig(predictor="full")`, defaults otherwise.
- **9/10 diverge** (non-finite loss at batches 986–4491). Only s0 survives (it solved at 1336).

**Method.** New committed tool `experiments/sg_write_trace.py`:
- It replays a c50 arm deterministically, with wandb off. Its losses match the wandb run exactly.
- Per batch it records:
  - the write gates;
  - the inner after/before ratio;
  - state norms;
  - the gradient norm per parameter group, from the window loss and from the injected surrogate separately;
  - cos(ĝ, h) at injection, and the share of ĝ entries at the clamp.
- Traces in `results/sg_write_trace/`.

**Result: the failure path, full_v4 s2/s3** (`probe_v4` s2 for reference). Each cell is s2 / s3; ranges are over the last ~200 batches before the crash.

| | full s2 / s3 | probe s2 |
|---|---|---|
| Momentum retention s_ret | **0.999 / 0.998** | 0.66–0.83 |
| Memory retention m_ret | **0.01** / **0.999** | 0.70–0.77 |
| cos(ĝ, h) at injection | **−0.12 to −0.15 / −0.1 to −0.2** | ≈ 0 (±0.004) |
| ĝ entries at the ±5 clamp | 50% / 50–99% | ~1% |
| Injected / task gradient norm on the retention gates | 10³–10⁴ / 10⁴–10⁶ | 30–700 |
| Memory-state norm | 2 → 12, then 92 / 8 → 11, then 10⁵ | 1.2–2.6 |
| Inner after/before ratio | < 1 until the last ~10 batches / **> 1 from batch ~800** | 0.8–0.99 |

- **The chain of events:**
  1. The full predictor learns a ĝ that **points against the state h**. A cosine of −0.1 to −0.2 is very large in 16.7k dimensions.
  2. The surrogate ⟨h, ĝ⟩ is linear in h, so injecting this ĝ rewards growing the memory (Lesson 1, the 2026-12-02 failure in a new form).
  3. The retention gates take the push, since the injected gradient on them is 10³× or more the task gradient. Momentum retention goes to 1 and memory retention to 0 or 1. Either way the memory becomes an undamped integrator, and its norm grows.
  4. That grows the inner-loop curvature until writes overshoot (the 2026-12-03 mechanism), and the run diverges.
- **The bootstrapping makes it self-reinforcing.**
  - With retention at 1, the window Jacobian has eigenvalues ≥ 1. The target recursion T_k = local + Jᵀĝ_{k+1} then has no contraction: targets climb to 10–25× `g_scale` and ĝ sits at the clamp.
  - In TD terms, discount × spectral radius ≥ 1. The predictor drives the model into the regime where its own targets diverge.
- **So "scaling" is the symptom, not the cause.** `g_scale` lags escalating targets (it can rise only about 1% per batch), and ĝ saturates. But the per-position `g_scale` of v2 never stopped it. The cause is a **direction**: a component of ĝ along h, which nothing in the true gradient bounds.
- The probe predictor is immune because its ĝ lies in the range of the read Jacobian through the output norm. That gives cos(ĝ, h) ≈ 0 with no explicit constraint (Lesson 6). Its injected gradient on the gates is also large (30–700× the task's), so gate dominance alone is not enough: the direction is what matters.

**Candidate fixes**, replayed on s2 and s3 to 2300 batches (both crash at ~2070 without a fix):

| Fix | Diverged | Gates m / s / lr (late) | Inner ratio | Memory norm |
|---|---|---|---|---|
| `gate_grads="block"` | 0/2 by 2300 | 0.97–0.98 / 0.95–0.98 / 0.5–0.8 | **1.2–1.9 for 1000+ batches** (writes overshoot) | 9–10 |
| **ĝ ⟂ h, per tensor** | 0/2 by 2300 | 0.14–0.72 / 0.2–0.88 / 0.5–0.96 | 0.7–0.99 (descent) | 0.5–2.3 |

- Blocking stops the gate push, but the task loss alone still drives retention towards 1. The surrogate still grows the state through every other parameter, so the run stays marginal.
- The projection removes the push at its source.

**Change.** `SyntheticGradientConfig.inject_orthogonal`:
- At injection, each state tensor's ĝ has its per-sample component along that tensor removed: `without_component_along(g, h) = g − (⟨g, h⟩/‖h‖²) h`.
- The injected gradient can rotate the state but not change its size to first order.
- It applies after centring/balancing, and the bootstrapped part follows it (as with centring). The predictor's training is unchanged.
- New metric `sg/cos_state`: cos(ĝ, h) on boundary rows, before the projection.
- Tests: 35 pass. They include `test_orthogonal_injection_removes_only_the_component_along_the_state[full|probe]`, which checks that ⟨injected, h⟩ = 0 per sample and tensor, and that what was removed is a multiple of h.
- The test helper `injected_gradient` now differentiates with respect to independent state leaves (a boundary state), so each gradient is that tensor's own ĝ.

**Result: c50, 10 seeds × 5000 batches.**

| Arm | Diverged | Solved and held (final loss < 0.006) | `sg/cos_state` (run mean) |
|---|---|---|---|
| `full_v4` | **9/10** | 1 (s0; s1 crossed at 4367, then diverged at 4491) | — |
| `full_orth_v4` | **0/10** | 1 (s3, at 4986) | −0.02 to −0.075 on every seed |
| `no_sg` | 0/9 | 4 (s0, s2, s4, s7) | — |

- **Stability is solved.** Max `state_in` is 0.009–0.04, against 0.5–10²³ before.
- **The full predictor is still harmful.** It fails the seeds `no_sg` solves.
  - It carries no cue credit (2026-12-09), so all it injects is a shared push, now without its growth component.
  - It still *learns* the anti-aligned direction (`cos_state` < 0 on every seed); the projection only stops it being injected.
  - The probe fixes that made SG useful (cut rows, memory conditioning, balanced injection) were never applied to the full predictor. With no cue part, balanced injection would reduce to centring, so at best the full predictor would match `no_sg`.

### 2026-12-10 — Why the full predictor carries almost no cue: it sees the cue, but as a tiny input direction it never amplifies

**Method.** A replay of `full_orth_v4` s0 (c50, batches 0–1200), looking inside the predictor at injection. The two cues give two groups of identical rows, so between-cue separation is measured at the input h, the hidden pre-activation z, the GELU output, and ĝ. Separation = ‖mean_A − mean_B‖ / RMS.

| Batches | h separation | z / activation separation | ĝ separation | Hidden units with z < −3 |
|---|---|---|---|---|
| 150–900 | 0.04–0.08 | 0.003–0.09 | 0.002–0.05 | 0–44% (the layer is alive) |
| 1050–1200 | 0.10–0.24 | 0.08–0.25 | 0.05–0.24 | 0–27% |

- **The cue does reach the output.** It passes through at about 0.3–1× its input separation, so 1e-5 to 3e-3 of ĝ's energy is cue-dependent. That matches the oracle's `cue_frac_H` for `full_v4_c11_d1_s4`, 0 to 2.7e-3. Earlier entries' "0% cue-dependent" should read "under 0.3%".
- **The problem is gain.** The cue is 0.01–0.6% of the input energy, but 80–100% of the target's (`cue_frac_G`). Fitting it needs a 20–100× larger gain on one direction among 16.7k than on the shared directions.
- **Why that gain isn't learnt:**
  - the first layer's gradient (error ⊗ h) gives a direction a share of the learning signal in proportion to its input energy;
  - with no position input, the 32 hidden units fit the per-position shared targets, because h varies far more across positions and over training than across cues;
  - MSE shrinks the barely visible part towards the conditional mean (the shrinkage of the balanced-injection entry).
- **Contrast with the memory-conditioned probe.** It sees the memory through reads M_h(q) and the output norm: the model's own retrieval function, trained to make the cue retrievable, with the shared magnitude normalised away. That view amplifies the cue, hence 49–71% cue-dependent ĝ at the last cut.
- **`full_v3_s1`'s `cue_frac_H` ≈ 1e-15** (positions 6 and 10, from batch 1500) is not typical. It follows an escalation burst at batch 1000 (`H_over_G` 48). Outputs identical to machine precision suggest the hidden layer went dead for those inputs in that run (unverified).
- **Untested idea:** centre the full predictor's input per chunk position over the batch. On c50 the remainder is almost exactly the cue. But it is a batch statistic, and input normalisation was removed earlier for stability. *Tested in the next entry.*

### 2026-12-10 — Centring the full predictor's input: cue fit 0.14 → 0.58; with balanced injection 7/10 held on c50

**Change.** New option `full_centre_input` (full predictor only). The predictor reads h minus the mean of h over batch rows at the same chunk position (`centre_per_position`), both when it injects and when it trains. Shared targets can then only come from the output bias. A test checks that a per-position offset added to every row leaves the injected ĝ unchanged. Arms (c50, `detach_every=2`, 10 seeds, 5000 batches):
- `full_cin_v4`: full + `inject_orthogonal` + centred input;
- `full_cin_bal_v4`: the same + `train_rows="cuts"` + `inject_balanced`.

**Results.** cos_centred is the cosine of ĝ against the per-position-centred target (the cue fit), averaged over batches 0–500, 500–1500 and 1500–5000. "Held" means the final 100-batch mean is under 0.006. There were no crashes or non-finite losses.

| Arm | Held | Reached the cutoff (incl. lost) | Median batch reached | cos_centred early / mid / late |
|---|---|---|---|---|
| full_orth_v4 | 0/10* | 2 | — | 0.14 / 0.27 / 0.34 |
| **full_cin_v4** | 2/10 | 7 | 1740 | 0.51 / 0.60 / 0.61 |
| **full_cin_bal_v4** | **7/10** | 9 | 1330 | 0.58 / 0.58 / 0.70 |
| probe_memcond_balanced_v4 | 9/10 | 9 | 2210 | 0.70 / 0.71 / 0.78 |
| no_sg | 4/9 | 5 | 3230 | — |

\*The earlier entry's count of 1 (s3) used a looser end criterion; by this script's final-100-batch mean, s3 ends at 0.008.

- **Centring fixes the cue fit.** The early cue fit is four times higher (0.14 → 0.51–0.58), and it is close to the probe predictor's. This confirms the previous entry's diagnosis: the cue was visible but drowned out by the shared, per-position variation in h. Once that variation is subtracted, the cue is the whole input.
- **Cue fit alone is not enough.** `full_cin_v4` reaches the cutoff on 7/10 seeds but keeps it on only 2: five seeds solve and then lose it. That fits the shrinkage problem the balanced-injection entry found. The centred predictor still has an uncentred output bias that carries the shared part at full weight, while MSE shrinks the cue part.
- **Balanced injection completes it.** With balanced injection, 7/10 held and 9/10 reached the cutoff. It reaches the cutoff the fastest of all arms (median 1330, against 2210 for the probe). It holds slightly less often than the probe (7 against 9) and beats `no_sg` (4/9).
- **Caveats:**
  - The batch-mean subtraction is a batch statistic. On c50 there are two episodes in equal shares, so the remainder is exactly the cue. With many different episodes per batch, or batch size 1, it would remove less (or everything).
  - The full predictor still has about 1.07M parameters for an 8.4k-parameter memory. Centring makes it a working small-memory baseline, not a scalable one.

### 2026-12-11 — Does the forget gate erase the cue? Only for the first ~50 batches; after that, decay raises the cue's share

**Question.** The retention gate m = sigmoid(Linear(x)) decays the whole memory every chunk, whether or not anything new is being written. In a corridor of repeated observations, does that lower the cue's SNR before the junction?

**Method.** `experiments/retention_trace.py` replays a c50 run deterministically (any arm, `no_sg` included). At each training write, it records the gates m, s and lr (per token and per cue in snapshots), and two quantities about the memory weights:
- `sep`: ‖M_A − M_B‖ / RMS(M) after the write, where A and B are the two cues' memories. This is the cue's share of the memory. Uniform decay leaves it unchanged, because the read is RMS-normalised; content shared by both cues and written on top lowers it.
- `new`: ‖M_after − m·M_before‖ / ‖M_after‖, the size of the write relative to the memory.

Runs: one held and one failed seed each of `no_sg` (s0, s1), `probe_memcond_balanced_v4` (s0, s3) and `full_cin_bal_v4` (s0, s2). Write index w0 is the cue chunk and w9 the last written chunk. *(Correction, 2026-12-12: this said w9 was the junction. An episode is 51 steps, so the junction is step 50, alone in chunk 10. Chunk 10 is read, using the state after w9, but never written. "Junction" in the gate tables below means w9, the state the junction reads.)*

**Gates.**

| Run | Held | Corridor m | ∏ m over w1–w9 | s (corridor) | lr |
|---|---|---|---|---|---|
| no_sg s0 | yes | 0.84–0.88 | 0.23 | 0.3 | 0.20 |
| no_sg s1 | no | 0.82–0.86 | 0.24 | 0.1 | 0.16 → 0.044 |
| probe s0 | yes | 0.92–0.95 | 0.52 | 0.4–0.5 | 0.22 |
| probe s3 | no | 0.67–0.80 | 0.05–0.10 | 0.2–0.4 | 0.25 → 0.8 |
| full_cin_bal s0 | yes | 0.72–0.83 | 0.12 | 0.92–0.96 | 0.75 |
| full_cin_bal s2 | no (solved 1500–2400, then lost) | 0.25–0.6, then 0.02–0.2 | 10⁻³ → 10⁻⁸ | 0.6 → 0.1 | 0.8–0.96 |

- m starts at about 0.3 per chunk and rises to 0.8–0.9 within about 100 batches in every run, with or without SG. It never gets close to 1.
- The gate does depend on content: it repeats with the 3-token pattern within a step, the cue token gets its own value, and it dips at the junction chunk. But it cannot depend on novelty, because it sees only x and not the memory or the inner error.

**The cue's share of the memory.**

| Run | sep at w0 → w9 (after batch 1000) | new per corridor write (after batch 1000) |
|---|---|---|
| no_sg s0 (held) | 0.015–0.019 → 0.05–0.08 | 0.03–0.09 |
| probe s0 (held) | 0.017–0.020 → 0.14–0.34 | 0.03–0.05 |
| full_cin_bal s0 (held) | 0.15–0.29 → 0.25–0.60 | 0.15–0.30 |
| no_sg s1 (failed) | 0.004–0.010, flat | about 0.01 |
| probe s3 (failed) | 0.02–0.03 → peak about 0.065 at w6 → 0.03–0.06 | rising to 0.20–0.31 at w7–w9 |
| full_cin_bal s2 (failed, batch 4750) | 0.77 → 0.09 | 0.6–1.0 |

- **Phase 1 (batches 0 to about 50) matches the hypothesis.** With m ≈ 0.3, each corridor write is 60–77% of the memory, and sep falls about 14× from the cue chunk to the junction (0.064 → 0.0046). The decay erases the corridor mapping and the next write restores it.
- **After about 100 batches it reverses.** In every held run, sep *rises* along the corridor: 4× (no_sg), 8–17× (probe), 1.5–2× (full_cin_bal). The corridor writes are small (3–5% of the memory for no_sg and probe), so the corridor is learnt and the error-driven writes have shrunk.
- **Likely mechanism (inferred, not measured):** the decay acts on the shared bulk of the memory: the learnt initial state W_0 and earlier shared writes. The cue difference is topped up each chunk by the momentum (s) and by writes that depend on the memory. The shared part shrinks faster than the cue difference, so the decay works like the per-position centring of the full predictor's input: it removes the shared baseline.
- **The failed runs fail through the write, not through m:**
  - no_sg s1 has normal m, but its lr and s collapse, so the cue barely enters (sep 0.004 at the cue chunk, against 0.015 in s0).
  - In probe s3, late corridor writes grow (20–31% of the memory) and overwrite the cue, so sep peaks mid-corridor.
  - In full_cin_bal s2, m collapses and every write replaces most of the memory. That run did solve between batches 1500 and 2400 with ∏m ≈ 10⁻³: the cue was carried by the memory-dependent writes, not retained, and that regime did not last.
- full_cin_bal s0 uses a different route from probe s0: s ≈ 0.95 makes the momentum an integrator that re-adds the cue chunk's write, together with lower m and larger writes.

**Per-token heatmap at batch 4750** (`results/retention_trace/gates_b4750.png`, made with `--heatmap`). The clearest content response is in the write lr, not the retention: the cue's observation token gets a spike in the write lr.

| Run | lr at the cue token (A / B) | Mean corridor lr |
|---|---|---|
| no_sg s0 (held) | 0.89 / 0.63 | 0.20 |
| probe s0 (held) | 0.77 / 0.94 | 0.24 |
| full_cin_bal s0 (held) | 0.96 / 0.99 | 0.74 |
| no_sg s1 (failed) | 0.04 / 0.08 | 0.04 |
| probe s3 (failed) | 0.84 / 0.90 | 0.83 |
| full_cin_bal s2 (failed) | 0.73 / 0.88 | 0.74 |

- In the two cleanest held runs, the cue is written 3–4× harder than the corridor.
- In the failed runs, either nothing is written (no_sg s1), or the corridor is written as hard as the cue.
- full_cin_bal s0 is the exception: it has only a 1.3× contrast, and keeps the cue through s ≈ 0.95 instead.
- **Correction: the cue-token spike is not learnt.** It is present at batch 0: seed 0 initialises with lr 0.88 / 1.0 at the cue token, against 0.34 in the corridor. What training did in no_sg s0 was halve the corridor lr (0.34 → 0.18).
  - The initial cue-token lr does not predict `no_sg` success over seeds 0–9. The held seeds 0, 2, 4 and 7 start at (0.88, 1.0), (0.2, 0.22), (0.1, 0.79) and (0.42, 0.69). Three of the five failures start high: s3 (0.95, 0.93), s5 (0.9, 0.96) and s8 (0.92, 0.89).
  - **How the gates train at all under truncation** (`detach_every=2`, windows of chunks (0,1), (2,3), …, (10)): they are shared Linear maps applied at every token. Their only task gradient comes from writes read inside the same window, i.e. a chunk-j write read at chunk j+1. That is one chunk of credit, and only for the first chunk of each window. The junction loss never reaches the cue's write. The cue gets into memory through the inner write rule, which needs no outer gradient; the outer loss only has to learn to read it.

**Full BPTT reference** (`bptt` s0, s1; both held by about batch 1000):
- **Full gradients don't drive m to 1.** Corridor m is 0.93–0.94 for s0 and 0.77–0.84 for s1 (∏m 0.42 and 0.10). s is 0.3–0.6.
- **The cue's share still rises along the corridor:** 0.03 → 0.34 for s0 and 0.028 → 0.24 for s1. Corridor writes are 2–12% of the memory.
- **The cue-token lr does not have to be high.** bptt s1 starts at (0.48, 0.34) and ends at (0.30, 0.19), below its corridor lr of 0.44, and still solves at full-BPTT speed. With full credit, a weak initial cue write and moderate forgetting are both fine. The same seed under `no_sg` fails, with all lr gates pushed to about 0.05.

**Conclusions.**
1. Uniform forgetting is not what limits the cue's SNR on c50 after the first ~100 batches. Higher retention would probably also keep more of the shared W_0, which could *lower* sep. Initialising m near 1 is therefore not obviously a fix, and it should be tested before assuming it helps.
2. What differs between held and failed runs is how strongly the cue is written (sep at w0) and whether later writes stay small. The write lr and the write size matter more than m.
3. The early phase does show the churn mechanism, and the SG's first credit arrives then. Whether a surprise-aware gate helps by shortening that phase is open.

### 2026-12-11 — Initialising the retention gate at 0.95: `no_sg` 10/10 held on c50 (from 4/9); with SG, 10/10 at full-BPTT speed

**Question.** Truncation gives the gates only one chunk of credit (previous entry), so they cannot learn the slow timescale the cue needs. Does setting that timescale in the initialisation instead help, and does it help the SG arms too?

**Method.** `DTi_Config.gate_init` sets a gate's bias to logit(v), leaving its weights at their default init (`set_gate_init`, `tests/test_gate_init.py`). New c50 arms `<base>_<gate><value>`, 10 seeds × 5000 batches each:
- `no_sg` with m = 0.95, m = 0.99, s = 0.9, and lr = 0.1;
- `probe_memcond_balanced_v4` and `full_cin_bal_v4` with m = 0.95.

The default init has bias 0 and gives m ≈ 0.3 at the start. "Held" means the final 100-batch mean loss is < 0.006. Solve batch means the rolling-50 mean first falls below 0.006. All 60 runs completed, with no crashes or non-finite values.

| Arm | Held | Median solve batch | Seeds that failed |
|---|---|---|---|
| `bptt` (reference, 8 seeds) | 8/8 | 971 | — |
| `no_sg` (9 seeds) | 4/9 | 3232 | 1, 3, 5, 6, 8 |
| `no_sg_m95` | **10/10** | 1820 | — |
| `no_sg_m99` | **10/10** | 1950 | — |
| `no_sg_s90` | **10/10** | 2590 | — |
| `no_sg_lr10` | 8/10 | 3900 | 1, 5 |
| `probe_memcond_balanced_v4` | 9/10 | 2206 | 3 |
| `probe_memcond_balanced_v4_m95` | **10/10** | **997** | — |
| `full_cin_bal_v4` | 7/10 | 1330 | 2, 5, 8 |
| `full_cin_bal_v4_m95` | **10/10** | **972** | — |

- Biasing retention up fixes truncation on its own. m = 0.95 or 0.99 on the memory, or s = 0.9 on the momentum, rescues every `no_sg` seed that failed by default. Lowering the initial write lr helps less and is slower.
- With m = 0.95, both SG arms are 10/10 and match full BPTT's median solve batch (997 and 972 against 971). They are about 1.9× faster than `no_sg_m95`. So the SG still supplies credit that truncation lacks, but on c50 that now shows as speed, not as solving at all.
- The full predictor, centred and balanced, is no longer worse than the probe predictor here.

**Traces** (`retention_trace` on `no_sg_m95` s1 and s3, and `probe_memcond_balanced_v4_m95` s3: all three are seeds that fail with the default init):
- **m stays high throughout.** Corridor m is 0.95–0.98 from batch 0 to 5000, drifting slightly *up*. It never falls to the 0.8–0.9 that the default-init runs settle at. ∏m over the corridor is 0.66–0.84, against 0.05–0.52 for default init.
  - The truncated gradient on m is weak, so the initialisation decides where m ends up.
  - 0.95 is inside the range full BPTT chooses (0.77–0.94), so the bias works as a prior and does not override anything the task needs.
- **The early churn phase disappears.** Corridor writes are 2–5% of the memory from batch 0. With the default init they are 60–77% for the first ~50 batches.
- **The write lr no longer collapses.** In `no_sg_m95` s1, the corridor lr stays at 0.21–0.26. The same seed with the default init falls to 0.04 and fails.
- **The hypothesis that high m lowers sep holds for `no_sg`, but it does not matter.**
  - In `no_sg_m95` s1, sep is 0.004–0.009. That is as low as the failed default-init run (0.004–0.010), because the retained W_0 dominates RMS(M). Yet it solves.
  - The cue's share does not need to be large. It needs to be stable over training, so that the readout can learn to decode it.
  - With only 2 distinct episodes per batch, any consistent difference can be decoded.
- **With SG, the cue's share grows.** In `probe_m95` s3, sep at the cue chunk rises from 0.016 to 0.06 by batch 500, and peaks at 0.20 at the junction. So the SG still turns up the cue write.
  - Late corridor writes stay at 3–5%. In the failed default-init s3 they were 20–31% and overwrote the cue.

**Conclusions.**
1. On c50, most of the failure of truncated training was the default gate initialisation. The default retention churns the memory before the gates have learnt anything, and truncation can't then teach the gates the slow timescale. This is the known forget-gate bias / chrono-initialisation result for LSTMs (Gers et al. 2000; Jozefowicz et al. 2015; Tallec & Ollivier 2018), applied here to Titans' retention gates.
2. I refuted my own prediction in the previous entry ("initialising m near 1 is not obviously a fix"). sep was the wrong thing to watch: stability of the memory early in training matters more than the cue's share.
3. **c50 with m = 0.95 no longer separates SG from no SG by solve rate.** For SG to be *necessary* under a good init, the testbed needs to be harder: a longer corridor, `detach_every=1`, or distractors. All the earlier c50 comparisons in this log were made with the default init.

### 2026-12-12 — Cue recall: storage and retrieval in read space. The cue's size in the junction's read separates held from failed runs; its direction doesn't

**Question.** `sep` is a weight-space ratio whose denominator includes the retained W_0, so it can't compare runs with different retention. Measure the cue in the memory's own terms. Is the cue *stored*: does the memory still map the cue's key to the cue's value? Is it *retrieved*: does what the model reads carry it?

**Method.** `retention_trace` now records, per chunk, for the memory state that chunk's reads see (chunk 0 sees W_0, chunk j the state after write j−1):
- **The cue pair.** k_c and v_c are the cue token's key and `v_norm` value at write 0, for cue c. The cue token is the token whose write input differs most between the cues: the cue observation's state token. It differs by 29, against at most 1.4 for any other token. M_c(·) is the raw memory output, averaged over cue c's rows.
- **`store_diff`** = cos(M_A(k) − M_B(k), v_A − v_B), averaged over k ∈ {k_A, k_B}. Both memories are read at the same key, so the measure is 0 for identical memories.
  - Also recorded: `store_own` (own-cue memory against the other cue's) and `store_err` (the inner loss on the cue pair).
- **`read_diff`** = cos(M_A(q_A) − M_B(q_B), v_A − v_B) at the model's own queries, per token.
- **`read_sep`** = RMS(r_A − r_B) / RMS(r) of the `out_norm`-ed reads: the size of the cue difference in what is read, in any direction.
- **Runs.** The 11 runs from the previous two entries were replayed with the new measures. The replay is deterministic, so gates, loss and solve batches match the earlier traces.
- **Heatmap.** `--heatmap … --kind recall` → `results/retention_trace/recall_b4750.png`. The cosines run from green (−1) through white (0) to blue (+1). A third row shows `read_sep` per token on a violet log scale (0.01–2). Chunk 0's `read_sep` is not memory: those reads all see W_0, so they differ only because the cue chunk's queries differ.
- **Checks.**
  - Returns-to-go are 0 in every c50 episode, so they can't leak the cue around the memory.
  - An episode is 51 steps. The junction (step 50) is alone in chunk 10, which is read but never written. See the correction in the 2026-12-11 entry.
  - At the junction, only the return and state tokens are clean, because the junction action token's input is the action and so differs by cue. The decision token is the junction's **state token**.

**The cue's size in the decision token's read** (`read_sep`, by training batch):

| Run | Held | Solve batch | b0 | b250 | b500 | b1000 | b2000 | b4750 |
|---|---|---|---|---|---|---|---|---|
| bptt s0 | yes | 1067 | 0.00 | 0.05 | **1.06** | 0.51 | 0.29 | 0.49 |
| bptt s1 | yes | 1055 | 0.03 | 0.02 | 0.14 | **1.19** | 1.42 | 1.13 |
| probe s0 | yes | 1096 | 0.00 | 0.07 | 0.23 | **0.98** | 0.55 | 0.39 |
| probe m95 s3 | yes | 773 | 0.10 | 0.08 | **1.37** | 0.96 | 0.72 | 0.58 |
| full_cin_bal s0 | yes | 1054 | 0.00 | 0.14 | **1.25** | 0.41 | 0.13 | 0.10 |
| no_sg s0 | yes | 1965 | 0.00 | 0.05 | 0.05 | 0.05 | **0.28** | 0.29 |
| no_sg m95 s3 | yes | 1591 | 0.10 | 0.04 | 0.04 | 0.04 | **0.18** | 0.18 |
| no_sg m95 s1 | yes | 3971 | 0.04 | 0.01 | 0.01 | 0.01 | 0.01 | **0.10** |
| no_sg s1 | no | — | 0.03 | 0.01 | 0.01 | 0.01 | 0.01 | 0.02 |
| probe s3 | no | — | 0.08 | 0.03 | 0.02 | 0.02 | 0.02 | 0.00 |
| full_cin_bal s2 | no (solved, then lost) | 1052 | 0.02 | 0.10 | 1.10 | 1.31 | 0.28 | 0.00 |

- **Every run solves when the cue difference in the decision token's read jumps, and loses it when that difference goes.** full_cin_bal s2 rises to 1.31, then decays to 0 as it unlearns.
- **Runs with long-range credit reach about 1.** That is bptt, probe and full: the cue difference is as large as the read itself.
- **`no_sg` runs solve with 0.10–0.29.** With no gradient to the cue's write, the junction loss can still train the junction's query (q_proj, in the junction's own window) to find a small stored difference. So `no_sg` solves by learning to *retrieve*, and the credit-carrying runs also amplify what is *stored*.
- The failed runs stay at 0.00–0.02 throughout.

**Direction against the cue's value doesn't separate the runs.**
- **Storage.** `store_diff` at the junction state is −0.03 for bptt s0 (held) but 0.47 for no_sg s1 (failed). Every run stores *some* cue-aligned difference at the cue key.
  - `store_err` is 0.5–1.05 throughout. With unit-RMS targets, 1 is the error of predicting zero. So the memory never reconstructs v_cue at k_cue: the writes nudge the memory towards the cue's value without fitting it.
- **Retrieval.** At the decision token, `read_diff` is about 0 in bptt s0, +0.09 in bptt s1, −0.21 in full_cin_bal s0 (all held) and +0.40 in no_sg s1 (failed).
- So what the junction reads differs by cue, but not in the direction of the cue's stored value. The memory is used as a cue-dependent state that the readout decodes in whatever direction the difference lies, not as a key → value lookup of the cue.

**Conclusions.**
1. **What matters is the size of the cue difference in the decision token's read (`read_sep` at chunk 10, state token).** It is the cleanest predictor of held vs failed seen so far, and it rises at the solve batch. Watch it, rather than `sep` or the cosines.
   - Caveat: it is partly a consequence of solving, since the training signal amplifies the read once the cue is used. It is a diagnostic, not yet a cause.
2. **no_sg s1 fails on size, not storage.** It stores the cue in the right direction (cos about 0.5 all the way along the corridor), but the difference is tiny: `read_sep` is 0.01 in every chunk, after the lr collapse. With m = 0.95 the same seed keeps the same tiny size until batch 4000. It solves only when retrieval finds it (0.10).
3. **The key → value cosine measures are not useful diagnostics on this task.** They stay in `retention_trace` for completeness.

### 2026-12-14 — Analysis (no new runs): what balanced injection corrects, and where it stops being valid

**Question.** What exactly does balanced injection correct? Would it still work with many distinct episodes per batch, or with episodes not aligned in time? This entry has derivations only, checked against the code and against the oracle file `results/sg_ground_truth/probe_memcond_cuts_v4_s2.json`.

**Checked: the predictor loss is per sample.**
- `predictor_loss` takes `(pred − target)²` per row and element, before any averaging.
- Both predictors output one ĝ per row. `ProbePredictor` shares its probe tokens across the batch, but the reads, cotangents and Jacobians are per sample.
- Per-sample MSE splits exactly as mean_b ‖ĝ_b − T_b‖² = ‖ḡ − T̄‖² + mean_b ‖ĝ_c,b − T_c,b‖².
- So the shrinkage is not a bug in the loss. The mean term is easy to drive to 0. The centred term needs a cue that is about 1% of the predictor's input.

**Where the push on the gates comes from, in parameter space.**
- Take a parameter θ shared by every episode, with J_b = ∂h_b/∂θ = J̄ + ΔJ_b. At one cut, the surrogate's gradient on θ is exactly

      Σ_b J_bᵀ ĝ_b = B·J̄ᵀḡ  (mean push)  +  Σ_b ΔJ_bᵀ ĝ_c,b  (covariance term)

  The cross terms vanish, because ΔJ_b and ĝ_c,b each sum to 0 over the batch.
- "Write the cue harder" lives in the covariance term. The write lr moves the two cues' memories apart (that is ΔJ), and the true gradient wants them apart.
- With ḡ ≈ T̄, the mean push is about right. What is wrong is the covariance term, shrunk by about ρ. The sign of the total flips when ρ·|covariance| < |mean push| < |covariance|.
- The covariance term scales with ΔJ (the cue separation in the state) *and* with ρ (which falls as the cue gets harder to see). It is roughly quadratic in cue strength, while the mean push doesn't depend on it. That is the self-reinforcing collapse the oracles showed.
- **Balanced injection does not remove the bias.** It scales the *correct* term (the mean) down by the same ρ, so the total is about ρ × the truth, with the right sign. The split that matters is "what the predictor can see" against "what it can't". The batch mean stands in for the first.

**What ρ is.**
- ρ = ⟨ĝ_c, T_c⟩ / ‖T_c‖², per position, on cut rows. It is a regression coefficient (error in ĝ_c orthogonal to T_c doesn't count), not a ratio of the two components' sizes.
- The method never measures the mean part. It assumes ḡ ≈ T̄ *in direction*. The oracle's amplitudes (below) compare sizes only, so that assumption is untested.

**Why scale the mean down, rather than the episode-specific part up (÷ρ).**
- ĝ_c = ρT_c + ε, so ĝ_c/ρ = T_c + ε/ρ. That amplifies the error along with the signal, worst when ρ is small and noisy: early in training, and on failing seeds.
- It would also raise the gain of every bootstrap link (lesson 17).
- Scaling down is bounded: the worst case, ρ = 0, is plain centring.
- It costs little. AdamW normalises the update size of parameters trained mostly by the injection (the write path).
- Untested middle ground: a capped ĝ_c / max(ρ, 0.5).

**Correction to the 2026-12-10 memory-conditioned probes entry.**
- An amplitude in units of |G| is √(energy fraction) × √(E_X / E_G). Square roots, because energies add (the shared and cue parts are orthogonal) but the push on parameters is linear in length.
- Recomputed from the file, at position 10, batch 250 (`cue_frac_T` = `cue_frac_G` = 0.936, `cue_frac_H` = 0.488, `H_over_G` = 0.386):
  - target: shared √0.064 = **0.25** (the entry said 0.24, from the rounded 0.94), cue 0.97;
  - ĝ: shared 0.386·√0.512 = 0.28, cue 0.386·√0.488 = 0.27.
- The conclusion stands. The cue-to-shared length ratio is 3.9 for the target and 1.0 for ĝ.

**Balanced injection relies on c50 having 2 aligned episodes.** The decomposition above holds for any batch; the remedy's proxies don't.
- **Many distinct episodes.**
  - Variation the predictor sees easily (observations, context) counts as episode-specific and is fitted well. It pushes ρ towards 1, even if the memory-carried credit is captured at, say, 0.2. The mean and the easy variation then outweigh that credit again.
  - One scalar ρ can't describe shrinkage that differs by source.
  - Batch statistics couple episodes. At batch size 1 the method breaks: T_c = 0, ρ never moves off 0, and nothing is injected.
- **Misaligned episodes** (cue or decision at different times; variable lengths).
  - ḡ, ρ and `g_scale` are grouped by chunk index, which is then no longer task phase.
  - Per-position `g_scale` mixes very different gradient sizes again: the 2026-12-08 problem.
  - The mean push probably weakens, because J_b is less shared across episodes. The shrinkage of the covariance term remains.
- **Implementation gap.** The SG path uses no padding mask (`EpisodeTrainer.iter` runs every window over the whole batch). With variable lengths, rows whose episode has ended would get ĝ injected, enter ḡ, and train the predictor on zero targets. It doesn't arise on c50, where every episode is 51 steps.

**Proposed general version (untested): a memory-blind baseline.**
- ĝ = b(x) + m(h, x).
  - b sees only what is visible regardless of the memory's contents: time-to-go (known in offline training on whole episodes) and the context tokens.
  - m reads the memory.
- ρ = EMA of ⟨m, T − b⟩ / ‖T − b‖², keyed by time-to-go rather than chunk index. Inject m + ρ·b.
- It uses no batch statistics, so it works at batch size 1 and with misaligned episodes. On c50, where b learns the per-position mean, it reduces to the current method.
- Caveats:
  - it still assumes the memory part is shrunk evenly;
  - b must really have no memory access, or it will absorb the credit it is meant to protect.

**Does ρ approach 1 with training? No: it plateaus at about 0.55–0.75.**
- Source: `sg/balance_rho` and `sg/cos_centred` pulled from wandb (`xmaze_c50_sg`), 10 seeds per group. Each cell is the median over seeds of the mean within the batch range.

| Group | 0–250 | 250–500 | 500–1k | 1k–2k | 2k–3.5k | 3.5k–5k |
|---|---|---|---|---|---|---|
| `probe_memcond_balanced_v4` | 0.38 | 0.58 | 0.51 | 0.48 | 0.62 | 0.69 |
| `probe_memcond_balanced_v4_m95` | 0.56 | 0.79 | 0.64 | 0.69 | 0.76 | 0.74 |
| `full_cin_bal_v4` | 0.49 | 0.62 | 0.42 | 0.49 | 0.49 | 0.56 |
| `full_cin_bal_v4_m95` | 0.60 | 0.65 | 0.55 | 0.58 | 0.60 | 0.58 |

- **It does rise with the positive feedback.** Examples: probe s2 0.18 → 0.77, probe s1 0.55 → 0.89. It falls only in the seeds that struggle (probe s3, the one failure: 0.57 → 0.26).
- **No run reaches 1.** The best late value is 0.89. The stronger cue under m = 0.95 lifts ρ by about 0.05–0.15, but not to 1.
- **It dips in the 500–1000 range**, around the breakthrough, when the targets change fastest. That points to the predictor lagging moving targets.
- **Both direction and length fall short.** ρ = cos(ĝ_c, T_c) × ‖ĝ_c‖/‖T_c‖. Late on, `cos_centred` is about 0.73–0.85 and ρ/`cos_centred` (≈ the length ratio) is about 0.80–0.87.
- **So the mean is still scaled by about 0.6–0.75 at the end of training.**
- **Whether that late scaling is still *needed* is untested.** With ρ ≈ 0.7, plain injection flips the sign only when |M| is between 0.7|C| and |C|, a narrow window. The closest evidence is `full_cin_v4` (plain injection, late cue fit 0.6), which reached the cutoff on 7/10 seeds but held only 2. Balancing is adaptive (ρ → 1 would give plain injection), so leaving it on costs nothing.
- **Caveat:** ρ is measured against the bootstrapped targets, not the truth.
- **ρ behaves like the R² of a least-squares fit.** The predictor's last layer is linear, so at a least-squares optimum its residual is orthogonal to its output. Then ρ ≈ ‖ĝ_c‖²/‖T_c‖² = R² of the episode-specific part, and cos(ĝ_c, T_c) ≈ ‖ĝ_c‖/‖T_c‖ ≈ √ρ.
  - The late medians match: √ρ = 0.83 / 0.86 / 0.75 / 0.76, against `cos_centred` 0.82 / 0.85 / 0.73 / 0.73 and length ratio 0.84 / 0.87 / 0.80 / 0.80, for the four groups in the order of the table.
  - So the predictor is calibrated, not under-confident. The short length is the MSE-optimal response to the part of the direction it misses; scaling ĝ_c up would raise its loss.
  - The open question is why R² stays at 0.6–0.75 when the 2-episode target is deterministic given the cue. Hypotheses, most likely first:
    1. the bootstrapped targets drift, and include the predictor's own downstream errors (consistent with the dip at the breakthrough);
    2. aliasing across the 5 cut positions. There is no *explicit* position input, but the c50 config uses `time_embed='global_sinusoidal'`, added to every token. So the context (the stashed write input `x`) carries absolute time, and the context-conditioned probe arms (`probe_context=True`, including all balanced probe arms) can see the position. For them this is a capacity question at most. It applies fully to the full predictor, which ignores the context (lower ρ, 0.56–0.58, though its bottleneck could explain that too), and to probe arms without context;
    3. the probe form uses the Jacobian at the current state, and the full predictor has a 32-unit bottleneck.

**The shrinkage compounds along the bootstrap chain.**
- Each cut's target contains the backprop of the next cut's injection, ≈ ρ × that target. So credit from n cuts away arrives scaled by roughly the product of the per-link capture fractions, as with a TD discount.
- The cause is the predictor's MSE shrinkage of the episode-specific part (ρ ≈ R²), not balancing. Balancing only gives the mean the same discount.
- Without balancing, the episode-specific credit is still discounted at every link while the mean is not, so the imbalance grows with distance from the decision. That fits the warmboot finding.
- Measured against the truth (oracle `probe_memcond_balanced_v4_s2`), the credit ĝ delivers at each cut is cos(H, G)·‖H‖/‖G‖:

| Batch | Cut 10 (exact) | Cut 8 | Cut 6 | Cut 4 | Cut 2 |
|---|---|---|---|---|---|
| 500 | 0.50 | 0.26 | 0.26 | 0.16 | 0.08 |
| 1000 | 0.50 | 0.16 | 0.12 | 0.06 | 0.05 |
| 1500 | 0.61 | 0.57 | 0.50 | 0.41 | 0.33 |

- So the effective discount is about 0.6–0.9 per link, improving over training. By batch 1500 the first cut gets about half the last cut's share.
- Adam normalises a uniform scale, but not this *relative* weighting. The shared write parameters sum credit over all chunks, so the far-from-decision chunks (the cue write) are under-weighted. On c50 (5 cuts) it is tolerable: the m = 0.95 runs match `bptt` speed. Over many more cuts it would compound, e.g. 0.86²⁰ ≈ 0.05.

**Follow-ups.** Added to Section 5.

### 2026-12-14 — Why ĝ misses target energy: the elementwise clamp and slow tracking, not capacity

**Question.** ρ plateaus at 0.55–0.75 and credit shrinks along the chain. Is the predictor too small? What limits it?

**Method.** Scratch scripts, not committed. Replays of `probe_memcond_balanced_v4` s2 and `probe_memcond_balanced_v4_m95` s0 and s3 (one seed per cell, so treat differences between arms as indicative).
- Snapshots at batches 300–4000 of the state, context, target T, true gradient G and predictor, one row per cue per cut (10 distinct rows).
- **Frozen fits:** keep training the predictor on a snapshot's fixed targets. Also free per-row probes, 64 probes, 3 layers and d = 128, each with and without the output clamp.
- **End to end**, 2 × 2: elementwise clamp `5·tanh(ĝ/5)` or a *row-norm* clamp (bounds each row's RMS at 5, keeps its direction); K = 1 or K = 5 predictor steps per batch on that batch's cut rows, targets fixed.
- Credit = ⟨ĝ_c, G_c⟩/‖G_c‖²: the share of the true episode-specific gradient delivered. 1 is perfect.

**Result 1: capacity is not the limit.** On fixed targets the existing 16-probe, 1-layer predictor gets close to the clamp's ceiling after 1000–3000 steps: within about 0.06 at most cuts, 0.15 at worst (s2, batches 300 and 1000). On s2 at batch 500, cut 10, every clamped variant (64 probes × 3 layers × d = 128 and free probes included) stops at ρ ≈ 0.61, the ceiling. Without the clamp the existing predictor reaches 1.00.

**Result 2: the elementwise clamp caps ρ at the last cut.** The target is concentrated in a few entries (up to 34× `g_scale`), so early in training 32–65% of its energy at cut 10 is in entries above 5. Ceiling on ρ at cut 10, batch 300: 0.51 / 0.93 / 0.78 (s2 / m95 s0 / m95 s3); live ρ 0.44 / 0.82 / 0.72. The Phase 0 oracle (2026-12-04) fitted without the clamp, so it missed this.

**Result 3: the predictor also lags.** At cuts 2–8 on s2, batch 300, ρ is 0.02–0.11 live and 0.54–0.82 after 100 more steps on the same targets. Before the solve, G barely turns in 30 batches (cos ≥ 0.97 at batch 300) while the bootstrapped T does (cos 0.70–0.97 at cuts 2–8): the chain moves faster than the truth.

**Result 4: end to end, fixing both works best.** Credit at batch 300, cut 2 / cut 10:

| Run | Current | Norm clamp | K = 5 | Norm clamp + K = 5 |
|---|---|---|---|---|
| default s2 | 0.00 / 0.44 | 0.00 / 0.20 | 0.37 / 0.54 | **0.70 / 1.00** |
| m95 s0 | 0.62 / 0.82 | 0.72 / 0.85 | 0.85 / 0.87 | **0.91 / 0.97** |
| m95 s3 | 0.24 / 0.72 | 0.44 / 0.93 | 0.75 / 0.82 | **0.93 / 0.99** |

- It is less clean at batch 500: with both, cut 10 stays at 0.85–0.96 but cut 2 falls to 0.13 / 0.30 / 0.43, below K = 5 alone (0.46 / 0.88 / 0.78).
- **The norm clamp alone is not safe.** Default s2 (solved at 978 with the current clamp) never solved in 4200 batches. Default s3, which fails with the current clamp, solved at 999.
- **Solve speed did not change** with both fixes: 883 / 1002 / 789. These runs already solve at about `bptt` speed, so c50 can't show a benefit.

**Reading.**
- Where credit was lost: mostly at the last cut or two, not evenly per link. On m95 s0 at batch 300 it is 0.82 at cut 10 and 0.58–0.64 at all earlier cuts.
- Late ρ is not evidence of a defect. After the solve, G itself can reverse within 10 batches (cos −0.24 at cut 10, m95 s0, batch 2500), so nothing can track it.
- Only 10 distinct inputs: capacity may still matter with many different episodes.

**Cost.** K = 5 took about 20–25% longer per batch (3 runs in parallel).

**Frozen fits with the norm clamp (added 2026-12-15).** Same snapshots and protocol as result 1 (s2 at batches 300 and 500; m95 s0 and s3 at batch 300), with the norm clamp in place of the elementwise one.
- **Ceiling:** 0.98–1.00 at every cut, against 0.48–0.84 at cut 10 for the elementwise clamp. Target row RMS is at most 1.01 `g_scale`, far below the cap of 5, so the norm clamp barely acts on these rows; it only guards against blow-ups.
- **Fits:** matched no clamp at every step count. After 3000 steps, ρ was 0.93–1.00 at all cuts for the live predictor, a fresh one and a fresh 64p × 3l × d128 one.
- **No retraining needed at cut 10:** the live predictor, trained under the elementwise clamp, gave ρ 0.95–1.05 at cut 10 as soon as the clamp was swapped, against 0.44–0.82 with it. Its raw output already had the right size.
- **The elementwise clamp also binds at cuts 2–8 later:** on s2 at batch 500 their ceiling is 0.82–0.88.

**Follow-ups.** Norm clamp + K steps as config options, 10 seeds, on a harder testbed; ~~a slow-moving copy of the predictor for bootstrapping~~ (tried, see the next entry); then de-shrinking the bootstrap (Section 5).

### 2026-12-15 — A slow copy of the predictor for the bootstrapped targets: steadier targets, slower credit, not a fix

**Question.** Does bootstrapping from a slow-moving (Polyak) copy of the predictor stop credit at the early cuts collapsing as the targets drift (the batch-500 drop with norm clamp + K = 5)? Does it fix seed 2, which fails with the norm clamp alone?

**Method.** Scratch replay (no repo change) on top of norm clamp + K = 5. The model still receives the live predictor's ĝ. Only the bootstrapped targets use the slow copy: a `target_correction` through `_reweight_bootstrap` replaces Jᵀĝ_live with Jᵀĝ_slow. The copy is updated θ_slow ← θ_slow + τ(θ − θ_slow) once per batch, after the K steps. τ = 0.1 and 0.02; s2 and m95 s0, s3; 1610 batches. Check: τ = 1 reproduces the K = 5 losses to within GPU noise (120 batches).

**Results.** Credit vs G at cut 2, and solve batch:

| Run | b300 | b500 | b1000 | b1500 | Solved |
|---|---|---|---|---|---|
| s2, no copy | 0.70 | 0.13 | 0.91 | 0.16 | 883 |
| s2, τ = 0.1 | 0.01 | 0.13 | 0.91 | 0.87 | never |
| s2, τ = 0.02 | 0.02 | 0.05 | 0.07 | 0.21 | never |
| m95 s0, no copy | 0.91 | 0.30 | 0.80 | 0.10 | 1002 |
| m95 s0, τ = 0.1 | 0.82 | 0.86 | 0.98 | 1.27 | 1035 |
| m95 s0, τ = 0.02 | 0.19 | 0.17 | −0.97 | 0.01 | 1148 |
| m95 s3, no copy | 0.93 | 0.43 | 1.18 | −0.05 | 789 |
| m95 s3, τ = 0.1 | 0.76 | 0.70 | 1.04 | 0.20 | 1133 |
| m95 s3, τ = 0.02 | 0.15 | 0.09 | 0.13 | 0.64 | never |

- **τ = 0.1 removes the batch-500 drop on both m95 seeds** (0.30 → 0.86 and 0.43 → 0.70; cuts 2–8 hold at 0.70–1.00). Both still solved later (1035 vs 1002, 1133 vs 789).
- **τ = 0.02 starves the early cuts.** The live predictor fits its targets (ρ vs T 0.95–1.00), but the targets are stale: cos(T, G) at cut 2 is 0.52–0.79 at batch 300. Credit takes about 1/τ batches to cross each link, so 5 links need hundreds of batches. 2 of 3 runs never solved.
- **Seed 2 fails with both τ**, where K = 5 without the copy solved at 883. With τ = 0.1, credit at cuts 2–10 is 0.87–1.02 by batch 1500, yet the loss stays at 0.015. Something other than credit at the cuts blocks it; not identified.

**Reading.** The slow copy does steady the bootstrapped targets, but it trades that for slower credit propagation along the chain. On c50 that tradeoff costs solve speed, and it does not fix seed 2. Three seeds and large run-to-run variance (cut-10 credit on s2 at batch 500: 0.96 without the copy, 0.13 with τ = 0.1, though the copy never touches cut 10's exact target) mean this is indicative only.

**Follow-ups.** Not pursuing the slow copy for now. If target drift matters on a harder testbed, fewer links (n-step or λ targets) avoid the propagation delay. Why seed 2 fails at high credit with τ = 0.1 is open.

### 2026-12-15 — A higher predictor learning rate does not substitute for extra predictor steps

**Question.** Can one predictor step per batch at a higher learning rate replace K = 5 steps at 1e-3? Both move the predictor about as far per batch under Adam, and one step is cheaper.

**Method.** Scratch replay, norm clamp, K = 1, `predictor_lr` 3e-3 and 5e-3; s2 and m95 s0, s3; 1610 batches. Compared with the norm clamp at 1e-3 (K = 1) and with K = 5 at 1e-3.

**Results.** Credit vs G at cut 2 / cut 10 at batch 300, and solve batch:

| Run | lr 1e-3, K = 1 | lr 3e-3, K = 1 | lr 5e-3, K = 1 | lr 1e-3, K = 5 |
|---|---|---|---|---|
| s2 | 0.00 / 0.20, never | 0.01 / 0.16, never | 0.00 / 0.91, never | 0.70 / 1.00, 883 |
| m95 s0 | 0.72 / 0.85, 1005 | 0.27 / 0.76, 996 | 0.60 / 0.90, 998 | 0.91 / 0.97, 1002 |
| m95 s3 | 0.44 / 0.93, 771 | 1.29 / 0.93, 858 | 0.21 / 0.34, 848 | 0.93 / 0.99, 789 |

- **No consistent gain over 1e-3, and well below K = 5 on every seed.** Credit at the early cuts swings between snapshots (e.g. m95 s0 at 5e-3, cut 2: 0.60, 1.02, 0.11, 0.30 at batches 300, 500, 1000, 1500).
- **Overshoot at 5e-3.** On s2 the predictor's projection onto its own target reaches ρ = 5.6–21.7 at cuts 2–4 by batches 1000–1500 (ĝ far larger than the episode-specific target), and credit is 0.00–0.04 at every cut.
- **s2 still never solves.** Only K = 5 at 1e-3 solved it (883).

**Reading (likely cause, not tested).** K steps refit this batch's fixed targets, recomputing the gradient each step, so they converge on them. One large step only goes further along the first gradient and can overshoot. The predictor's output becomes the next round of bootstrapped targets, so any overshoot feeds back. Three seeds, indicative only.

**Follow-ups.** Keep K > 1 at lr 1e-3. If its cost matters, try K = 2–3.

### 2026-12-15 — A bigger predictor tracks drifting targets better, but only with several steps per batch

**Question.** Does a bigger predictor follow the moving (bootstrapped) targets better in training? Can it replace extra predictor steps?

**Method.** Scratch replay, norm clamp, lr 1e-3; predictor 64 probes × 3 layers × d = 128 (current: 16 × 1, default d), K = 1 and K = 5; s2 and m95 s0, s3; 1610 batches. Tracking = ρ vs T at each snapshot: the share of the current batch's episode-specific target the live predictor captures. Below, mean over cuts 2–10 (each clipped to [0, 1.5] so a blow-up can't average out) / cut 10 alone (exact target) / credit vs G at cut 2.

| Run | b300 | b500 | b1000 | b1500 | Solved |
|---|---|---|---|---|---|
| s2 small K1 | 0.34 / 0.20 / 0.00 | 0.44 / 0.42 / 0.00 | 0.46 / 0.10 / 0.18 | 0.50 / 0.04 / 0.01 | never |
| s2 big K1 | 0.35 / 0.72 / 0.00 | 0.25 / 0.26 / 0.01 | blow-up / 0.00 / 0.00 | blow-up / 0.00 / 0.00 | never |
| s2 small K5 | 0.81 / 1.00 / 0.70 | 0.71 / 0.96 / 0.13 | 0.97 / 0.99 / 0.91 | 0.65 / 0.78 / 0.16 | 883 |
| s2 big K5 | 0.96 / 0.96 / 0.95 | 0.94 / 0.96 / 0.72 | 0.97 / 0.93 / 0.93 | 0.46 / 0.86 / 0.03 | 869 |
| m95 s0 small K1 | 0.91 / 0.85 / 0.72 | 0.95 / 1.00 / 0.72 | 0.46 / 0.00 / 0.04 | 0.92 / 1.29 / 0.77 | 1005 |
| m95 s0 big K1 | 0.95 / 0.95 / 0.96 | 0.74 / 0.57 / 0.35 | 0.94 / 0.81 / 1.05 | 0.82 / 0.62 / 0.35 | 999 |
| m95 s0 small K5 | 0.96 / 0.97 / 0.91 | 0.84 / 0.85 / 0.30 | 0.92 / 0.92 / 0.80 | 0.83 / 0.63 / 0.10 | 1002 |
| m95 s0 big K5 | 0.98 / 0.99 / 0.89 | 1.01 / 1.05 / 1.19 | 1.00 / 1.00 / 0.97 | 1.03 / 1.06 / 1.19 | 994 |
| m95 s3 small K1 | 0.78 / 0.93 / 0.44 | 0.83 / 0.87 / 0.70 | 0.86 / 0.85 / 0.58 | 0.91 / 1.03 / 0.65 | 771 |
| m95 s3 big K1 | 0.78 / 0.97 / 0.51 | 0.79 / 0.94 / 0.55 | 0.83 / 0.78 / 0.53 | 0.68 / 0.36 / 0.68 | 1033 |
| m95 s3 small K5 | 0.97 / 0.99 / 0.93 | 0.76 / 0.91 / 0.43 | 0.94 / 1.07 / 1.18 | 0.59 / 0.00 / −0.05 | 789 |
| m95 s3 big K5 | 1.00 / 1.01 / 0.96 | 0.98 / 0.98 / 0.89 | 0.94 / 1.11 / 0.87 | 0.70 / 1.03 / 0.47 | 815 |

"Blow-up": s2 big K1 has ρ vs T of 5–20 at cuts 2–6 at batches 1000–1500, the same overshoot as small K1 at lr 5e-3.

- **Big K1 tracks no better than small K1,** and on s2 it blows up. Size does not replace steps.
- **Big K5 tracks best through batch 1000:** mean 0.94–1.01 on every seed (small K5 0.71–0.97). The batch-500 drop is gone: cut-2 credit at batch 500 is 0.72 / 1.19 / 0.89 against 0.13 / 0.30 / 0.43.
- **After the solve it still drops on s2 and m95 s3** (batch 1500, mean 0.46 and 0.70). G itself changes fast there (2026-12-14), so this is expected.
- **Solve batches unchanged:** 869 / 994 / 815 vs 883 / 1002 / 789. c50 solves at about `bptt` speed already.
- **Cost (1610 batches, 3 runs in parallel):** small K1 ~5.3 min (timed on the lr 3e-3 runs), big K1 ~7.9, small K5 ~6.4, big K5 ~14.6 (2.3× small K5).

**Reading (likely cause, not tested).** Tracking a moving target is an optimisation-speed problem. With several steps on the same targets, the bigger network gets closer in the same number of steps; with one step, the step size bounds progress whatever the size. Three seeds, indicative only.

**Follow-ups.** On a harder testbed with many distinct episodes, compare small K5 and big K5, including time per batch; try K = 2–3 with the big predictor.

### 2026-12-15 — `output_clamp` and `predictor_steps` in the main code; norm-clamp arms queued on c50 d1

**Change.**
- `SyntheticGradientConfig.output_clamp`: `"element"` (default, unchanged) or `"norm"`: each sample's whole ĝ scaled by 5·tanh(r/5)/r, r = its RMS over the full state (`bound_output` in `SyntheticGradientPredictors.py`, both predictors).
- `SyntheticGradientConfig.predictor_steps` (default 1): after the usual predictor step, the extension refits the batch's kept training rows to the same targets K − 1 more times (`SG_ModuleManager.refit_loss`; the windows' rows are pooled, contexts padded, each row weighted as in its window's loss). Logs `sg/refit_loss`.
- Checks: tests for both (46 pass). `output_clamp="norm"`, `predictor_steps=5` on c50 m95 s0 reproduces the scratch run's losses over 120 batches (max difference 0.002, GPU noise).
- Bug caught on the way: at ĝ = 0 (zero-initialised heads) the norm's sqrt had an infinite gradient and the first batch went NaN. The norm is now clamped before the sqrt.

**Runs queued.** `experiments.xmaze_c50_d1`, new block at indices 120–159 (earlier indices unchanged): `probe_normclamp`, `probe_bal_normclamp`, `full_normclamp`, `full_bal_normclamp`, 10 seeds each, 5000 batches. Each differs from its existing arm only in `output_clamp="norm"` (`predictor_steps` = 1). Running locally (queue `c50_d1_normclamp`, 3 at a time), logging to wandb `xmaze_c50_d1_sg`.

**Results** (all 40 finished, no failures; ~4 h). Solved = 50-batch rolling train loss first below 0.006; held = final 100-batch mean below 0.006. cos_c = `sg/cos_centred` averaged over batches 0–500 / 500–1500 / 1500–5000; ρ = `sg/balance_rho`, same windows.

| Arm | Solved | Held | Median solve | cos_c | ρ |
|---|---|---|---|---|---|
| `bptt` | 10/10 | 9 | 924 | | |
| `no_sg` | 6/10 | 6 | 2668 | | |
| `probe` | 1/10 | 1 | 1463 | 0.68 / 0.72 / 0.76 | |
| `probe_normclamp` | 4/10 | 4 | 2748 | 0.76 / 0.74 / 0.78 | |
| `probe_bal` | 4/10 | 3 | 1737 | 0.70 / 0.80 / 0.72 | 0.57 / 0.62 / 0.54 |
| `probe_bal_normclamp` | 5/10 | **5** | 1746 | **0.81 / 0.85 / 0.89** | 0.66 / 0.73 / 0.76 |
| `full` | 1/10 | 1 | 1625 | 0.59 / 0.71 / 0.48 | |
| `full_normclamp` | 0/10 | 0 | – | 0.58 / 0.65 / 0.46 | |
| `full_bal` | 7/10 | 5 | 2935 | 0.59 / 0.68 / 0.79 | 0.49 / 0.56 / 0.68 |
| `full_bal_normclamp` | 7/10 | **2** | 2313 | 0.61 / 0.69 / 0.73 | 0.52 / 0.60 / 0.63 |

- **Probe arms: better with the norm clamp.** Held 1 → 4 (`probe`) and 3 → 5 (`probe_bal`); every solved norm-clamp probe run held (`probe_bal_normclamp`: 4 of 5 below the cutoff for the whole rest of the run, the fifth 98%). cos_c and ρ rise for `probe_bal`: the predictor fits the episode-specific part better.
- **Full arms: worse.** `full` 1 → 0. `full_bal` solves as often (7/10) but 5 of its 7 solved runs lose it again (final loss back at ~0.014), against 2 of 7 with the elementwise clamp. cos_c is unchanged for the full arms. Not investigated; the elementwise clamp may act as a stabiliser for the full predictor's MLP output.
- **Every SG arm is still well behind `bptt`, and the best (`probe_bal_normclamp`, 5 held) does not beat `no_sg` (6 held), though it solves faster (median 1746 vs 2668).**
- **10 seeds:** 1 vs 4 and 3 vs 5 are not significant on their own (Fisher exact p ≈ 0.3 and 0.65). The probe direction agrees with c50 d2.

**Follow-ups.**
- `probe_bal` with the norm clamp and `predictor_steps` = 5 (and the big predictor) on d1: on c50 d2 most of the gain came from the extra steps.
- Keep the elementwise clamp for the full predictor until the post-solve loss with the norm clamp is understood.

### 2026-12-15 — Solve-then-lose on c50 d1: a brief touch of the solution while ĝ falls behind

**Question.** Why do some SG runs solve and then lose it (mostly full predictor, sometimes probe)?

**Method.** wandb histories of the 8 SG arms on c50 d1 (elementwise and norm clamp, 80 runs). "Lost": solved, final 100-batch loss > 0.006 (7 runs: `full_bal` s8, s9; `full_bal_normclamp` s2, s6, s7, s9; `probe_bal` s9). Event = first batch after the solve where the 50-batch rolling loss rises above 0.006 and stays there 200 batches. Held runs: reference point at solve + 800. Means over windows −600..−300, −300..−50, −50..+50, +50..+300 around the event.

**Results.**
- **Most losses come within 50–260 batches of the first solve,** from a loss that only just crossed the cutoff (0.003–0.011 in the 250 batches before; most held runs are at 0.0003–0.002 by 800 batches after solving). Only `full_bal_normclamp` s7 held for long (2150 batches) before losing it.
- **Around the event the targets jump and ĝ falls behind.**
  - `sg/target` (mean |target| in `g_scale` units) is 1.1–7.6 just before and at the event in 6 of 7 lost runs (not `full_bal_normclamp` s9). In held runs it is mostly below 1; the clearest exception is `full_bal` s3 (3–7), which solved only at batch 4831 and was still settling.
  - cos_c drops from 0.81–0.87 to 0.48–0.65 in the 250 batches after the event in 5 of 7 lost runs.
  - |ĝ| / |target| overshoots to 1.1–2.0 in 5 of 7, against 0.8–1.05 in most held runs.
  - No held run's cos_c drops by more than about 0.1 around its reference point.

**Reading (hypothesis, not tested).** A partial solution is a fast-changing point: the true gradient at the cuts changes faster than the predictor tracks (as at c50 d2, 2026-12-14). For a few hundred batches the write path gets a wrong ĝ, and at d1 ĝ is its only teacher, so nothing corrects it. The full predictor fits the episode-specific part worse (cos_c 0.6–0.7 against 0.8–0.9), so it starts closer to the edge. The logs cannot separate cause from effect: cos_c could fall because the solution is already decaying. The norm clamp may hurt the full arms here because the elementwise clamp caps ĝ exactly when targets spike above 5 `g_scale` units.

**Follow-ups.**
- `predictor_steps` = 5 on `full_bal` and `probe_bal` (d1): does faster tracking reduce losses?
- From a checkpoint just before an event: replay with ĝ vs with the true gradient on the write path (`sg_ground_truth`) to separate cause and effect.

### 2026-12-16 — Training refactor: one window per batch, one update per window. Arms still to be run

**Change.** The trainer now makes one update per batch, and a batch is one window from each row, with the rows spread evenly over the episode. Full BPTT is the same trainer on whole episodes. Synthetic gradients are tracked only at cuts, and several options were removed (list in Section 2.3). Contracts: [`training_contracts.md`](training_contracts.md). Old code: git tag `pre-training-refactor`.

**Checks against the old trainer.**
- `bptt` on c50 is bit-identical: 3 seeds, 60–120 batches, same losses and evaluation returns. Old `bptt` runs stay comparable.
- Truncated gradients, with and without SG, add up to the old ones when the weights are frozen and the rows aligned (`tests/test_parity.py`).

**Truncated runs are not comparable with earlier entries batch for batch.** On c50 with one chunk per window, an episode used to give one accumulated update and now gives 11. `batches`, `eval_every` and the EMA rates of `g_scale` and ρ all count windows now. Centred quantities are taken over about 6 rows per position, not 64 (`sg/rows_per_position`).

**First runs, cut short.** 12 000 batches (about 1090 old batches' worth of data) were queued for 3 arms x 3 seeds, then cancelled to move them off the laptop. Three had ended. "Solved" = the mean train loss over 110 batches is below 0.006.

| Arm | Seed | Result |
|---|---|---|
| `no_sg` | 0 | solved at 4978; final loss about 0 |
| `no_sg` | 1 | not solved: on the ln 2 / 51 ≈ 0.0136 plateau from about batch 2500 to the end |
| `full_bal` | 0 | **diverged at batch 880** (non-finite loss) |

- **`full_bal` diverged without `inject_orthogonal`,** as it risked doing (9/10 of the plain full arm diverged on c50, 2026-12-10). One seed, and the trainer changed as well, so the cause is not established.
- **`sg/cos_state` did not warn of it:** it stayed between about −0.05 and +0.03 after batch 200, against −0.1 to −0.2 in the 2026-12-10 failures. `sg/target` did: it rose from 0.1 to 1.5 over batches 200–725, then to 11 by batch 875.
- No `probe_bal` run had finished.

**To test (on the cluster, not the laptop).** See the first item of Section 5.

---

## 4. Lessons and design principles (for the write-up)

1. **SG surrogates are linear in the state.** Anything that leaves a direction of the state "free" invites runaway growth along it, because the true loss doesn't penalise it and the surrogate rewards it. Examples:
   - a scale-invariant predictor input;
   - a scale-invariant memory.
2. **The outer loop optimises its way to the edge of inner stability.** Learned gates are pushed to saturation when the task needs strong memory. Inner-loop step sizes must be stable *at the gates' maximum*, not at their typical values.
3. **Bound every multiplicative path into the inner step.** The step × curvature product involves:
   - the write gate;
   - `lr_global`;
   - ‖k‖² (normalise k);
   - the target scale (normalise v);
   - the memory weights (keep `lr_global` safely below the boundary);
   - the read → residual → key loop (normalise reads).
4. **Monitor the inner after/before ratio.** It goes above 1 about 1500 steps before any visible symptom in loss or state size.
5. **"Unstable seeds" are often marginal systems, not specific bugs.** Ablations that change any parameter's trajectory, such as learning W_0, can tip seeds either way. Judge fixes by mechanism plus multi-seed statistics, not single seeds.
6. **Constrain the SG's output space; don't just rescale its targets.** On c50, per-position, per-batch target scaling did not stop the full predictor diverging (3/5 runs). The probe predictor's ĝ lies in the range of the read Jacobian and is read through the output norm, and it never diverged (0/11). Structure that removes free directions does more than normalisation (2026-12-08 entry).
7. **A good target fit is not a useful SG.** With bootstrapped targets, the predictor can fit its targets well, including their episode-specific part (`cos_centred` 0.5–0.9 on c50), and still not help, because the targets are largely its own downstream predictions. Judge an SG against the true full-BPTT gradient, not against its training targets.
8. **Training is deterministic per seed.** The same seed and config reproduce a run exactly, including when and how it diverges. Compare arms paired by seed, and never rerun an unchanged arm on seeds it has already done.
9. **Global parameters only see the SG's batch mean.** A parameter that acts on every episode alike, such as a write gate, receives ⟨∂h/∂θ, Σ_b ĝ_b⟩ from the surrogate. When the true gradient is episode-specific (its mean is about 0), the SG's shared error is the *only* signal those parameters get from the surrogate, and it can drive them anywhere, for example switching off the write that stores the cue (2026-12-09 entry).
10. **Know which parameters get any task gradient under truncation.** At `detach_every=1` the write path gets none: the SG is its only teacher, and `no_sg` leaves it at its initial values.
11. **Check that a setting needs the SG before crediting it.** At 1–2 cuts, `no_sg` matches `bptt`, so "the SG matches `bptt`" there says nothing about the SG.
12. **Train the predictor only where its output is used.** Rows whose ĝ is never injected (W_0, mid-window states) still shape the parameters every row shares. A row with an input common to all episodes (W_0) teaches a constant, and that constant leaks into the cuts as a shared push. Dropping those rows fixed the corridor-11 failures without centring (2026-12-09).
13. **`torch.autograd.grad` fires `retain_grad` hooks.** An auxiliary `autograd.grad` call silently adds into the `.grad` of every retained tensor on its path. Wrap such calls in `grads_preserved`.
14. **A predictor can succeed with no credit at all.** The full predictor's ĝ was under 0.3% cue-dependent in its "successes"; its shared push just happened to point somewhere harmless. Measure against the true gradient before crediting a predictor.
15. **Inject the parts of ĝ in the proportions the targets have.** An MSE predictor keeps the easy, shared part of its target and shrinks the uncertain, episode-specific part. Injected as is, that over-weights the shared push compared with the true gradient. Scaling the shared part by the fraction of the specific part captured (ρ) restored the balance and took c50 from 4/10 to 9/10, with no assumption that the true mean is 0 (2026-12-10). More precisely, the mean term is about right; what is shrunk is the covariance term, through which episode-specific credit reaches shared parameters. Balancing scales the correct term down to match, so the injection is about ρ × the truth. The batch mean stands in for "what the predictor can see", which holds only with few, aligned episodes (2026-12-14).
16. **Delaying injection is not neutral.** Warm-ups with injection off cost 1000 batches of `no_sg`-like training, and they hurt on c50 both times (1/10, 4/10) even when the predictor was already good.
17. **Check the SG's direction against the state it is injected at.** A ĝ with a component along −h makes the linear surrogate reward growing the state. Through gates near 1 that becomes an undamped integrator, and the bootstrapped targets then escalate without bound. Monitor cos(ĝ, h) (`sg/cos_state`). Removing that component at injection (`inject_orthogonal`) took the full predictor from 9/10 to 0/10 diverged (2026-12-10). Normalising the targets treats only the symptom.
18. **Show the predictor what differs, not what is shared.** A cue that is a tiny fraction of the input energy is fitted badly however much capacity there is. Removing the shared per-position part of the full predictor's input raised its cue fit from 0.14 to 0.58, and with balanced injection took c50 from 0/10 to 7/10 held (2026-12-10). The probe predictor gets the same effect by reading the memory through the model's own normalised retrieval.
19. **Initialise slow gates slow, especially under truncation.** Truncated credit can't teach a gate a timescale longer than the window, so the init has to supply it. Biasing the Titans retention gate to 0.95 took truncated `no_sg` on c50 from 4/9 to 10/10, and both SG arms to 10/10 at full-BPTT speed (2026-12-11). A diagnostic that looks right (the cue's share of the memory) can still miss the effect: what matters is that the memory is stable early in training.

---

## 5. Open issues and future work

- [ ] **Run the c50 arms on the streaming trainer (next; run on the cluster, not the laptop).** `experiments/xmaze_c50_stream.py`, 55 000 batches per truncated arm (5000 for `bptt`). Index = 12 x seed + arm, with arms `bptt` 0, `no_sg` 1, `probe` 2, `probe_bal` 3, `full` 4, `full_bal` 5, and 6–11 the same with `_m95`. `python dispatch_runs.py experiments.xmaze_c50_stream 36 --time <limit>` runs every arm on seeds 0–2.
  - **Time limit:** on the laptop GPU, alone, a truncated arm ran at about 29 (`no_sg`), 13 (`full_bal`) and 6 (`probe_bal`) batches/s, i.e. about 0.5, 1.2 and 2.4 hours, before evaluations. `dispatch_runs.py` defaults to 30 minutes.
  - Questions, in order:
    1. **Does `full_bal` diverge on more seeds** (seed 0 did, at batch 880)? If so, is it the missing `inject_orthogonal` or the new trainer? Putting the projection back separates them. Watch `sg/target`.
    2. Does `probe_bal` stay stable, and does it beat `no_sg`?
    3. How noisy is balanced injection with 6 rows per position? Compare batch sizes 66 and 132.
    4. Do lr 1e-4 and the EMA rates still suit 11 times as many updates per episode?
- [ ] **Scalability of the predictor (main open problem).** **Plan: [`sg_scalable_predictor_plan.md`](sg_scalable_predictor_plan.md)** (probe-structured SG; see the 2026-12-04 design entry). The predictor takes the *entire* flattened memory state (2P = 16.7k) as input and outputs 2P, so its parameters grow as O(P × hidden). This won't scale to larger memories. Original ideas:
  - exploit the structure of MLP gradients (outer products: predict low-rank factors);
  - predict gradients with respect to a smaller interface (reads, keys or values) instead of the full state;
  - per-layer or factorised predictors;
  - condition on summary statistics of the state.
- [ ] **Validate `lr_global = 0.5` at scale:** 10 seeds × 5000 batches. Seed 7's inner ratio was still drifting up (0.55 → 0.92) at 3k. Consider 0.25 for margin.
- [ ] **A descent-guaranteed write.** Evaluate the inner loss after the step, and use `torch.where` to halve the step for samples whose loss rose. Alternatively, use a curvature-normalised (NLMS-style) step. Unlike a fixed `lr_global`, the outer loop can't undo either. Untested.
- [ ] **Log the inner after/before ratio to wandb** every N steps, as an early warning. It costs one extra memory forward per write.
- [ ] **Tune the predictor lr** (default 1e-3) over {3e-4, 1e-3, 3e-3}. Choose by `sg_loss`, which is about the unexplained fraction of gradient variance, plus stability and task success. Consider a lower lr for the 16.7k-wide first layer.
- [x] **Training-data mismatch in the predictor.** *Resolved 2026-12-09:* `train_rows="cuts"`. Training on the W_0 rows was the main source of the shared push. Original note: It's trained on every chunk start: W_0, mid-window states with bootstrapped targets, and boundary states. These correspond to different "loss-to-go" horizons. This wasn't the cause of instability (boundary-only training didn't fix it), but it is conceptually inconsistent. *2026-12-08:* target scaling is now per position, but the predictor still has **no position input**. Options: a chunk-position embedding added to the probe tokens, or train only on boundary states.
- [x] **A testbed where the SG is necessary.** *Done 2026-12-08:* corridor 50 (`experiments/xmaze_c50.py`) gives `bptt` 8/8 and `no_sg` 4/9. Original note: on the tmaze config a no-SG control (`injection_scale=0`) solves 10/10 (2026-12-04 Phase 1 entry). Before comparing predictors, find a config where the control fails and full-BPTT (`detach_every=None`) succeeds. Candidates:
  - `detach_every=1` (two cuts, so the cue must survive two windows of writes; Phase 4);
  - a longer corridor or distractor observations, so default writes overwrite the cue;
  - more cue values (`possible_instructions`).
- [ ] **No SG arm beats `no_sg` on c50 (main open problem for the SG itself; 2026-12-08 entries).**
  - [x] *Episode-specific fit, measured in v3:* the predictors do fit it (`cos_centred` 0.5–0.9 for probe), so the "loss rewards only the shared part" hypothesis is refuted.
  - [ ] **Ground-truth oracle (next).** At checkpoints of an SG run, compute the true total-loss gradient at each cut (full BPTT on the same batch and weights). Compare ĝ and the bootstrapped target with it per chunk position, and cue-conditionally (the cue-A − cue-B difference of means). This shows whether any cue credit reaches the early cuts, and whether the targets, the predictor or neither is at fault. If the true early-cut gradient is itself tiny before breakthrough, that would also explain why `no_sg` does as well.
- [x] **The shared ĝ component acting through the write path (2026-12-09).** Corridor 11, 20 seeds, loss cutoff 0.025:
  - `probe_v4` 17/20, gate blocking 18/20, centred 20/20.
  - Centred is about `bptt` speed and about 2× faster than `no_sg`.
  - At `detach_every=1` the write path is trained by ĝ alone.
- [ ] **A general replacement for centring.** *2026-12-09: `train_rows="cuts"` gets 20/20 on corridor 11 with no assumption about the mean, at about 1.3× centred's solve time. On c50 (5 cuts) it gets 4/10, about `no_sg`; centring still 6/6.* *2026-12-10: **balanced injection** (`inject_balanced`, with memory-conditioned probes and cut rows) gets 20/20 on c11 (median 348) and 9/10 on c50 (median 2206), with no zero-mean assumption. Still open: the memcond_cuts + centred control, to tell whether ρ > 0 beats centring, and a task with a real shared credit (a nonzero true mean), where centring should fail and balanced should not.* *2026-12-14: balanced injection itself relies on 2 aligned episodes per batch. See that entry for its limits and for a memory-blind baseline version.* Centring assumes the true gradient's batch mean is about 0 (all credit episode-specific). That holds for a balanced 2-cue T-maze, not in general: shared credit such as "write harder" or "store feature X" is real, imbalanced contexts break it, and it needs aligned batches. Options:
  - predict ḡ with a separate, conservatively scaled or validated head;
  - inject the mean only once its fit is good;
  - keep global parameters on task gradients only.
- [ ] **A setting where the SG must teach the write:** c50 with `detach_every=1` or 2, comparing `no_sg`, `bptt` and `probe_centred_v4`. Does centred SG beat a frozen or truncation-trained write? Also the `no_sg` transition over `detach_every` 6, 4, 3 and 2.
- [x] **A probe capacity arm** *(`probe_ctx_big_v3`: 64 probes, `probe_d_model=64`, `probe_layers=2`)*. Not the limit: it fails on the same seeds as the small one, with no better centred fit.
- [x] **The full predictor still diverges** *Resolved 2026-12-10: `inject_orthogonal` (0/10 diverged on c50, from 9/10). The cause was ĝ anti-aligned with the state, not target scaling. It is stable but still harmful (1/10 solved against `no_sg` 4/9), because it carries no cue credit. With `full_centre_input` and balanced injection: 7/10 held (see the centred-input entry).* Original note: 3/5 on c50 v2, with `state_in` about 1e9, despite per-position, per-batch `g_scale`. Drop it as anything but a small-memory baseline, or give it the same structure (project ĝ onto the read Jacobian's range).
- [ ] **Probe predictor fit is bimodal across seeds.** *(On c50 v1 this showed as s3/s4 fitting worse than zero; on v2, with the out-norm read, not yet seen.)* 3/10 seeds fit worse than zero, with near-orthogonal, unspread probes and the momentum ĝ worst. Try: a separate probe lr, more trunk layers, or own probes for momentum (plan §9 Q1–2).
- [ ] **More than one cut.** Only two windows (one SG boundary) have been tested. Multiple cuts make targets bootstrap through several predictors, which is TD-like and has its own divergence risks.
- [ ] **The probe predictor reads its probes twice (efficiency, for scale).**
  - `ProbePredictor.forward` runs the memory read once for the trunk's input features (`vmap(read_fn)`, detached). `probe_gradients` then runs the same forward again inside `vjp` to get the pullback for ĝ = Σᵢ Jᵢᵀ uᵢ.
  - The two passes exist because a `torch.func` pullback can't be returned out of `vmap`, and u has to be computed in between.
  - One forward would do. Either:
    - use plain autograd: H = sg(H).requires_grad_(), r = read(H, p), features from r.detach(), then `autograd.grad(r, H, grad_outputs=u, create_graph=True)` once per cotangent. Wrap it in `grads_preserved`: `autograd.grad` fires `retain_grad` hooks (lesson 13).
    - or compute the trunk and heads inside the per-sample `vmap`, between `vjp` and the pullback.
  - Not worth it now (16 probes, small MLP memory; the saving is roughly 10–25% of the predictor's own time). With thousands of probes on a larger memory it could matter. Profile first, and keep `test_probe_gradients_match_autograd_for_mlp_memory` as the check.
- [ ] **A harder testbed under the m = 0.95 init (next).** On c50, `no_sg_m95` solves 10/10, so SG now only adds speed (about 1.9×). Candidates: corridor 100, `detach_every=1`, or distractor observations. Also decide whether m = 0.95 becomes the default init for all arms, and rerun `bptt` with it.
- [x] **Mask finished episodes in the SG path** (2026-12-14). *Done 2026-12-16:* rows that don't cross a cut count for nothing: injection, batch means, training, `g_scale`, ρ and metrics. Original note: Rows whose episode has ended are still injected, enter the batch mean and train the predictor on zero targets. Needed before any variable-length dataset.
- [ ] **Test whether ḡ ≈ T̄ in direction**, which balanced injection assumes (2026-12-14). Add an oracle metric cos(mean H, mean G) per position; the oracle stores the cue-difference cosine, not this one. If it fails, generalise: ρ_mean = ⟨ḡ, T̄⟩ / ‖T̄‖², and scale the mean by ρ / ρ_mean.
- [ ] **Is balancing still needed late in training?** ρ plateaus at about 0.55–0.75 (2026-12-14). Run balanced injection, then switch to plain (ρ := 1) once the run has solved or from batch 2000, and see whether runs still hold. Also measure ρ against the true gradient in the oracle, not only against the bootstrapped targets.
- [x] **Why ρ (≈ R²) plateaus below 1** (2026-12-14). *Answered the same day: the elementwise output clamp plus slow tracking of moving targets, not representation (see the last 2026-12-14 entry).* Tests:
  - Freeze the model at a solved checkpoint and keep training the predictor, with bootstrapping on. If ρ → 1, the cause is tracking moving targets; if it stays at about 0.7, it is representation or aliasing.
  - Log ρ per position. If bootstrapping is the cause, ρ should fall with distance from the last cut.
  - Add a position input or per-position heads, mainly for the full predictor. The context-conditioned probe arms already see absolute time through the context's time embedding; per-position ρ would show whether they use it.
- [ ] **Preserve credit scale along the bootstrap chain** (2026-12-14: the attenuation is about 0.6–0.9 per link against the truth). Options:
  1. **De-shrink only the bootstrap.** Keep the balanced injection into the model, but bootstrap the targets with ḡ + ĝ_c/ρ, capped (e.g. at 1/√ρ, which matches the norm). This uses the `target_correction` mechanism already used for `bootstrap_discount`.
     - Risk: ρ is measured against bootstrapped targets and may *under*-estimate how much signal is captured (observed about 0.86 per link vs ρ ≈ 0.75 on s2). 1/ρ would then give a per-link gain above 1, which is the escalation route of lesson 17. This is especially risky with retention near 1 (m = 0.95).
  2. **Calibrate against occasional ground truth.** Every N batches, run full BPTT on a few episodes and correct per position by 1/c_k, where c_k = ⟨ĝ_k, G_k⟩/‖G_k‖².
  3. **Fewer links.** Use n-step targets / overlapping windows (truncated BPTT with k2 > k1), so the chain has L/n links rather than L.
  4. **Raise ρ itself.** See the item above.
  - Whichever is tried, check it against the oracle's per-cut credit fraction: it should flatten without rising above 1. Monitor `sg/target` and `g_scale` for escalation.
- [ ] **A testbed that breaks the 2-aligned-episodes assumption:** more than 2 cues (`possible_instructions`), mixed corridor lengths in one batch, distractors. Compare balanced injection with the memory-blind baseline version (2026-12-14). This could double as the "real shared credit" task above.
- [ ] **Per-token gates.** The retention gates are currently averaged over the chunk's tokens (`mean(dim=1)`); see the TODO in `TitansMemory.write`.
- [ ] **Multiple inner steps per write**, or a smaller `mini_batch_len`, for a better-conditioned fit. This trades compute and graph depth.

---

## 6. Diagnostics and tooling reference

**Logged SG metrics (wandb `sg/…`).** These were named `train/sg_loss`, `train/sg_hat`, `train/sg_target`, `train/state_in` and `train/g_scale` before 2026-12-04; older runs keep those names. Each metric is now a proper mean over everything since the last log step: Σ total / Σ count.

| Metric | Meaning |
|---|---|
| `sg/loss` | MSE of the predictor on targets / `g_scale`, over the rows that crossed a cut (since 2026-12-16 the only ones tracked: it replaces `sg/loss_boundary`). Before 2026-12-04 it was the **sum** of per-window MSEs |
| `sg/rows_per_position` | how many rows share a chunk position, on average: the size of the groups behind every "centred" quantity, balanced injection and `full_centre_input` |
| `sg/rel_sq_err/<tensor>` | ‖ĝ − g‖² / ‖g‖² for each state tensor (`memory.0.weight`, …, `momentum.2.bias`), about 1 − R². Unlike `sg/loss`, it is not affected by `g_scale` lagging the targets. 1 means ĝ explains nothing; above 1 is worse than predicting 0 |
| `sg/target` | mean \|target / g_scale\|. Steady growth means the true gradients are outrunning the EMA, an early sign of gradient escalation |
| `sg/hat` | mean \|ĝ\| in normalised units; it saturates near the tanh limit when things go wrong |
| `sg/state_in` | mean \|memory state\| at tracked chunk starts. The healthy level is about 0.04–0.09; growth means explosion |
| `sg/g_scale` | the EMA of target gradient RMS, averaged over the rows' chunk positions |
| `sg/g_scale_spread` | max / min of the per-position `g_scale`: the dynamic range one shared scale would have had to cover |
| `sg/cos`, `sg/cos_centred` | boundary rows only (where ĝ is injected): the mean per-row cosine of ĝ and the target, and the same after subtracting the mean over the batch's boundary rows at the same chunk position. The centred cosine scores only the episode-specific part, which is what credit assignment needs |
| `sg/cos_state` | boundary rows: the mean cosine between ĝ (before any `inject_*` transform) and the state it is injected at. Negative means injecting ĝ rewards growing the state: the full predictor's divergence path (2026-12-10) |
| `sg/target_centred_frac` | the share of the boundary target energy that is episode-specific. If it is small, a good `rel_sq_err` says little about usefulness |
| `sg/probe_cos` | probe predictor only: the mean pairwise cosine between probes. Near 1 means the probes have collapsed |
| `sg/u_norm`, `sg/u_mom_norm` | probe predictor only: the mean ‖u_i‖ of the memory and momentum cotangents |

**Committed diagnostic tools.**
- `experiments/probing.py`: pause a run, play fixed held-out episodes with the current weights, and leave the run as it was. The next two use it.
- `experiments/sg_ground_truth.py`: the oracle. True, local and SG gradients at each cut, per position and per cue.
- `experiments/retention_trace.py`: per-write gates (m, s, lr) by chunk, per-token and per-cue snapshots, the cue's share of the memory (`sep`) and the write size (`new`). Per chunk, it also records cue storage at the cue key (`store_diff`, `store_own`, `store_err`) and retrieval at the model's queries (`read_diff`, and `read_sep`, the most useful one: its value at the junction state token). Works for any arm including `no_sg` and `bptt`. Since 2026-12-16 it has one row per pause (`--every`), not per training batch. `--heatmap --kind gates|recall` plots per-token gates or the cue recall measures.
- `experiments/sg_write_trace.py`: a per-batch trace of write gates, inner ratio, state norms, injected vs task gradient per parameter group, and cos(ĝ, h). It replays a run deterministically. `--show` prints a saved trace.

**Diagnostic techniques used.** Apart from the tools above, the harnesses were temporary scratch scripts; recreate them from these descriptions.
- **Adding a diagnostic to a run.** `train(config, on_trainer)` calls `on_trainer(trainer)` before training starts: append a `TrainingExtension`, or wrap a method. (Before 2026-12-16 this needed a patched `get_trainer`.)
- **Monkeypatched harness.** Wrap `wandb.init` so it reassigns `wandb.log` to a local collector, because `wandb.init` overwrites any earlier patch. Wrap `TitansMemory.write` to log gates, ‖k‖², the write lr, state/momentum norms and the inner after/before ratio. Override `TrainConfig` to `do_wandb=False, checkpoint_path=None`.
- **Exact gradient-path ablation.** In `auxiliary_loss`, compute `autograd.grad(part, params, retain_graph=True)` for one loss component. Subtract it from `.grad` after backward. Gradients are linear, so this removes exactly that path.
- **Freezing a parameter set.** `requires_grad_(False)` before the optimiser is built.
- **Reading offline wandb runs.** The `wandb` package here (0.31) has no Python reader. `.wandb` files use the LevelDB log format: a 7-byte file header, then 32 KiB blocks of records, each with a 7-byte header (crc32, len, type) and FULL/FIRST/MIDDLE/LAST chunking. Each record is a `wandb_internal_pb2.Record` protobuf, and history items hold JSON values.
- **Avoid using the real run command for tests.** It logs online to wandb and overwrites `checkpoints/run_*`.

**Practical constraints.**
- Run at most about 4 training processes in parallel. 20 at once (about 60 processes including dataloader workers) exhausted the 12 GB GPU and crashed the desktop session.
- One 2000-batch run takes about 30–55 s alone and about 2 min when 8 run in parallel.

---

## Appendix: entry template

```markdown
### YYYY-MM-DD — <short title>

**Problem / question.**
**Diagnosis / method.** (what was measured, which seeds, how many runs)
**Result.** (table if more than one variant; state n/N seeds)
**Decision / change made.** (commit hash if applicable)
**Follow-ups.** (add to Section 5)
```
