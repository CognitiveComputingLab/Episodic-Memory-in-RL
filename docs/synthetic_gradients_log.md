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

*Last updated: 2026-12-04, after the probe-predictor implementation (uncommitted at time of writing; base `2c05b0c`).*

### 2.1 Task and model

| Item | Value | Where |
|---|---|---|
| Env | XMaze / T-maze, corridor 11–12, 1–2 instructions of 2 possible, `onehot_repeat` encoding | `experiments/tmaze.py` |
| Episode length | 12 timesteps (all episodes; 3 tokens each: R, s, a) | `EpisodeDataset` |
| Model | DTi, 3 layers, `embed_dim=32`, 1 head, `context_len=5` timesteps (15 tokens), `titan_layers=[1]`, 1 persistent token | `DTi_Config`, layout `sg_blocks` |
| Memory block | `MAL_Block`: read (before attention) → attention → write (after attention, once per chunk) | `models/DTi/MAL_Block.py` |
| Memory | `TitansMemory` wrapping a 2-layer MLP 32→128→32 (GELU); P = 8352 params | `models/modules/TTT/TitansMemory.py`, `MemoryFactory.titans_mlp` |
| Outer optimiser | AdamW, lr 1e-4, grad clip 1, batch 64, 3000 batches | `EpisodeTrainConfig` |
| Run | `uv run run_experiment.py experiments.tmaze --index <seed>` | |

### 2.2 Where the cut is

- The 12-step episode is split into chunks of `context_len=5` timesteps: [0–4], [5–9], [10–11].
- `detach_every=2` groups the chunks into **windows**: W0 = chunks 0–1, W1 = chunk 2. There is **one cut**, between timesteps 9 and 10.
- `EpisodeTrainer.iter`: `reset_states` → for each window, forward its chunks → loss → backward → `detach_states()` **at the end of the window**.
- The detach sits at the end of the window, not the start, so the reset state of window 0 stays attached to the memory MLP's parameters. That makes **W_0, the initial memory state, learnable**; it is the `memoryModule` parameters.
- The junction decision is in W1 and the cue is in W0. The only gradient path from the decision to the cue is the SG at the end of W0.
- A training loss plateau of about ln 2 / 12 ≈ 0.058 means a coin-flip at the junction. The "breakthrough" is when the loss drops below this.
- **However, this config does not need the SG** (2026-12-04 Phase 1 entry). With `injection_scale=0`, 10/10 seeds still break through. The untrained-for-the-cue writes in W0 keep enough of the cue for W1 to learn to decode it. Credit across the cut is never required, so solve rate and breakthrough here say nothing about SG quality.

### 2.3 Synthetic-gradient mechanism

*Updated 2026-12-08 (read refactor, per-position target scale, context-conditioned probes).*

The manager and extension are in `trainers/EpisodeTrainer/SyntheticGradientExtension.py`, and the predictors are in `SyntheticGradientPredictors.py`. The tracked module implements `SG_Trackable` (`sg_track=True` via `titans_mlp(..., sg_track=True)`). The probe predictor also needs it to be a `MemoryModule` and a `ProbeableMemory`.

- **State:** a dict of named `[b, …]` tensors (`SG_Trackable.sg_state()`). For Titans it is `memory.<param>` (the weights) and `momentum.<param>`; 2P = 16 704 values per sample. `sg_shapes()` gives the per-sample shapes.
- **Configuration:** `EpisodeTrainConfig.synthetic_grads: Optional[SyntheticGradientConfig]`, where None means off.
  - `predictor` is `"full"` or `"probe"`.
  - The probe predictor only: `n_probes` (16), `probe_d_model`, `probe_layers`, `probe_context` (cross-attention to the context) and `probe_out_norm` (read with the output norm, default True).
  - `predictor_lr` (1e-3) is the step size of the predictor's optimiser.
  - `injection_scale` (1.0) multiplies the surrogate in the *model's* loss. **It is also the bootstrapping discount:** each window's targets contain the next boundary's injected ĝ, so credit k cuts ahead is weighted by `injection_scale`^k. The separate, never-wired `bootstrapping_discount` field was removed.
- **Predictor contract (`SG_Predictor`):** `forward(state, context, context_mask)` → ĝ per state tensor, soft-clamped by `5 * tanh(· / 5)`, in `g_scale` units. No predictor normalises the state per sample; see the 2026-12-02 entry for why.
- **`FullStatePredictor` (`"full"`):** flattens the state and applies an MLP 2P → 32 → GELU → 2P. The last layer is zero-initialised, so ĝ = 0 at the start. About 1.09M parameters. It ignores the context.
- **`ProbePredictor` (`"probe"`):** ĝ = ∇_h Σ_i ⟨M_h(p_i), u_i⟩. See [`sg_scalable_predictor_plan.md`](sg_scalable_predictor_plan.md).
  - **Probe tokens:** z_i are learnt. With `probe_context`, they pass through a pre-norm decoder layer: self-attention, then cross-attention to the context tokens plus a learnt null token (W_0 has no context), then an FFN.
  - **Probe queries:** p_i = `probe_proj(z_i)`, with no bias. Without context the probes are shared across samples.
  - **Reads:** r_i = `TitansMemory.read_state(h, p_i, detach_norms=True)`. This is the same function the real read uses, with detached norm gains. With `probe_out_norm` (the default), the read's output norm makes ĝ orthogonal to growing the memory's output layer, so the surrogate can't reward that.
  - **Cotangents:** `trunk(z + read_in(r))`, then zero-initialised heads give u (memory) and u_mom (momentum).
  - **The grad operation:** `probe_gradients`. It runs `torch.func.vjp` of the read with respect to the memory weights, then applies the pullback to u and to u_mom, all under `vmap`. Both use the memory-state Jacobian.
  - Its parameter count doesn't depend on P: about 16k for d = 32 without context, against 1.09M for full; about 27k for d = 128, against 17.1M.
  - Per training step it is slower at this size (about 190 GPU kernels against 23). At larger sizes both predictors cost O(rows × P), because ĝ and its loss are P-sized; see the 2026-12-08 entry.
- **Using the SG:** at the end of every non-final window, the loss gets an added surrogate `injection_scale * g_scale[pos] * <h, ĝ(h.detach(), ctx)>`. Here h is the boundary state, which starts chunk `pos`, and ctx is the tokens written by the last chunk. Backprop of this injects ĝ as dL_future/dh.
- **Targets and context:** at the start of every chunk, `track_state()` records:
  - the state, via `get_trackable()`, so that each tensor's `.grad` is its target after backward;
  - its chunk position;
  - a boundary flag: no `grad_fn` means the state crossed a cut;
  - its context: the tokens that produced it. `TitansMemory.write` stashes its `x` when `sg_track` is set and in training mode. `take_sg_context()` hands the tokens over and clears the stash, and `future_loss` reads the same tokens with `peek_sg_context()`.
- **Target scaling: per chunk position.** `g_scale` is a vector over chunk positions, with `ceil(max_ep_len / context_len) + 1` entries. Gradients near the decision are orders of magnitude larger than far from it, so a single scale put the important boundary targets far outside the ±5 clamp (2026-12-08 entry).
  - Each position's EMA (decay 0.99, spike cap `min(rms, 2*g_scale)`) steps **once per batch**, in `end_batch`. It used to step once per window, which let it grow about 6% per batch with 6 windows.
  - A position is initialised from its first targets. Everything avoids GPU syncs.
- **Loss:** **MSE** over all state elements, not Huber. The SG must estimate the *conditional mean* gradient, and Huber pulls towards the median.
- **Optimiser:** a separate AdamW over the predictor parameters only: default lr 1e-3, betas (0.9, 0.99), weight decay 0, `fused=True`, grad clip 1.0. It's zeroed in `before_batch`, gradients accumulate over windows, and it steps once per batch in `after_batch`.
- **Checkpointing:** predictor weights, `g_scale` (now a vector) and the optimiser state are saved in the extension state.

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

---

## 5. Open issues and future work

- [ ] **Scalability of the predictor (main open problem).** **Plan: [`sg_scalable_predictor_plan.md`](sg_scalable_predictor_plan.md)** (probe-structured SG; see the 2026-12-04 design entry). The predictor takes the *entire* flattened memory state (2P = 16.7k) as input and outputs 2P, so its parameters grow as O(P × hidden). This won't scale to larger memories. Original ideas:
  - exploit the structure of MLP gradients (outer products: predict low-rank factors);
  - predict gradients with respect to a smaller interface (reads, keys or values) instead of the full state;
  - per-layer or factorised predictors;
  - condition on summary statistics of the state.
- [ ] **Validate `lr_global = 0.5` at scale:** 10 seeds × 5000 batches. Seed 7's inner ratio was still drifting up (0.55 → 0.92) at 3k. Consider 0.25 for margin.
- [ ] **A descent-guaranteed write.** Evaluate the inner loss after the step, and use `torch.where` to halve the step for samples whose loss rose. Alternatively, use a curvature-normalised (NLMS-style) step. Unlike a fixed `lr_global`, the outer loop can't undo either. Untested.
- [ ] **Log the inner after/before ratio to wandb** every N steps, as an early warning. It costs one extra memory forward per write.
- [ ] **Tune the predictor lr** (default 1e-3) over {3e-4, 1e-3, 3e-3}. Choose by `sg_loss`, which is about the unexplained fraction of gradient variance, plus stability and task success. Consider a lower lr for the 16.7k-wide first layer.
- [ ] **Training-data mismatch in the predictor.** It's trained on every chunk start: W_0, mid-window states with bootstrapped targets, and boundary states. These correspond to different "loss-to-go" horizons. This wasn't the cause of instability (boundary-only training didn't fix it), but it is conceptually inconsistent. *2026-12-08:* target scaling is now per position, but the predictor still has **no position input**. Options: a chunk-position embedding added to the probe tokens, or train only on boundary states.
- [x] **A testbed where the SG is necessary.** *Done 2026-12-08:* corridor 50 (`experiments/xmaze_c50.py`) gives `bptt` 8/8 and `no_sg` 4/9. Original note: on the tmaze config a no-SG control (`injection_scale=0`) solves 10/10 (2026-12-04 Phase 1 entry). Before comparing predictors, find a config where the control fails and full-BPTT (`detach_every=None`) succeeds. Candidates:
  - `detach_every=1` (two cuts, so the cue must survive two windows of writes; Phase 4);
  - a longer corridor or distractor observations, so default writes overwrite the cue;
  - more cue values (`possible_instructions`).
- [ ] **No SG arm beats `no_sg` on c50 (main open problem for the SG itself; 2026-12-08 entries).**
  - [x] *Episode-specific fit, measured in v3:* the predictors do fit it (`cos_centred` 0.5–0.9 for probe), so the "loss rewards only the shared part" hypothesis is refuted.
  - [ ] **Ground-truth oracle (next).** At checkpoints of an SG run, compute the true total-loss gradient at each cut (full BPTT on the same batch and weights). Compare ĝ and the bootstrapped target with it per chunk position, and cue-conditionally (the cue-A − cue-B difference of means). This shows whether any cue credit reaches the early cuts, and whether the targets, the predictor or neither is at fault. If the true early-cut gradient is itself tiny before breakthrough, that would also explain why `no_sg` does as well.
- [x] **A probe capacity arm** *(`probe_ctx_big_v3`: 64 probes, `probe_d_model=64`, `probe_layers=2`)*. Not the limit: it fails on the same seeds as the small one, with no better centred fit.
- [ ] **The full predictor still diverges** (3/5 on c50 v2, with `state_in` about 1e9) despite per-position, per-batch `g_scale`. Drop it as anything but a small-memory baseline, or give it the same structure (project ĝ onto the read Jacobian's range).
- [ ] **Probe predictor fit is bimodal across seeds.** *(On c50 v1 this showed as s3/s4 fitting worse than zero; on v2, with the out-norm read, not yet seen.)* 3/10 seeds fit worse than zero, with near-orthogonal, unspread probes and the momentum ĝ worst. Try: a separate probe lr, more trunk layers, or own probes for momentum (plan §9 Q1–2).
- [ ] **More than one cut.** Only two windows (one SG boundary) have been tested. Multiple cuts make targets bootstrap through several predictors, which is TD-like and has its own divergence risks.
- [ ] **Per-token gates.** The retention gates are currently averaged over the chunk's tokens (`mean(dim=1)`); see the TODO in `TitansMemory.write`.
- [ ] **Multiple inner steps per write**, or a smaller `mini_batch_len`, for a better-conditioned fit. This trades compute and graph depth.

---

## 6. Diagnostics and tooling reference

**Logged SG metrics (wandb `sg/…`).** These were named `train/sg_loss`, `train/sg_hat`, `train/sg_target`, `train/state_in` and `train/g_scale` before 2026-12-04; older runs keep those names. Each metric is now a proper mean over everything since the last log step: Σ total / Σ count.

| Metric | Meaning |
|---|---|
| `sg/loss` | MSE of the predictor on targets / `g_scale`, over all tracked rows. Before 2026-12-04 it was the **sum** of per-window MSEs |
| `sg/loss_boundary`, `sg/loss_inner` | the same, split into boundary states (crossed a cut, bootstrapped targets) and inner states (W_0 and mid-window) |
| `sg/rel_sq_err/<tensor>` | ‖ĝ − g‖² / ‖g‖² for each state tensor (`memory.0.weight`, …, `momentum.2.bias`), about 1 − R². Unlike `sg/loss`, it is not affected by `g_scale` lagging the targets. 1 means ĝ explains nothing; above 1 is worse than predicting 0 |
| `sg/target` | mean \|target / g_scale\|. Steady growth means the true gradients are outrunning the EMA, an early sign of gradient escalation |
| `sg/hat` | mean \|ĝ\| in normalised units; it saturates near the tanh limit when things go wrong |
| `sg/state_in` | mean \|memory state\| at tracked chunk starts. The healthy level is about 0.04–0.09; growth means explosion |
| `sg/g_scale` | the EMA of target gradient RMS, averaged over the rows' chunk positions |
| `sg/g_scale_spread` | max / min of the per-position `g_scale`: the dynamic range one shared scale would have had to cover |
| `sg/cos`, `sg/cos_centred` | boundary rows only (where ĝ is injected): the mean per-row cosine of ĝ and the target, and the same after subtracting the mean over the batch's boundary rows at the same chunk position. The centred cosine scores only the episode-specific part, which is what credit assignment needs |
| `sg/target_centred_frac` | the share of the boundary target energy that is episode-specific. If it is small, a good `rel_sq_err` says little about usefulness |
| `sg/probe_cos` | probe predictor only: the mean pairwise cosine between probes. Near 1 means the probes have collapsed |
| `sg/u_norm`, `sg/u_mom_norm` | probe predictor only: the mean ‖u_i‖ of the memory and momentum cotangents |

**Diagnostic techniques used.** The harnesses were temporary scratch scripts; recreate them from these descriptions.
- **Monkeypatched harness.** Wrap `wandb.init` so it reassigns `wandb.log` to a local collector, because `wandb.init` overwrites any earlier patch. Wrap `TitansMemory.write` to log gates, ‖k‖², the write lr, state/momentum norms and the inner after/before ratio. Override `EpisodeTrainConfig` to `do_wandb=False, checkpoint_path=None`.
- **Exact gradient-path ablation.** In `modify_loss`, compute `autograd.grad(part, params, retain_graph=True)` for one loss component. Subtract it from `.grad` after backward. Gradients are linear, so this removes exactly that path.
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
