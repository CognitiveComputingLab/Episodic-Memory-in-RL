# Plan: a scalable synthetic-gradient predictor (probe-structured SG)

*Status (2026-12-08): Phase 0 done (gate passed). Phase 1 was inconclusive on tmaze (the no-SG control also solves). Corridor 50 is now the testbed (`bptt` 8/8, `no_sg` 4/9). There, the probe predictor (with the output-norm read) is **stable** (no divergences, against 3/5 for full), but **no SG arm beats `no_sg`**. Context conditioning (Phase 2) and 4× capacity make no difference, and the predictors already fit the episode-specific part of their targets. The suspect is now the bootstrapped targets. Next: a ground-truth oracle against full-BPTT gradients. See the log's 2026-12-08 entries.*

*The training code was refactored on 2026-12-16. File paths, hook names and config options below are those of git tag `pre-training-refactor`; the current design is in [`training_contracts.md`](training_contracts.md) and Section 2 of the log.*

**Read first:** [`synthetic_gradients_log.md`](synthetic_gradients_log.md). Section 2 describes the current SG system; Sections 3–4 explain why it looks the way it does. This plan assumes that context. Record your progress as dated entries in Section 3 of that log, and update its Section 2 when the design changes.

---

## 1. Problem

`FullStatePredictor` (`trainers/EpisodeTrainer/SyntheticGradientExtension.py`) is O(P) at **both ends**:

- **Input:** it reads the whole flattened state (memory weights + momentum, 2P = 16 704).
- **Output:** it emits a 2P vector.

That is 2P → 32 → 2P, about 1.07M parameters for an 8.4k-parameter memory. Its size grows as O(P × hidden), so it cannot scale to larger memories.

## 2. Decision in one paragraph

Keep the synthetic gradient **on the carried memory state**, as now. The targets stay `h.grad` from the next window, and that pipeline is unchanged. Only the **form** of the predicted gradient changes:

- The predictor outputs n *probe* points p_i and n *cotangents* u_i, all of size d.
- The P-sized gradient is produced by the memory's own Jacobian:

```
ĝ_h = ∇_h Σ_i ⟨ M_h(p_i), u_i ⟩        (p, u held fixed)
```

The probes also serve as the predictor's input: it sees the state only through the reads r_i = M_h(p_i). Parameters are O(n·d + d²), independent of P. Compute is about n memory reads.

---

## 3. Rejected alternative: synthetic gradients at the write interface

This was considered and rejected; do not drift back to it. The idea was to predict dL_future/dk_t, dv_t, dlr_t, dm_ret, ds_ret for each write, with a token-aligned transformer head per write mechanism. Reasons for rejecting it:

1. **It breaks the bootstrap chain once there is more than one cut. This is the decisive reason.**
   - A window's writes form h_out = F(h_in; k, v, lr, m_ret, s_ret).
   - Interface SGs give gradients for every argument of F except `h_in`.
   - Under the product rule, h_out = m·h_in + … gives the gate the scalar ⟨h_in, g⟩. The *P-vector* m·g, which says "this memory content matters later", belongs to h_in, and nothing produces it.
   - So with windows W0 | W1 | W2, a cue written in W0 and read in W2 gets no credit. W1's backward never gives h1 any W2 information, so W0's predictor targets contain none.
   - The current single-cut T-maze would **not** show this failure.
2. **Targets are expensive.** The target for dL/dk_t is J_{t→T}ᵀ·g_h. Computing it means keeping W0's memory-path graph until W1's backward, or recomputing it: BPTT over two windows on the memory path.
3. **W_0 gets no credit across the cut.** It reaches h only through the retention product, not through any write.
4. **The predictor would have to learn the write Jacobian,** which autograd computes exactly for free.

**Why the state-space version doesn't have these problems.** The carried state is the only quantity that becomes a leaf at the start of the next window, so it is the only place targets are free. And backprop from ĝ_h through the window's writes produces the exact write-interface gradients anyway.

---

## 4. The mechanism

### 4.1 Why this form is right

**Linear memory M_W(q) = Wq.** A future read at query q_j, whose output receives backprop signal δ_j, contributes d⟨Wq_j, δ_j⟩/dW = δ_j q_jᵀ, which is independent of W. Future writes contribute the same form, (G k_j) k_jᵀ. The true future gradient is therefore Σ_j δ_j q_jᵀ, and ĝ = Σ_i u_i p_iᵀ can represent it **exactly**, with p ≈ future queries and u ≈ backprop signals at them.

**The 2-layer MLP memory M(q) = W₂·gelu(W₁q).** Autograd gives the same structure per probe:
- ∂/∂W₂ = u ⊗ gelu(W₁p)
- ∂/∂W₁ = (W₂ᵀu ⊙ gelu'(W₁p)) ⊗ p

This is approximate, because the Jacobian is taken at the current state rather than at the future state, which later writes will have shifted. Each layer's ĝ has rank ≤ n.

An equivalent way to read it, useful as intuition: with u_i = M_h(p_i) − y_i, ĝ is the gradient of a *virtual write*, "the future wants the memory to answer y_i when asked p_i". Predict u directly, not y, so that u doesn't depend on the read's scale.

### 4.2 Predictor architecture (suggested)

```
z_i  (n learnt tokens)
  └─[Phase 2] z ← z + CrossAttn(z, x_ctx) (+FFN)   condition on context
p_i  = Linear(z_i)  → RMS-norm with qk_norm's weight, DETACHED
r_i  = M_h(p_i)     raw memory output, BEFORE out_norm, detached
t_i  = z_i + Linear(r_i) → 1–2 small attention/FFN layers over the probe tokens
u_i      = head_mem(t_i)        zero-init
u_i^mom  = head_mom(t_i)        zero-init  (the momentum state has the same shape → same probes, own cotangents)
ĝ_mem = ∇_{h_mem} Σ⟨M_{h_mem}(p_i), u_i⟩
ĝ_mom = ∇_{h_mem} Σ⟨M_{h_mem}(p_i), u_i^mom⟩   (the Jacobian is evaluated at the memory state)
```

Notes:

- **Probe projection.** If the probes are free, unconditioned parameters (Phase 1), `Linear(z)` is redundant; use p_i as parameters directly. The projection matters once z is conditioned on x, where it mirrors the model's `q_proj`.
- **Normalisation.** Pass the probes through the same RMS norm the memory uses for queries, so they live in the memory's input distribution.
- **Zero-init heads.** These give ĝ = 0 at the start, matching the current behaviour.
- **Scale of the reads.** Don't apply a per-sample scale normalisation to the reads r_i before the network (log lesson 1, on scale-invariant predictor inputs). A fixed or learnt non-per-sample scale is fine.
- **Output clamp.** Keep a bound on the output. Applying the existing elementwise `5 * tanh(ĝ / 5)` to the computed ĝ (in g_scale units) is the simplest option, and it caps ĝ even though J grows with the state's scale. A per-layer norm soft-clip is an alternative.
- **Other memory types.** `torch.func.grad` over the memory-state TensorDict gives per-tensor gradients, biases included, for any memory MLP, so nothing here is specific to the 2-layer MLP.

### 4.3 Training

The targets are unchanged: the `.grad` of the leaves tracked at chunk starts, divided by `g_scale`.

```
p, u  = net(x_ctx, reads)
ĝ     = vmap(grad(S))(h_detached, p, u)     # S = Σ⟨M_h(p_i), u_i⟩; differentiable w.r.t. p, u
loss  = mse(clamp(ĝ), target / g_scale)    # in the full P space, as now
```

- ĝ is linear in u. The gradient into p goes through J's dependence on p, which is a double backward; `torch.func` composes this. The P-space MSE is O(P) per sample, which is fine.
- The (p, u) decomposition isn't unique. That doesn't matter, because only ĝ is scored.

### 4.4 Injection

Mostly unchanged.

- Compute ĝ from **detached** inputs, clamp it, scale by `g_scale`, and detach the result.
- Then add `⟨h, ĝ⟩` exactly as `future_loss` does now, using `flat_state()`.
- `torch.func.grad` ignores an outer `torch.no_grad()`, so detach the inputs explicitly rather than relying on the context manager.

---

## 5. What stays the same

- `EpisodeTrainer.iter` structure, the detach position (end of window), `before_chunk` tracking, `modify_loss` injection and `post_backward` predictor training.
- `g_scale` EMA with the spike cap, MSE loss, the separate AdamW over predictor parameters only, grad clip, and checkpointing of the predictor, `g_scale` and the optimiser.
- `FullStatePredictor` **must remain selectable**, through a constructor or config option such as `predictor="full" | "probe"`, so the two can be compared head to head.

---

## 6. Pitfalls (each one has bitten a similar system, or will)

1. **Gradient leakage into model parameters.**
   - `post_backward` calls `sg_loss.backward()` *before* the main optimiser step.
   - The predictor loss now touches `qk_norm` and possibly `out_norm`. Any non-detached model tensor will accumulate `.grad` that the main optimiser then applies.
   - Use detached copies everywhere: the state leaves, the norm weights (`F.rms_norm(p, (d,), weight=qk_norm.weight.detach(), eps=...)`) and x.
   - **Add a test:** snapshot all model `.grad`s, run `predictor_loss().backward()`, and assert they are unchanged.
2. **Don't put `out_norm` in the probe path.** Probe the raw memory output and let u absorb the normalisation's Jacobian. Its learnable gain would otherwise be a leak path, and the log warns against scale-invariant paths in the SG.
3. **Pair the context with the state correctly.**
   - The context x for a state is the chunk whose *write produced* that state.
   - The boundary state h1 is injected at the end of W0 and tracked again at the start of W1. Both uses must see the same x: chunk 1's tokens.
   - Suggestion: when `sg_track` is set, `TitansMemory.write` stashes `x.detach()` (its `x` argument is the chunk's tokens). `track_state` then records (leaves, stashed_x). `reset_state` / `reset_state_at` clear the stash, so the fresh W_0 uses a learnt "empty context" token.
   - Writes are currently one call per chunk (`mini_batch_size=15` raw tokens = 1 chunk). If several write calls happen per chunk, concatenate.
4. **Lesson 1 from the log.** The SG surrogate is linear in h, and ĝ now also depends on h through J. Keep the output bounded (§4.2) and watch `state_in` and `sg_hat` for runaway growth.
5. **Cost.** The double backward and n probes per sample add kernel launches, and training is launch-bound (see the log). Measure batches/s against the full predictor. Use `vmap` over the batch, not Python loops.

---

## 7. Phases

Each phase ends with a log entry. Follow the log's practical constraints: run at most about 4 processes in parallel; for tests, run with `do_wandb=False, checkpoint_path=None` rather than the real run command.

### Phase 0: oracle test (before building the predictor)

**Question:** how much of the true target can any probe-structured ĝ represent?

- **Collect data.** Train the current system (seed 0, `experiments/tmaze.py` config) past the breakthrough, about 1000–1500 batches. Dump (state, target) pairs from `predictor_loss`, keeping boundary states separate from mid-window and W_0 states.
- **Fit three variants**, minimising relative error ‖ĝ − g‖²/‖g‖², for n ∈ {1, 2, 4, 8, 16, 32}:
  - **(a) Per-sample probes.** Free (p, u) for each sample. This is an upper bound for the architecture.
  - **(b) Shared probes.** One set of p shared across samples, u per sample. This tells you whether constant learnt probes (Phase 1) are enough.
  - **(c) SVD reference.** The rank-n SVD energy of each layer's gradient matrix. This is a loose upper bound for any rank-n per-layer form.
- **Bar for comparison.** The relevant bar is not perfection but the full predictor's achieved `sg_loss` (≈ 1 − R²), so record that too.
- **Gate.** Proceed if (a) at moderate n (≤ 16) explains at least as much variance as the full predictor does. If it doesn't, stop and report before going further.

### Phase 1: minimal probe predictor

- Constant learnt probes (no x). u comes from an MLP or small attention over the reads r_i, with separate heads for memory and momentum.
- Use n from Phase 0.
- **Compare with `FullStatePredictor` on 10 seeds × 3000 batches:**
  - solve rate (loss below ≈ ln 2 / 12 ≈ 0.058);
  - batches to breakthrough;
  - divergences;
  - `sg_loss`;
  - batches/s;
  - predictor parameter count.
- **Success:** solve rate and stability no worse than the full predictor.

### Phase 2: context conditioning

- Add cross-attention from the probe tokens to the stashed chunk context x.
- Add a chunk-position embedding. This also addresses the log's open issue on training-data mismatch, where the predictor has no position input.
- Ablate each addition against Phase 1.

### Phase 3: scale

- Increase the memory size (`ff_mult` in `titans_mlp`, and/or `embed_dim`) until `FullStatePredictor` becomes impractical.
- Show that the probe predictor's parameter count stays flat and that it still trains.
- Report wall-clock and GPU memory for both predictors.

### Phase 4: more than one cut

- With `detach_every=1`, the 12-step episode becomes three windows [0–4] | [5–9] | [10–11]. The cue is in W0 and the decision in W2, so credit must bootstrap across **two** SG boundaries.
- Run both predictors.
- This is the first test of multi-cut bootstrapping, which is an open issue in the log, and it is the case the write-interface design (§3) would have failed.
- Expect TD-like instability. Note whether targets need a discount: `SyntheticGradientConfig.bootstrapping_discount` exists but isn't wired up.

---

## 8. Diagnostics to add

- Keep the existing `train/sg_*` metrics. Add:
  - **Per-layer relative error** ‖ĝ − g‖/‖g‖, separately for memory and momentum.
  - **Probe statistics:** the mean pairwise cosine between probes (to detect collapse), and the cosine between probes and the model's actual `q_proj` read queries in the next window (are the probes finding the future questions?).
  - **‖u‖.**
- Split `sg_loss` into boundary states and non-boundary states. They have different targets, real versus bootstrapped.

## 9. Open questions for the implementer to report on

- **Momentum.** Is the momentum gradient well captured by sharing the memory Jacobian with separate cotangents? Or does it need its own probes?
- **Lower predictor lr for probes.** Does the double-backward path into p need a lower lr than the path into u?
- **Which states to train on.** Should the predictor train on boundary states only, now that positions can be given (Phase 2)?
- **Hybrid.** Is a small unstructured correction worth adding, for example a per-tensor learnt scalar times ĝ, if Phase 0 shows a systematic gap?
