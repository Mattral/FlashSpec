# FlashSpec Architecture

## Overview

FlashSpec is a speculative-decoding engine for HuggingFace causal LMs.
What it relies on, in order of importance:

1. **Exact output distribution** — Algorithm 1 (Leviathan et al., 2023) with the
   correct residual distribution (a one-hot draft distribution for prompt
   lookup), and exact greedy. The check is the chi-squared test in
   `tests/integration/test_output_distribution.py`. The CPU test job runs
   that check.
2. **A lean batch-1 step** — one target forward and one device-to-host read
   per step, on static KV caches with CUDA-graph replay when `compile` is on.
3. **Drafter strategies** — the default `"auto"` runs the composite
   `composite-g6-f2` (prompt lookup when the context has a match, else the
   model drafter), chosen by a pre-registered T4 comparison. The online
   UCB1/Thompson bandit over arms is experimental: in its one measurement it
   did not beat the best fixed arm.

The Triton verification kernels (`verify_tokens`, `gather_accepted`) are
experimental and not called on the generation path; see [Kernels](kernels.md).

---

## Batch-1 fast path (moved from the README)

Speculative decoding lets a small "draft" model propose γ tokens that a
larger "target" model checks in one forward pass. FlashSpec's batch-1
step is:

1. the drafter proposes γ tokens (γ incremental forwards on its KV cache);
2. the target runs **one** forward over the pending token(s) plus the γ
   drafts;
3. the accept/reject test runs on the device in PyTorch: Leviathan et al.
   Algorithm 1 rejection sampling at temperature > 0, or the longest
   prefix that matches the target's argmax at temperature 0 (greedy);
4. one device-to-host read per step returns the accept count and the next
   token, and both caches are cropped by integer bookkeeping.

On CUDA with Triton available, `FlashSpecConfig.compile` runs that loop on
static KV caches and replays the fixed-shape drafter decode and target
verify calls as CUDA graphs (`torch.compile(mode="reduce-overhead")`).

Batch-1 fast path (`variant` `"rejection"` or `"greedy"`):

```mermaid
sequenceDiagram
    participant E as SpeculativeEngine
    participant B as Bandit (experimental)
    participant D as Drafter
    participant T as Target

    loop every decoding step
        E->>B: select() → arm index
        E->>D: draft γ tokens (γ forwards on its KV cache)
        E->>T: verify pending + γ tokens [one forward]
        E->>E: rejection_step or greedy_step on the device (PyTorch)
        E->>E: one host read: n_accepted, next token
        E->>D: commit: crop the cache, set the pending token
        E->>T: commit: crop the cache, set the pending token
        E->>B: update(arm, emitted tokens / step seconds)
    end
```

**Batching.** A batch of more than one row uses the generic loop. Rows that accept different numbers of tokens finish the step at different context lengths. Each loop forwards only the largest group of rows that still share a length. Other lengths wait for a later loop. The KV cache is rolled only when that group has a single row. A larger group full-forwards. The returned tensor fills a shorter row with `-1` so the tensor is rectangular. That fill is not an attention mask. The engine does not pad unequal prompts into one masked batch.

**Correctness.** The accept/reject criterion is `u_i < min(1, p(xᵢ)/q(xᵢ))`
computed in log-space to avoid underflow. Rejected positions sample a residual
token from `max(0, p−q) / ‖max(0, p−q)‖₁` (Algorithm 1, Leviathan et al. 2023).
Together these preserve the target distribution exactly.

**Compiled path.** With `FlashSpecConfig.compile` on a CUDA device, the
drafter and target run on preallocated static KV caches; a crop moves the
write position instead of slicing tensors, and the fixed-shape decode and
verify calls replay as CUDA graphs. The prompt prefill stays eager.

### What CI checks

On finite probabilities the output distribution follows Leviathan et al.,
2023, Theorem 1. The CI check is a chi-squared test on discrete token ids.
`tests/integration/test_output_distribution.py` uses fixed pairs with
draft distribution `q` different from target distribution `p`, at gamma
1 and gamma 4. It compares the first emitted token to `p`, and, when
gamma is 4, the second emitted token as well. N is 30,000 and the
vocabulary is 6, so each expected count stays above 5. The critical
value is the chi-square 1% point for 5 degrees of freedom, 15.086. The
same check runs on the PyTorch residual and on a kernel that implements
the same formula. An engine test uses a toy target whose next token
depends on the previous token and compares the first two generated
tokens with sampling from that target. `tests/integration/test_e2e_sampling.py`
is the gamma 1 case where the draft equals the target, so every draft
token is accepted. It does not exercise the residual. A failing
chi-squared test fails the suite.


---

## Sequence diagram — speculative decoding loop

```mermaid
sequenceDiagram
    participant C as Caller
    participant E as SpeculativeEngine
    participant B as Bandit (UCB1/Thompson)
    participant D as DraftModel
    participant T as TargetModel
    participant K as verify_tokens (Triton)
    participant S as rejection_sample

    C->>E: generate(input_ids, max_new_tokens)
    loop until max_new_tokens
        E->>B: select() → arm index
        E->>D: generate_draft(ctx, γ) → draft_ids, draft_logprobs
        E->>T: score_draft(ctx, draft_ids, γ) → target_logprobs
        E->>K: verify_tokens(draft_lp, target_lp, u) → accepted, first_rejection
        E->>S: rejection_sample(...) → accepted_ids, α
        E->>B: update(arm, n_accepted)
        E->>E: ctx = cat(ctx, accepted_ids)
    end
    E-->>C: GenerationResult(output_ids, α, tokens_per_second)
```

---

## Batching

`SpeculativeEngine.generate` keeps one context tensor per row. When those
lengths differ, the loop groups the active rows by context length and
forwards only the largest group. Other lengths run on a later iteration.
There is one bandit choice per loop.

At batch size 1 the drafter and the target keep incremental KV caches
(`flashspec/engine/kv_cache.py`). Each holds the forwarded prefix plus
*pending* tokens: committed to the sequence, not yet forwarded. A step is:

- drafter: `gamma` forwards. The first carries the pending tokens, each
  later one the previous draft token. The last draft token is not
  forwarded.
- target: one forward of `pending + draft` (`1 + gamma` tokens), which
  gives the `gamma` draft rows and the bonus row.
- commit: both caches drop the rejected positions by count (`crop`) and
  queue the residual or bonus token as pending. Nothing is forwarded.
  After a full accept the drafter's pending is `[last draft, bonus]`.
  A drafter the bandit did not pick only queues the step's tokens.

The target prefills the whole prompt with `logits_to_keep=1`, the same
call HuggingFace `generate` makes, and that row scores the first draft
token, so the first verify forward carries only the draft. The drafter
prefills the prompt without its last token, which becomes its first
pending token. `FLASHSPEC_DEBUG_CACHE=1` keeps the cached ids as well and asserts
after every step that cache plus pending equals the accepted sequence.

With `variant` `"rejection"` or `"greedy"`, batch 1 runs a dedicated
loop (`SpeculativeEngine._generate_single`) that reads the device once
per step. `rejection_step` / `greedy_step` leave `[n_accepted,
next_token]` on the device (`exp()` only on the one row the residual or
the bonus needs, one `multinomial` that is either the residual or the
bonus, selected with `torch.where`). A single `tolist()` of that pair
plus the draft ids gives the host what it needs for EOS, the length
check and the cache crop. Accepted tokens are written by index into a
buffer preallocated to `prompt + max_new_tokens + gamma + 1`. The step
latency and the bandit reward (emitted tokens per step-second) use the
clock read right after that `tolist()`, so no `torch.cuda.synchronize()`
runs inside the loop. `config.sampling.seed` seeds a per-call
`torch.Generator`; `seed=None` keeps the global RNG.

`FlashSpecConfig.compile` defaults to `"auto"`: the engine turns the
compiled path on when its device is CUDA, Triton is installed and transformers is 5.4 or later, and
leaves it off otherwise. It logs one line at construction with the
decision and why (`flashspec.utils.device.resolve_compile`). `True`
forces it on any CUDA device; `False` keeps the eager path.

With the compiled path on, the same incremental
path runs on `StaticKvSession` (`flashspec/engine/static_cache.py`): a
HuggingFace `StaticCache` allocated once per model at
`compile_max_cache_len` tokens and reused across calls, so its tensors
keep their addresses. A crop moves each layer's write position back
instead of slicing tensors (stale entries past it are masked by the
causal mask and overwritten by the next forward), and `cache_position`
is computed on the device from that position. The prompt prefill runs
eagerly; the fixed-shape calls (drafter decode of 1 or 2 tokens, target
verify of `gamma` or `1 + gamma` tokens) go through
`torch.compile(model.__call__, mode="reduce-overhead")`, which replays
them as CUDA graphs.

When the batch has more than one row, the drafter and the target roll
their caches by comparing token ids, and only when the group that runs
has one row (`len(idxs) == 1` in `flashspec/engine/speculative.py`). A
larger group full-forwards. A model that cannot continue from
`past_key_values` disables the cache and stays on the full forward.
The cache is not a padded multi-row batch.

The returned `output_ids` tensor is rectangular. A row that produced fewer
than `max_new_tokens` ids is filled with `-1`. Callers drop those
positions. The fill is not an attention mask. This engine does not pad
unequal prompts into one batch and does not build a padding mask.

---

## Component diagram — module dependencies

```mermaid
graph TD
    U[utils<br/>config · logging · device]
    K[kernels<br/>verify_kernel · gather_kernel<br/>_reference]
    SA[sampling<br/>rejection · greedy · typical (lossy)]
    BA[bandit<br/>UCB1 · Thompson · Oracle]
    ME[metrics<br/>acceptance · throughput · latency]
    EX[export<br/>onnx]
    EN[engine<br/>drafter · verifier · SpeculativeEngine]

    U --> K
    U --> SA
    U --> BA
    U --> ME
    U --> EX
    U --> EN
    K --> SA
    K --> EN
    SA --> EN
    BA --> EN
    ME --> EN
    EX --> EN

    style K fill:#f9a,stroke:#c66
    style EN fill:#adf,stroke:#36a
    style BA fill:#afa,stroke:#393
```

Import direction is strictly bottom-up: `utils → kernels → sampling → bandit → metrics → export → engine`.
No layer may import from a layer above it.  Enforced by `import-linter` in CI.

---

## Module hierarchy

```
flashspec/
├── utils/          Low-level: config (Pydantic v2), logging (JSON), device
├── kernels/        Triton verify_kernel, gather_kernel; _reference (tests only)
├── sampling/       rejection.py (Algorithm 1), greedy.py, typical.py (lossy)
├── bandit/         base.py (ABC), ucb.py, thompson.py, oracle.py
├── metrics/        acceptance.py, throughput.py, latency.py
├── export/         onnx.py
└── engine/         drafter.py (protocol + registry), verifier.py, speculative.py,
                    ngram.py (prompt-lookup drafter)
```

---

## Correctness guarantee

**Theorem** (Leviathan et al., 2023, Theorem 1): The output distribution of
`SpeculativeEngine.generate()` is identical to autoregressive sampling from
the target model `p`, regardless of the draft model `q`.

**Why?** At each draft position `i`:

1. The draft token `x_i ~ q(· | ctx)` is accepted with probability
   `min(1, p(x_i) / q(x_i))`.
2. If rejected, a residual token is sampled from the adjusted distribution
   `max(0, p - q) / ||max(0, p - q)||₁`.

The resulting marginal distribution over accepted tokens is exactly `p`.

**Implementation invariants in this codebase:**

- The residual distribution is computed as
  `torch.clamp(p - q, min=0.0) / denom.clamp(min=1e-9)` — no temperature,
  no softmax applied to the residual (verified by `test_sampling.py`).
- Model-drafter acceptance probabilities are computed in log-space:
  `accept_prob = exp(log_p - log_q).clamp(max=1.0)` — never `p / q` directly.
  The one-hot (prompt-lookup) case uses `p(x)` directly, since `q(x) = 1`
  (see below).
- The Triton kernel and pure-PyTorch reference produce identical boolean masks
  to within `atol=1e-5` (float32) / `atol=1e-3` (bfloat16), verified by
  `tests/unit/test_verify_kernel.py`.
- `tests/integration/test_output_distribution.py` is the chi-squared check
  that emitted tokens follow `p` when `q` differs, at gamma 1 and 4
  (N=30,000, vocabulary 6, df=5, 1% point 15.086), plus one toy target
  whose next token depends on the previous token.
  `tests/integration/test_e2e_sampling.py` only covers draft equal to
  target, where every gamma-1 draft token is accepted.

**Prompt lookup (deterministic drafter).** `NgramDrafter` proposes each
token with probability one, so its `q` is one-hot on the proposal `x`.
The same two rules then read: accept with probability `min(1, p(x))`, and
on a rejection sample `max(0, p - onehot(x))` normalised, which is `p` with
`x` removed. `rejection_step_onehot` evaluates this in probability space
(no `log 0`) through the same residual code, with no smoothing of `q`.
A proposal may be shorter than gamma (the length is a device tensor):
positions past it are forwarded through the target for a fixed shape,
cropped from the cache, and never accepted. A step with no proposal is a
plain decode step. `tests/integration/test_output_distribution_ngram.py`
runs the chi-squared checks for it and also swaps in two wrong residuals
to show that the checks fail on them.

---

## Expected tokens per target forward

With a constant acceptance rate α and speculation length γ, the expected
number of tokens per target forward is

```
(1 - α^(γ+1)) / (1 - α)
```

At α = 0.75 and γ = 4 this is about 3.05. The product γ·α+1 is a different
approximation and is not this expectation. The figure is the expectation
under that constant rate. It is not a measured speedup. The committed CPU
and Tesla T4 pairs are slower than autoregressive decoding.

---

## References

1. Leviathan et al. (2023), "Fast Inference from Transformers via Speculative
   Decoding", arXiv:2211.17192 — Algorithm 1, Theorem 1.
2. Auer et al. (2002), *Machine Learning* 47(2-3) — UCB1 regret bound.
3. Cai et al. (2024), arXiv:2401.10774 — Medusa. Not implemented here.
4. Li et al. (2024), arXiv:2401.15077 — EAGLE. Not implemented here.
