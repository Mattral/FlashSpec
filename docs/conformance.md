# Conformance: is your speculative decoding lossless?

Speculative decoding promises the same output distribution as sampling from the
target model alone. Bugs break that promise quietly: the output still looks
fine, but it is drawn from a slightly different distribution. Typical places
for such bugs are the residual distribution after a rejection, the draft
probabilities passed to the verifier, and interactions with other logits
processing such as structured output.

`flashspec.conformance` tests the promise directly. It works with any
implementation that can generate from a Hugging Face model, and it needs no GPU.

```bash
pip install flashspec
python -m flashspec.conformance run --suite transformers --samples 20000 --out report.json
```

## How it works

**Oracle models.** The kit builds two tiny `LlamaForCausalLM` models, a target
and a draft, with a 16-token vocabulary. They are real Llama models (RoPE,
grouped-query attention, KV caches, static caches), so the implementation
under test runs its normal code paths. The draft is a noisy copy of the target;
the noise sets how often drafted tokens are accepted, so both the acceptance
path and the rejection (residual) path are exercised.

**An exact reference.** Because the vocabulary is small, the probability of
every continuation of the next few tokens can be enumerated. The kit runs the
target on every prefix from scratch (no KV cache), applies the sampling
settings exactly as plain sampling does (repetition penalty, then temperature,
top-k, top-p and min-p), and multiplies along each path. This touches none of
the caching, rollback or drafting logic of the implementation under test, which
is what makes it a reference for that logic.

**A pre-registered test.** For each configuration the kit samples `N`
continuations and runs a one-sample Pearson chi-square test against the exact
distribution. The bins are fixed before sampling, from the exact distribution
and `N` alone: each continuation with an expected count of at least 5 gets its
own bin and the rest share one. A sample the reference gives probability zero
(for example a token that top-k removes) fails the case outright. Verdicts use
Holm-Bonferroni at a family-wise alpha of 0.01.

**Controls.** Every suite first runs plain `generate(do_sample=True)` under
some of the same settings. If a control fails, the reference itself is in
doubt and the suite reports `invalid` instead of blaming the implementation.

**Effect size and noise floor.** Each case also reports the total variation
distance between the observed and exact bin frequencies, next to the 99th
percentile of that distance under exact sampling at the same `N`. Values near
the noise floor are noise.

## Suites

| suite | what it runs |
|---|---|
| `transformers` | `generate(assistant_model=...)` with its defaults, with a dynamic and a static cache, temperature, top-k, top-p, min-p and repetition penalty, the heuristic token schedule, a confidence threshold, and prompt lookup |
| `flashspec` | FlashSpec's `SpeculativeEngine` with its default drafter strategy and the bandit |

A setting an engine cannot express is recorded as `unsupported`, never tested
as something else.

`transformers` reads `num_assistant_tokens`, `num_assistant_tokens_schedule` and
`assistant_confidence_threshold` from the draft model's `generation_config`; as
`generate()` arguments they are ignored (up to at least 5.26). The suite sets them
on a copy of the draft's config for each call, and each case records the options
it ran with.

## Results

<!-- BEGIN GENERATED: conformance (scripts/conformance_report.py) -->
**Suite `flashspec`: pass.** N = 20,000 per case, 3 new tokens, seed 0, Holm at a family-wise alpha of 0.01. torch 2.15.0+cpu, transformers 5.26.0, flashspec 0.3.2 at `8d69d19`; [`benchmarks/results/conformance/flashspec-2026-12-06.json`](https://github.com/Mattral/FlashSpec/blob/main/benchmarks/results/conformance/flashspec-2026-12-06.json).

| case | settings | verdict | p-value | TV / noise floor |
|---|---|---|---|---|
| `control-plain-T1` | T=1 | pass (control) | 0.892 | 0.0357 / 0.042 |
| `control-plain-topp0.8` | T=1, top_p=0.8 | pass (control) | 0.749 | 0.0147 / 0.0217 |
| `flashspec-auto-T1` | T=1 | pass | 0.909 | 0.0341 / 0.042 |
| `flashspec-auto-T0.7` | T=0.7 | pass | 0.0161 | 0.0276 / 0.029 |
| `flashspec-auto-topp0.8` | T=1, top_p=0.8 | unsupported | | |
| `flashspec-bandit-T1` | T=1 | pass | 0.111 | 0.0359 / 0.042 |

**Suite `transformers`: pass.** N = 20,000 per case, 3 new tokens, seed 0, Holm at a family-wise alpha of 0.01. torch 2.15.0+cpu, transformers 5.26.0, flashspec 0.3.2 at `666b968`; [`benchmarks/results/conformance/transformers-2026-12-06.json`](https://github.com/Mattral/FlashSpec/blob/main/benchmarks/results/conformance/transformers-2026-12-06.json).

| case | settings | verdict | p-value | TV / noise floor |
|---|---|---|---|---|
| `control-plain-T1` | T=1 | pass (control) | 0.892 | 0.0357 / 0.042 |
| `control-plain-topk5` | T=1.3, top_k=5 | pass (control) | 0.322 | 0.0268 / 0.0304 |
| `control-plain-rep1.3` | T=1, repetition_penalty=1.3 | pass (control) | 0.061 | 0.0373 / 0.0429 |
| `assisted-dynamic-T1` | T=1 | pass | 0.71 | 0.0355 / 0.042 |
| `assisted-dynamic-T0.7` | T=0.7 | pass | 0.788 | 0.0209 / 0.029 |
| `assisted-dynamic-T1.3-topk5` | T=1.3, top_k=5 | pass | 0.703 | 0.0266 / 0.0304 |
| `assisted-dynamic-topp0.8` | T=1, top_p=0.8 | pass | 0.624 | 0.0174 / 0.0217 |
| `assisted-dynamic-minp0.1` | T=1, min_p=0.1 | pass | 0.858 | 0.0161 / 0.0247 |
| `assisted-dynamic-rep1.3` | T=1, repetition_penalty=1.3 | pass | 0.0951 | 0.0419 / 0.0429 |
| `assisted-defaults-T1` | T=1 | pass | 0.842 | 0.0354 / 0.042 |
| `assisted-heuristic-T1` | T=1 | pass | 0.642 | 0.0351 / 0.042 |
| `assisted-confidence0.4-T1` | T=1 | pass | 0.935 | 0.0373 / 0.042 |
| `assisted-static-T1` | T=1 | pass | 0.153 | 0.0375 / 0.042 |
| `assisted-static-rep1.3` | T=1, repetition_penalty=1.3 | pass | 0.431 | 0.038 / 0.0429 |
| `assisted-static-compiled-T1` | T=1 | pass | 0.607 | 0.0352 / 0.042 |
| `prompt-lookup-T1` | T=1 | pass | 0.896 | 0.0341 / 0.042 |

TV is the total variation distance between observed and exact bin frequencies; the noise floor is its 99th percentile under exact sampling at the same N.
<!-- END GENERATED: conformance -->

## Testing another engine

`python -m flashspec.conformance export-oracle DIR` saves the target and draft
with a word-level tokenizer (tokens `t0` to `t15`), so engines that load
Hugging Face checkpoints can serve them. In Python, any callable
`(prompt_ids, new_tokens, settings) -> tuple[int, ...]` can be checked:

```python
import torch
from flashspec.conformance import (
    Case, OracleSpec, SamplingSettings, build_oracle_pair, run_suite,
)
from flashspec.conformance.suites import DEFAULT_PROMPT

target, draft = build_oracle_pair(OracleSpec())

def my_engine(prompt_ids, new_tokens, settings):
    ...  # generate new_tokens tokens with speculative decoding, return the ids

report = run_suite(
    "mine",
    [Case("my-engine-T0.7", lambda: my_engine, SamplingSettings(temperature=0.7))],
    target, torch.tensor(DEFAULT_PROMPT), new_tokens=3, n=20000, seed=0,
)
print(report["verdict"], report["cases"][0]["gof"])
```

## Reading a report

`verdict` is `pass`, `fail` or `invalid`. Each case records its settings,
`p_value`, `statistic`, `df`, `tv_binned`, `tv_null_q99`, `impossible_samples`
with examples, and the time per sample. The `plan` block records alpha, the
correction, `N`, the seed, the prompt and the case list, all fixed before any
sampling.

Before calling a failure a bug, re-run that case with a fresh seed and four
times the samples. A real defect fails again, with a total variation distance
well above the noise floor; then reduce the configuration until the failure
has a single cause.

## Limits

- Batch size 1. Batched engines can still be checked one sequence at a time.
- Small vocabularies only: the reference enumerates every continuation.
  Bugs that only appear with large vocabularies or long contexts are out of
  reach of this method.
- On a CPU, `transformers` skips `torch.compile` for assisted generation, so the
  compiled path is not covered there.
- A pass is evidence at the stated power, not proof: very small deviations can
  hide under the noise floor at the chosen `N`.
- The default continuation is 3 new tokens (`--new-tokens`), so a sequence
  spans only a few draft-and-verify rounds. Bugs that need many rounds, or a
  long rejected history, need a larger `--new-tokens` (the reference grows
  with the vocabulary to that power).
- Run time grows with `N` and the number of cases. At the default `N`, the
  stored reports' per-case seconds add up to about 13 minutes for the
  `flashspec` suite and about 30 for the `transformers` suite.
