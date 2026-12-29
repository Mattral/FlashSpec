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

**Controls.** The built-in suites first run plain `generate(do_sample=True)`
under some of the same settings; in your own suite, add one with
`Case(..., control=True)`. If a control fails, the reference itself is in
doubt and the suite reports `invalid` instead of blaming the implementation.
A suite in which no test case ran (only controls, or every test unsupported)
is also `invalid`: it has checked nothing. When
`N` is too small for a case, all its possible continuations share one bin and
the chi-square test cannot reject; the case gets the verdict `untested`, and a
suite with an untested test case and no failure is `invalid`.

**Must-fail controls.** A case marked `Case(..., must_fail=True)` runs an
engine setting known to change the distribution, such as a lossy
verification mode. It must be rejected at the strictest threshold any test
faces (alpha divided by the number of tests that ran); if it passes, the test
lacks the power the suite claims and the suite is `invalid`. They are
optional; a suite that declares them but runs none of them is `invalid`.

**Effect size and noise floor.** Each case also reports the total variation
distance between the observed and exact bin frequencies, next to the 99th
percentile of that distance under exact sampling at the same `N`. Values near
the noise floor are noise.

**Delta.** `delta` is the smallest binned total variation distance that the
case's test rejects with about 90% probability, at the strictest threshold its
family faces. This uses a large-sample approximation. With hundreds of bins the
probability is lower for some shapes, namely deviations that move mass from
rare continuations to common ones. Delta depends on `N`, the bins and the
number of cases. Read a pass together with it: smaller deviations can
go unnoticed, and so can changes among the continuations that share the pooled
bin (`pooled_prob` is their total probability). A case with one bin has no
delta and only checks for impossible samples.

**False findings.** A correct sampler can fail by chance. With exact p-values,
Holm keeps the probability that a run reports at least one such finding at 1%
or less. The p-values come from the chi-square distribution, which is an
approximation when bins expect only a few samples, so the real probability
differs a little. The table gives it for the finished, frozen vLLM and SGLang
runs that stored their bins. Tests with one bin cannot fail this way, which
lowers the rate: 10 of 30 tests in `conformance_vllm_1b` and 14 of 70 in
`conformance_sglang_1b`. The greedy checks involve no sampling and are not
included. No verdict changes. Where the rate is above 1%, a finding is slightly
easier to get by chance, which is one reason to repeat a finding with new seeds
before calling it a bug.

<!-- BEGIN GENERATED: false-alarms (scripts/conformance_report.py) -->

| run | tests | chance of a false finding from the sampling tests | nominal |
|---|---|---|---|
| `conformance_vllm_1a` | 4 | 1.20% (standard error 0.02%) | 1% |
| `conformance_vllm_1b` | 30 | 0.77% (standard error 0.03%) | 1% |
| `conformance_sglang_1b` | 70 | 1.03% (standard error 0.04%) | 1% |
| `conformance_sglang_1c` | 12 | 1.20% (standard error 0.02%) | 1% |
| `conformance_vllm_2` | 44 | 1.28% (standard error 0.03%) | 1% |
| `conformance_vllm_3` | 22 | 1.26% (standard error 0.03%) | 1% |
| `conformance_vllm_3a` | 1 | 1.12% (standard error 0.01%) | 1% |
| `conformance_vllm_4` | 41 | 1.27% (standard error 0.04%) | 1% |

Simulated with 1,000,000 draws per set of bins ([`benchmarks/results/conformance_false_alarms.json`](https://github.com/Mattral/FlashSpec/blob/main/benchmarks/results/conformance_false_alarms.json), written by `scripts/conformance_false_alarms.py`).
<!-- END GENERATED: false-alarms -->

## The rounds test

This test is newer than release 0.6.0.

The output test can miss a small error in the acceptance step. For a draft model
with standard verification, the kit therefore also tests how many verification
rounds the engine needed. Each round adds its accepted drafts and one more
token, so for a given output length fewer rounds mean more accepted drafts.
Drafts beyond the last token or beyond EOS do not change the number of rounds.

The probability of each number of rounds is computed from the same exact
distributions as the reference, and the total over a case is tested against it
(two-sided, exact p-value, Holm over the test cases at the same `alpha`). The
result is separate from the output's: `report["rounds"]["verdict"]`, and per
case `rounds` with the `expected` and observed rounds per request, the `p_value`
and `detectable`, the shift found with about 90% probability. With both tests, a
correct engine fails one of them by chance with a probability of up to about
`2 * alpha`.

What a failure means depends on the output test. If the output passes, the engine
accepts drafts at another rate than standard verification of the declared drafts
would: the draft model may sample from another distribution than declared, which
only costs speed, or the acceptance step has an error too small for the output
test. If the output fails too, look at the output first, since other tokens also
lead to other rounds.

`transformers` 5.26 is an example of the first kind. It applies the draft
model's temperature, top-k, top-p and min-p twice
([huggingface/transformers#52027](https://github.com/huggingface/transformers/issues/52027)).
The output stays right. The `transformers` suite declares this (`warp_twice`) for
versions before 5.28, so its draft-model cases pass on 4.57.1 and 5.26, which we tested.
The whole suite needs 5.x: on 4.57.1 prompt lookup without an EOS token crashes inside
`transformers`.

The test does not cover block verification, token matching (draw from the target
and accept a draft that is equal), n-gram drafts or draft trees. Leave out
`drafting` for those and set `speculative=True`; they then report `not modelled`.
With scikit-learn installed, `transformers` changes its confidence threshold
between rounds, so the two cases that use one are not modelled either. An error limited to the last output position cannot show,
because one token follows either way.

A suite is `invalid` if a case marked `speculative` accepted no draft at all,
unless the exact distribution predicts that: its output test would pass without
testing speculative decoding. This needs an engine that counts its drafts; where
it does not, the case reports `not counted` and nothing is checked.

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

### vLLM and SGLang

The suites `vllm` and `sglang` start the engine themselves. They are newer than
release 0.6.0, so install flashspec from GitHub into the environment that has the
engine. pip would keep an installed 0.6.0 without `--force-reinstall`, because the
development version has the same number.

```bash
pip install --force-reinstall --no-deps "flashspec @ git+https://github.com/Mattral/FlashSpec"
python -m flashspec.conformance run --suite vllm --out report.json
```

The suite saves an oracle pair to a temporary folder, starts one engine at a time
from it and shuts each down before the next. It draws four new tokens, since both
engines draw the first one without drafts, and uses a draft close to the target
(`--draft-noise 0.1`), so that drafts are both kept and rejected.

| Suite | Test cases | Must fail |
|---|---|---|
| `vllm` | a draft model that proposes its most likely token (6 settings) or samples (4 settings); block verification (1) | FLy, vLLM's lossy verification |
| `sglang` | a `STANDALONE` draft model (4 settings); n-gram drafts with a cache flush every 128 requests (2) | the draft model with `speculative_accept_threshold_acc=0.5` |

The rounds test covers the draft-model cases, except block verification.

`--engine-arg KEY=VALUE` passes an argument to every `LLM(...)` or `Engine(...)` the
suite builds, with the value as JSON, for example `--engine-arg enforce_eager=true`
or `--engine-arg gpu_memory_utilization=0.5`. The report records these arguments and
the engine's version. The suite refuses arguments that its cases set themselves,
such as the model, the seed and the speculative options, and any `dtype` other than
float32 and float16: the reference uses float32, and bfloat16 rounds too coarsely
to match it.

What to expect:

- SGLang 1.0.1 fails the n-gram cases because of
  [sgl-project/sglang#43725](https://github.com/sgl-project/sglang/issues/43725). The
  issue was closed for inactivity; the fix,
  [sgl-project/sglang#43742](https://github.com/sgl-project/sglang/pull/43742), is still open.
- SGLang 1.0.1 also fails the rounds test. Its `STANDALONE` draft model does not
  see the first prompt token, as
  [sgl-project/sglang#61392](https://github.com/sgl-project/sglang/pull/61392)
  describes and proposes to fix. The output stays right; fewer drafts are accepted.
- On a GPU, vLLM 0.35.0 and 0.36.0 can stop with "index out of bounds" (see
  [Testing another engine](#testing-another-engine)). `--engine-arg enforce_eager=true` avoided it in our test of 0.35.0.
- Both suites have run on a Colab T4 with the default 20,000 samples per case. The plan,
  written before the run, is
  [`conformance_live_1.yaml`](https://github.com/Mattral/FlashSpec/blob/main/benchmarks/configs/conformance_live_1.yaml);
  the reports are in
  [`conformance_live/colab-t4-1`](https://github.com/Mattral/FlashSpec/tree/main/benchmarks/results/conformance_live/colab-t4-1).
  vLLM 0.36.0 with `enforce_eager=true` passes both tests. SGLang 1.0.1 fails the two
  n-gram cases and the rounds test of all four draft-model cases; everything else in that
  suite passes. Both lossy controls fail, as they must.
- A third run, without `enforce_eager=true` and with 4,000 samples per case, passed on vLLM
  0.36.0 and did not hit the crash above. That does not show that the crash is gone.
- On a laptop CPU, with vLLM 0.35.0, some of vLLM's Triton kernels crash or give wrong
  results: we ran top-k and top-p with vLLM's PyTorch code instead, and block
  verification fails there.
- The [results](#results) below come from separate scripts with more cases.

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

### vLLM

These runs check vLLM's speculative decoding with a draft model: greedy and
probabilistic drafts, each with standard and block verification, and plain
sampling, each against the exact reference distribution. Each run was written
as a config in `benchmarks/configs/` and committed before it ran. The must-fail
controls are FLy verification, which is lossy by design, and in the first run
also a synthetic distortion. `conformance_vllm_1a` re-ran the oracle pair and
setting with the smallest p-values of the first run, with fresh seeds and more
samples. `conformance_vllm_1b` adds FlashInfer's fused top-k/top-p sampler,
which the first image did not have, and counts the rows it draws. FLy changes
the rejection sampler, so in that run it shows the test's power there, not on
the fused sampler.

`conformance_vllm_2` adds drafts without a draft model (`ngram`, and `suffix`
with and without its store of earlier responses), presence and frequency
penalties, and one setting that combines temperature, top-p and all three
penalties. Its engines ran with CUDA graphs enabled, vLLM's default, but the
run did not record how many batches used one. Its must-fail
controls are n-gram drafts with FLy verification, and plain sampling with the
presence and frequency penalties left out. The config was revised once before
the scored run, after a code review and a small trial; its header lists the
changes. A second small trial ran the revised config, which did not change
after it.

`conformance_vllm_3` counts the target model's batches by CUDA graph mode and
is invalid when too few used one. It ran on a Colab T4 with a patched vLLM:
the change proposed in
[vllm-project/vllm#76906](https://github.com/vllm-project/vllm/pull/76906),
without which a first trial crashed (see the vLLM adapter below). The patch
clears padded rows of the draft model's input. The must-fail controls, n-gram
drafts with FLy verification, have no draft model and do not use the patched
file. After a second trial, and
before the scored run, the least share of batches on full graphs was lowered
from 0.5 to 0.25; the trial had 0.44 to 0.58, and all of those batches used a
graph. The smallest p-value belongs to `prob-block` at T=1. The same case had a
low p-value in the trial (0.021), but the two runs deviate in unrelated
directions, and it passed on an A10G in runs 1 and 2 (0.88 and 0.72).

`conformance_vllm_3a` repeats that case alone, with fresh seeds and ten times
the samples. It passes with a p-value of 0.48, so the low value in
`conformance_vllm_3` is consistent with chance at this power. Its must-fail
control is FLy verification with the draft model, which runs the patched file,
and it fails as it should.

`conformance_vllm_4` checks `draft_temperature_scale`, new in vLLM 0.36.0: the
draft model samples at the target's temperature times the scale. That changes
how many drafts are accepted, and must not change the output. The run covers no
scale, 0.5, 2, 0.001 (vLLM raises a draft temperature below 0.01 to 0.01) and 0
(greedy drafts), each with standard and block verification. In the `hot` and
`greedy` methods, requests at temperature 2 or 0 share the batches, because vLLM
keeps the draft temperature per request slot. To read the result:

- A draft temperature that is wrong both for drawing and for verifying leaves
  the output exact. The config therefore predicts the accepted drafts of every
  speculative test case, and a count too far from its prediction voids the run.
  The counts of the `hot` and `greedy` methods include the added requests, so they
  are about twice as high.
- The must-fail controls run vLLM with a built-in mistake
  (`scripts/vllm_mistakes.py`): drafts drawn at the target's temperature, or at
  the draft temperature of the neighbouring slot, and verified with the right one.
- vLLM is patched as in `conformance_vllm_3`. Without the patch, 0.36.0 still
  has that crash (`benchmarks/configs/vllm_stale_padding_3.yaml`).
- The plan was revised after a code review, while a first trial was running, and
  before the scored run. The predicted counts come from a simulation
  (`scripts/draft_temperature_effect.py`), not from the trial. A second trial ran
  the methods that changed, and the plan did not change after it.

<!-- BEGIN GENERATED: conformance-vllm (scripts/conformance_report.py) -->
**`conformance_vllm_1` on NVIDIA A10: NO_DEVIATION_DETECTED.** vLLM 0.35.0, torch 2.14.0+cu130, N = 50,000 per case, seed 1. Tests: 56 of 56 pass after Holm, 8 of them checked for impossible samples only (smallest uncorrected p 0.0244). Controls: 28 of 28 pass. Must-fail controls: 24 of 24 fail (smallest TV 0.0411). Greedy checks: 10 of 10 match. [`benchmarks/results/conformance_vllm/a10g-main/20261221T142622Z/report.json`](https://github.com/Mattral/FlashSpec/blob/main/benchmarks/results/conformance_vllm/a10g-main/20261221T142622Z/report.json).

| setting | tests | smallest p | largest test TV | delta |
|---|---|---|---|---|
| T=1 | 8 of 8 pass | 0.278 | 0.0149 | 0.0226 |
| T=0.7 | 8 of 8 pass | 0.2 | 0.00856 | 0.0191 |
| T=1, top_k=4 | 8 of 8 pass | 0.293 | 0.0128 | 0.0209 |
| T=1, top_p=0.8 | 8 of 8 pass | 0.282 | 0.00623 | 0.0143 |
| T=1, min_p=0.1 | 8 of 8 pass | 0.229 | 0.00718 | 0.0152 |
| T=1, repetition_penalty=1.3 | 8 of 8 pass | 0.0244 | 0.0154 | 0.0238 |
| T=1, top_p=0.01 | 8 of 8 pass | one bin | 0 | impossible samples only |

**`conformance_vllm_1a` on NVIDIA A10: NO_DEVIATION_DETECTED.** vLLM 0.35.0, torch 2.14.0+cu130, N = 200,000 per case, seed 1000. Tests: 4 of 4 pass after Holm (smallest uncorrected p 0.0625). Controls: 1 of 1 pass. Must-fail controls: 1 of 1 fail (smallest TV 0.156). Greedy checks: 5 of 5 match. [`benchmarks/results/conformance_vllm/a10g-1a/20261221T152054Z/report.json`](https://github.com/Mattral/FlashSpec/blob/main/benchmarks/results/conformance_vllm/a10g-1a/20261221T152054Z/report.json).

| setting | tests | smallest p | largest test TV | delta |
|---|---|---|---|---|
| T=1, repetition_penalty=1.3 | 4 of 4 pass | 0.0625 | 0.00938 | 0.0124 |

**`conformance_vllm_1b` on NVIDIA A10: NO_DEVIATION_DETECTED.** vLLM 0.35.0, torch 2.14.0+cu130, N = 50,000 per case, seed 2000. Tests: 30 of 30 pass after Holm, 10 of them checked for impossible samples only (smallest uncorrected p 0.0394). Controls: 6 of 6 pass. Must-fail controls: 4 of 4 fail (smallest TV 0.043). Greedy checks: 12 of 12 match. [`benchmarks/results/conformance_vllm/a10g-1b/20261221T160411Z/report.json`](https://github.com/Mattral/FlashSpec/blob/main/benchmarks/results/conformance_vllm/a10g-1b/20261221T160411Z/report.json).

| setting | tests | smallest p | largest test TV | delta | fused rows: plain tests | fused rows: speculative tests |
|---|---|---|---|---|---|---|
| T=1, top_k=4 | 10 of 10 pass | 0.0394 | 0.0123 | 0.0204 | 400,000 of 400,000 | 2,048 of 1,600,000 |
| T=1, top_p=0.8 | 10 of 10 pass | 0.131 | 0.00625 | 0.0139 | 400,000 of 400,000 | 2,048 of 1,600,000 |
| T=1, top_p=0.01 | 10 of 10 pass | one bin | 0 | impossible samples only | 400,000 of 400,000 | 203,225 of 1,600,000 |

**`conformance_vllm_2` on NVIDIA A10: NO_DEVIATION_DETECTED.** vLLM 0.35.0, torch 2.14.0+cu130, N = 50,000 per case, seed 3100. Tests: 44 of 44 pass after Holm (smallest uncorrected p 0.00761). Controls: 6 of 6 pass. Must-fail controls: 5 of 5 fail (smallest TV 0.185). Greedy checks: 9 of 9 match. [`benchmarks/results/conformance_vllm/a10g-2/20261223T054343Z/report.json`](https://github.com/Mattral/FlashSpec/blob/main/benchmarks/results/conformance_vllm/a10g-2/20261223T054343Z/report.json).

| setting | tests | smallest p | largest test TV | delta |
|---|---|---|---|---|
| T=1 | 8 of 8 pass | 0.192 | 0.0142 | 0.0235 |
| T=1, top_p=0.9 | 7 of 7 pass | 0.117 | 0.00517 | 0.0141 |
| T=1, repetition_penalty=1.3 | 7 of 7 pass | 0.163 | 0.0289 | 0.0296 |
| T=1, presence_penalty=1 | 7 of 7 pass | 0.127 | 0.0181 | 0.0255 |
| T=1, frequency_penalty=1 | 8 of 8 pass | 0.00761 | 0.0215 | 0.0258 |
| T=0.8, top_p=0.91, repetition_penalty=1.1, presence_penalty=0.5, frequency_penalty=0.5 | 7 of 7 pass | 0.0499 | 0.0109 | 0.0179 |

| method | draft model | tests | smallest p | accepted drafts per request, by position |
|---|---|---|---|---|
| `prob-standard` | wide | 6 of 6 pass | 0.0499 | 0.12 / 0.00846 / 0.000907 |
| `prob-block` | wide | 6 of 6 pass | 0.0905 | 0.121 / 0.0133 / 0.00259 |
| `ngram` | none | 6 of 6 pass | 0.192 | 1.01 / 0.654 / 0.391 |
| `ngram-block` | none | 6 of 6 pass | 0.314 | 1.01 / 0.654 / 0.391 |
| `suffix` | none | 6 of 6 pass | 0.212 | 1.09 / 0.692 / 0.407 |
| `suffix-local` | none | 2 of 2 pass | 0.499 | 1.03 / 0.633 / 0.366 |
| `prob-standard` | close | 6 of 6 pass | 0.00761 | 1.13 / 0.802 / 0.537 |
| `prob-block` | close | 6 of 6 pass | 0.127 | 1.11 / 0.822 / 0.609 |

Accepted drafts are vLLM's own count. It includes drafts accepted after a request had all its tokens, which are not in any output. Rows average over the settings each method ran, so `suffix` (6 settings) and `suffix-local` (2) are not directly comparable.

**`conformance_vllm_3` on Tesla T4: NO_DEVIATION_DETECTED.** vLLM 0.35.0 (patched), torch 2.14.0+cu130, N = 50,000 per case, seed 3200. Tests: 22 of 22 pass after Holm (smallest uncorrected p 0.0069). Controls: 3 of 3 pass. Must-fail controls: 2 of 2 fail (smallest TV 0.183). Greedy checks: 9 of 9 match. [`benchmarks/results/conformance_vllm/colab-t4-3/20261225T185312Z/report.json`](https://github.com/Mattral/FlashSpec/blob/main/benchmarks/results/conformance_vllm/colab-t4-3/20261225T185312Z/report.json).

| setting | tests | smallest p | largest test TV | delta |
|---|---|---|---|---|
| T=1 | 8 of 8 pass | 0.0069 | 0.0138 | 0.023 |
| T=1, frequency_penalty=1 | 8 of 8 pass | 0.0567 | 0.0226 | 0.0252 |
| T=0.8, top_p=0.91, repetition_penalty=1.1, presence_penalty=0.5, frequency_penalty=0.5 | 6 of 6 pass | 0.0911 | 0.0106 | 0.0175 |

| method | draft model | tests | smallest p | accepted drafts per request, by position | batches on a graph | full / piecewise / none |
|---|---|---|---|---|---|---|
| `prob-standard` | wide | 3 of 3 pass | 0.105 | 0.1 / 0.00608 / 0.000647 | 100% | 9,381 / 7,952 / 0 |
| `prob-block` | wide | 3 of 3 pass | 0.146 | 0.0984 / 0.00971 / 0.00167 | 100% | 9,385 / 8,064 / 0 |
| `plain` | none | 3 of 3 pass | 0.0806 | no drafts | 100% | 9,390 / 9,959 / 0 |
| `ngram` | none | 3 of 3 pass | 0.0567 | 1.07 / 0.625 / 0.307 | 100% | 9,257 / 9,595 / 0 |
| `prob-standard` | close | 3 of 3 pass | 0.637 | 1.13 / 0.809 / 0.522 | 100% | 9,210 / 7,739 / 0 |
| `prob-block` | close | 3 of 3 pass | 0.0069 | 1.12 / 0.832 / 0.607 | 100% | 9,160 / 7,840 / 0 |
| `ngram-mixed` | none | 2 of 2 pass | 0.423 | 1.03 / 0.631 / 0.366 | 99.98% | 7 / 7,607 / 1 |
| `prob-block-mixed` | close | 2 of 2 pass | 0.513 | 1.11 / 0.836 / 0.63 | 99.98% | 8 / 7,266 / 1 |

Accepted drafts are vLLM's own count. It includes drafts accepted after a request had all its tokens, which are not in any output. Rows average over the settings each method ran.

**`conformance_vllm_3a` on Tesla T4: NO_DEVIATION_DETECTED.** vLLM 0.35.0 (patched), torch 2.14.0+cu130, N = 500,000 per case, seed 3600. Tests: 1 of 1 pass after Holm (smallest uncorrected p 0.481). Controls: 1 of 1 pass. Must-fail controls: 1 of 1 fail (smallest TV 0.329). Greedy checks: 2 of 2 match. [`benchmarks/results/conformance_vllm/colab-t4-3a/20261226T081044Z/report.json`](https://github.com/Mattral/FlashSpec/blob/main/benchmarks/results/conformance_vllm/colab-t4-3a/20261226T081044Z/report.json).

| setting | tests | smallest p | largest test TV | delta |
|---|---|---|---|---|
| T=1 | 1 of 1 pass | 0.481 | 0.00454 | 0.008 |

| method | draft model | tests | smallest p | accepted drafts per request, by position | batches on a graph | full / piecewise / none |
|---|---|---|---|---|---|---|
| `prob-block` | close | 1 of 1 pass | 0.481 | 1.1 / 0.787 / 0.578 | 100% | 30,668 / 26,406 / 0 |

Accepted drafts are vLLM's own count. It includes drafts accepted after a request had all its tokens, which are not in any output. Rows average over the settings each method ran.

**`conformance_vllm_4` on Tesla T4: NO_DEVIATION_DETECTED.** vLLM 0.36.0 (patched), torch 2.14.0+cu130, N = 50,000 per case, seed 3800. Tests: 41 of 41 pass after Holm (smallest uncorrected p 0.0333). Controls: 3 of 3 pass. Must-fail controls: 7 of 7 fail (smallest TV 0.0389). Greedy checks: 18 of 18 match. [`benchmarks/results/conformance_vllm/colab-t4-4/20261226T152309Z/report.json`](https://github.com/Mattral/FlashSpec/blob/main/benchmarks/results/conformance_vllm/colab-t4-4/20261226T152309Z/report.json).

| setting | tests | smallest p | largest test TV | delta |
|---|---|---|---|---|
| T=1 | 17 of 17 pass | 0.0756 | 0.0141 | 0.0234 |
| T=0.6 | 7 of 7 pass | 0.409 | 0.00372 | 0.0173 |
| T=0.8, top_p=0.91, repetition_penalty=1.1, presence_penalty=0.5, frequency_penalty=0.5 | 17 of 17 pass | 0.0333 | 0.0105 | 0.0179 |

| method | draft model | tests | smallest p | accepted drafts per request, by position | largest difference from the prediction | batches on a graph | full / piecewise / none |
|---|---|---|---|---|---|---|---|
| `standard-double-wide` | wide | 2 of 2 pass | 0.684 | 0.339 / 0.0466 / 0.00742 | 0.00242 | 100% | 6,245 / 5,521 / 0 |
| `block-double-wide` | wide | 2 of 2 pass | 0.448 | 0.338 / 0.0531 / 0.0128 | 0.00152 | 100% | 6,250 / 5,378 / 0 |
| `plain` | none | 3 of 3 pass | 0.689 | no drafts | none stated | 100% | 9,391 / 10,068 / 0 |
| `standard` | close | 3 of 3 pass | 0.225 | 1.13 / 0.796 / 0.495 | 0.00412 | 100% | 9,101 / 7,992 / 0 |
| `block` | close | 3 of 3 pass | 0.0333 | 1.12 / 0.81 / 0.547 | 0.00294 | 100% | 9,140 / 7,937 / 0 |
| `standard-half` | close | 3 of 3 pass | 0.774 | 1.1 / 0.872 / 0.592 | 0.0024 | 100% | 8,649 / 7,985 / 0 |
| `block-half` | close | 3 of 3 pass | 0.0756 | 1.1 / 0.874 / 0.605 | 0.00162 | 100% | 8,628 / 7,989 / 0 |
| `standard-double` | close | 3 of 3 pass | 0.239 | 1.03 / 0.569 / 0.316 | 0.0041 | 100% | 9,312 / 7,967 / 0 |
| `block-double` | close | 3 of 3 pass | 0.0909 | 1.02 / 0.617 / 0.412 | 0.00458 | 100% | 9,303 / 7,940 / 0 |
| `standard-tiny` | close | 2 of 2 pass | 0.596 | 1.14 / 0.747 / 0.444 | 0.00212 | 100% | 5,976 / 5,259 / 0 |
| `block-tiny` | close | 2 of 2 pass | 0.536 | 1.14 / 0.747 / 0.445 | 0.00456 | 100% | 5,960 / 5,272 / 0 |
| `standard-zero` | close | 2 of 2 pass | 0.099 | 1.14 / 0.746 / 0.445 | 0.00298 | 100% | 5,952 / 5,323 / 0 |
| `block-zero` | close | 2 of 2 pass | 0.0817 | 1.14 / 0.744 / 0.44 | 0.00582 | 100% | 5,897 / 5,439 / 0 |
| `standard-half-hot` | close | 2 of 2 pass | 0.354 | 2.25 / 1.66 / 1.13 | 0.00382 | 100% | 12,132 / 10,619 / 0 |
| `block-half-hot` | close | 2 of 2 pass | 0.17 | 2.21 / 1.7 / 1.24 | 0.005 | 100% | 12,174 / 10,510 / 0 |
| `standard-half-greedy` | close | 2 of 2 pass | 0.399 | 2.13 / 1.83 / 1.52 | 0.00282 | 100% | 11,432 / 10,608 / 0 |
| `block-half-greedy` | close | 2 of 2 pass | 0.188 | 2.12 / 1.84 / 1.55 | 0.00472 | 100% | 11,512 / 10,515 / 0 |

Accepted drafts are vLLM's own count. It includes drafts accepted after a request had all its tokens, which are not in any output. Rows average over the settings each method ran. The prediction is the config's, from a simulation of vLLM's verification; a difference above 0.03 in any setting voids the run.

Each row pools the test cases run under that setting, over every oracle pair and method; p-values are before the Holm correction. delta is the binned TV the test detects with about 90% power at the strictest Holm step. Fused rows are the draws made by FlashInfer's fused top-k/top-p sampler, out of all tokens drawn.
<!-- END GENERATED: conformance-vllm -->

A pass here means that a deviation with a binned TV of at least the setting's
delta would have been rejected with a probability of about 90% (lower for some
shapes, see Delta above), and none was. It does not rule such a deviation out. These runs do not cover: deviations smaller than delta, or probability mass
inside the pooled bin; combinations of settings other than the one in
`conformance_vllm_2`, `conformance_vllm_3` and `conformance_vllm_4`; CUDA graphs outside
`conformance_vllm_3`, `conformance_vllm_3a` and `conformance_vllm_4`, since the other runs used
`enforce_eager`, except
`conformance_vllm_2`, where the share is unknown because vLLM runs batches
above the largest captured size (512 tokens there) without a graph and its log
shows such batches; in those three runs, vLLM without the patch and the
share of the draft model's batches on graphs; draft temperature scales other than those of
`conformance_vllm_4`, which ran the `wide` pair only at scale 2; a draft temperature that is
slightly wrong both for drawing and for verifying, which leaves the output exact and can move the
accepted drafts by less than the allowed difference; requests without a seed; other dtypes than
float32, other GPUs, batch shapes and vLLM versions; real vocabularies, longer
prompts and longer drafts, since the oracle has a small vocabulary and the
runs use one prompt and a short horizon; FlashInfer's fused sampler inside
speculative engines beyond the share each report records, and in
`conformance_vllm_2` at all, since its image had no FlashInfer kernels; and, for
`conformance_vllm_1b`, vLLM's default engine-core process, since that run kept
the engine in the driver's process to count fused rows.

### SGLang

These runs check SGLang 1.0.1 with n-gram drafts and with a draft model, each
against the exact reference distribution. They also ask whether
[sgl-project/sglang#43725](https://github.com/sgl-project/sglang/issues/43725)
still occurs: another user reported there, for 0.5.21, that n-gram speculation
samples token 0 too often. Each config was committed before its scored run.

It does occur in 1.0.1. The issue explains the cause, and the code of 1.0.1
still has it: SGLang drafts from a store of earlier text, and when the store
has too few candidates it fills the draft tree with copies of token 0 under
the same node. The verifier tries the copies one after another and adds the
probability of token 0 each time. A probe that sends one request per cache
flush fits the distribution this predicts. All failing cases use the default
n-gram settings with a store that is flushed every 128 requests; every such
case that chi-square can reject fails. No deviation is detected with the same
settings and a warm store, or with one draft token, where the tree has no room
for copies.

`conformance_sglang_1c` repeats the failing cases with one line changed, as
proposed in the open pull request
[sgl-project/sglang#43742](https://github.com/sgl-project/sglang/pull/43742),
so that the filler tokens have no parent. All of them then pass, so the
filler tokens account for the failures at the stated power.

The first frozen run, `conformance_sglang_1`, stopped early because SGLang
refuses `min_p` with speculation. It has no verdict; `conformance_sglang_1b`
replaced it with new seeds. Small unscored runs came before the scored ones and
are stored next to them. One of them, before `conformance_sglang_1`, already
showed the failures of the n-gram cases, and the ones for `1b` and `1c` used the
same seeds as the scored runs, with 300 samples per case. Modal restarted
`conformance_sglang_1c` three times; its report comes from the last attempt
alone.

<!-- BEGIN GENERATED: conformance-sglang (scripts/conformance_report.py) -->
**`conformance_sglang_1b` on NVIDIA A10: KNOWN_BUG_REPRODUCTION.** SGLang 1.0.1, torch 2.15.0+cu134, N = 50,000 per case, seed 4000. Tests: 62 of 70 pass after Holm, 14 of them checked for impossible samples only. Failures attributed to sgl-project/sglang#43725: 8; other failures: 0. Controls: 12 of 12 pass. Must-fail controls: 4 of 4 fail (smallest TV 0.0702). Greedy checks: 7 of 7 match. [`benchmarks/results/conformance_sglang/a10g-main/20261222T143042Z/report.json`](https://github.com/Mattral/FlashSpec/blob/main/benchmarks/results/conformance_sglang/a10g-main/20261222T143042Z/report.json).

| method | store | tests | smallest p | largest test TV |
|---|---|---|---|---|
| `ngram-default` | cold | 2 of 10 pass | below 1e-300 | 0.616 |
| `ngram-default` | warm | 10 of 10 pass | 0.145 | 0.0209 |
| `ngram-2` | cold | 10 of 10 pass | 0.108 | 0.0215 |
| `draft-chain` | warm | 20 of 20 pass | 0.0133 | 0.0224 |
| `draft-tree` | warm | 20 of 20 pass | 0.0065 | 0.0242 |

Probe for sgl-project/sglang#43725, one request per cache flush at T=1: **reproduced**. The exact share of token 0 at position 2 is 0.337.

| method | requests | share of token 0 at position 2 | p, exact reference | p, padding prediction |
|---|---|---|---|---|
| `ngram-default` | 2,000 | 0.863 | below 1e-300 | 0.944 |
| `ngram-2` | 2,000 | 0.334 | 0.318 | below 1e-300 |

Not planned before the run: pooled over the 48 passing chi-square tests, the share of token 0 at position 2 differs from the reference by -0.00112 (-3.65 standard errors).

**`conformance_sglang_1c` on NVIDIA A10: NO_DEVIATION_DETECTED.** SGLang 1.0.1 with sgl-project/sglang#43742 result.cpp applied, torch 2.15.0+cu134, N = 50,000 per case, seed 5000. Tests: 12 of 12 pass after Holm. Failures attributed to sgl-project/sglang#43725: 0; other failures: 0. Controls: 4 of 4 pass. Must-fail controls: 1 of 1 fail (smallest TV 0.131). Greedy checks: 3 of 3 match. [`benchmarks/results/conformance_sglang/a10g-1c/20261222T170021Z/report.json`](https://github.com/Mattral/FlashSpec/blob/main/benchmarks/results/conformance_sglang/a10g-1c/20261222T170021Z/report.json).

| method | store | tests | smallest p | largest test TV |
|---|---|---|---|---|
| `ngram-default` | cold | 8 of 8 pass | 0.0817 | 0.0235 |
| `ngram-2` | cold | 4 of 4 pass | 0.00958 | 0.0209 |

Probe for sgl-project/sglang#43725, one request per cache flush at T=1: **not_reproduced**. The exact share of token 0 at position 2 is 0.337.

| method | requests | share of token 0 at position 2 | p, exact reference | p, padding prediction |
|---|---|---|---|---|
| `ngram-default` | 2,000 | 0.343 | 0.542 | below 1e-300 |
| `ngram-2` | 2,000 | 0.353 | 0.263 | below 1e-300 |

Not planned before the run: pooled over the 12 passing chi-square tests, the share of token 0 at position 2 differs from the reference by +0.00022 (+0.36 standard errors).

Incomplete frozen run (no decision, so INVALID): [`benchmarks/results/conformance_sglang/a10g-main/20261222T135940Z/report.json`](https://github.com/Mattral/FlashSpec/blob/main/benchmarks/results/conformance_sglang/a10g-main/20261222T135940Z/report.json).

Each row pools the test cases of one method, over every setting, oracle pair and seed mode; p-values are before the Holm correction. A cold store is flushed before every group of requests, a warm one is not.
<!-- END GENERATED: conformance-sglang -->

Each config lists `delta` per setting, the binned TV its tests reject with
about 90% probability (see Delta above). The runs do not cover: deviations
smaller than that, or probability mass inside the pooled bin; settings combined
with each other; `min_p` with speculation, which SGLang refuses; penalties; EAGLE and MTP drafts, which need trained heads; other dtypes than
float16, other GPUs, batch shapes and SGLang versions; real vocabularies,
longer prompts and longer outputs. In `conformance_sglang_1c` the drafts taken
from the prompt are almost never accepted, because the oracle gives those
tokens almost no probability, so accepted drafts occur only at the last token.
The warm cases of `conformance_sglang_1b` cover accepted drafts at earlier
tokens. The pooled shift printed below the table of `conformance_sglang_1b` is
far smaller than any `delta` here and spread over all methods. Rounding to
float16 can cause shifts of that size, but these runs cannot tell rounding from
a small error in SGLang. The reference is computed with float32 arithmetic from the
float16 weights; each config states how far rounding moves the distribution.
The reference of these runs also used rotary frequencies rounded to float16,
which SGLang does not. The driver was corrected afterwards. The correct
reference differs by a TV below 0.0001 in every setting, and scoring the stored
counts against it changes no verdict (`tests/unit/test_conformance_sglang_driver.py`).

## Testing another engine

`python -m flashspec.conformance export-oracle DIR` saves the target and draft
with a word-level tokenizer (tokens `t0` to `t15`), so engines that load
Hugging Face checkpoints can serve them. In Python, any callable that decodes with
these two models as
`(prompt_ids, new_tokens, settings) -> tuple[int, ...]` can be checked:

```python
import torch
from flashspec.conformance import (
    Case, OracleSpec, SamplingSettings, build_oracle_pair, run_suite,
)
from flashspec.conformance.suites import DEFAULT_PROMPT

target, draft = build_oracle_pair(OracleSpec())

def my_engine(prompt_ids, new_tokens, settings):
    ...  # decode with your code from target and draft, return the new token ids

report = run_suite(
    "mine",
    [Case("my-engine-T0.7", lambda: my_engine, SamplingSettings(temperature=0.7))],
    target, torch.tensor(DEFAULT_PROMPT), new_tokens=3, n=20000, seed=0,
)
print(report["verdict"], report["cases"][0]["gof"])
```

A sampler may also offer `sample_many(prompt_ids, new_tokens, settings, n,
seed)`, which returns all `n` continuations of a case at once; `run_case` uses
it when present, so batched engines are checked as they are normally used.

For [the rounds test](#the-rounds-test), describe how the engine drafts with
`Case(..., drafting=Drafting(draft, tokens=4, settings=SamplingSettings(temperature=0.7)))`,
where `settings` are the draft model's, and give the sampler a method
`draft_counts()` that returns the engine's running totals as
`DraftCounts(rounds, accepted)`. Set `first_token_alone=True` if the engine draws
the first token before it drafts. The adapters for `transformers`, vLLM and SGLang
have `draft_counts()`; FlashSpec's engine does not yet.

### vLLM

`vllm_engine(llm)` adapts a ready `vllm.LLM`, plain or with a
`speculative_config`, and draws each case in one `generate` call with token-id
prompts. It needs flashspec 0.5.0 or later. The reference must be the model
vLLM serves, so load it from the saved directory:

```python
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM
from vllm import LLM

from flashspec.conformance import (
    Case, OracleSpec, SamplingSettings, run_suite, save_oracle_pair, vllm_engine,
)
from flashspec.conformance.suites import DEFAULT_PROMPT

# save the target and draft (vLLM's CPU attention needs head_dim 64 or more)
spec = OracleSpec(hidden_size=256, intermediate_size=512)
save_oracle_pair(spec, Path("oracle"))
llm = LLM(
    model="oracle/target", skip_tokenizer_init=True, dtype="float32",
    max_logprobs=0,  # vLLM's GPU warm-up asks for more logprobs than 16 tokens
    seed=1,          # give every engine its own seed (see below)
    speculative_config={"method": "draft_model", "model": "oracle/draft",
                        "num_speculative_tokens": 2},
)
target = AutoModelForCausalLM.from_pretrained("oracle/target").float().eval()
report = run_suite(
    "vllm",
    [Case("vllm-draft-T1", lambda: vllm_engine(llm), SamplingSettings())],
    target, torch.tensor(DEFAULT_PROMPT), new_tokens=3, n=20000, seed=0,
)
print(report["verdict"], report["cases"][0]["delta"], report["cases"][0]["gof"])
```

Each request gets its own seed from a block per case. `vllm_engine(llm,
seeded=False)` leaves seeds unset, as most users call vLLM; vLLM then draws
them from numpy, reseeded with the engine's `seed` at start-up, so engines
built with the same seed give the same draws. Settings vLLM does not sample
as the reference defines them are reported as unsupported: temperature 0
(check greedy decoding token by token instead), temperatures below 1e-2 or
above 2, and `min_p` together with `top_p` (vLLM applies `min_p` first). On a
GPU, start vLLM's workers with `VLLM_WORKER_MULTIPROC_METHOD=spawn`.

`requests_per_call=k` (needs a flashspec later than 0.6.0) sends at most `k`
requests per `generate` call.

For the rounds test, add `disable_log_stats=False` to the `LLM(...)` call, since
vLLM counts its rounds only then, and describe the drafts:

```python
from flashspec.conformance import Drafting

draft = AutoModelForCausalLM.from_pretrained("oracle/draft").float().eval()
case = Case(
    "vllm-draft-T1", lambda: vllm_engine(llm), SamplingSettings(),
    drafting=Drafting(
        draft, tokens=2, settings=SamplingSettings(), greedy=True, first_token_alone=True,
    ),
)
```

vLLM gives its draft model the temperature and no other setting. It proposes the
most likely token by default; with `"draft_sample_method": "probabilistic"` in the
`speculative_config`, leave out `greedy`. The counters belong to the process:
nothing else may send requests during a case. A request that vLLM preempts loses
its drafts and changes the count.

With a draft model and CUDA graphs, vLLM 0.35.0 and 0.36.0 can stop with "index out of
bounds" when a batch in which every request finishes is followed by a smaller
one that is padded to a graph size: the padded rows can hold leftover draft
tokens. Two `generate` calls are enough, and small `requests_per_call` values
make it more likely. `enforce_eager=True` avoided it in our test of 0.35.0.
[vllm-project/vllm#76906](https://github.com/vllm-project/vllm/pull/76906)
proposes a fix, and `benchmarks/results/vllm_stale_padding/` has our tests.

`scripts/conformance_vllm.py` runs a whole pre-registered check from a config
(`benchmarks/configs/conformance_vllm_1.yaml`): must-fail controls, a greedy
check per engine, and vLLM's speculative-decoding counters per case, which
show that each engine really proposed drafts. `gpu_runs/modal_conformance_vllm.py`
runs it on a Modal GPU.

### SGLang

`sglang_engine(engine)` adapts a ready `sglang.Engine`, plain or with a
`speculative_algorithm`, and draws each case in one `generate` call with
token-id prompts. It needs flashspec 0.6.0 or later. SGLang 1.0.1 did not start in
float32 on the GPU we used (its `rmsnorm` kernel and FlashInfer's attention have
no float32 version), so round the oracle to float16 before saving it and use
the same rounded weights as the reference:

```python
import torch
import sglang
from transformers import AutoModelForCausalLM

from flashspec.conformance import (
    Case, OracleSpec, SamplingSettings, build_oracle_pair, run_suite, sglang_engine,
)
from flashspec.conformance.suites import DEFAULT_PROMPT

if __name__ == "__main__":  # SGLang starts its workers with spawn
    spec = OracleSpec(hidden_size=256, intermediate_size=512)
    target, draft = (m.half() for m in build_oracle_pair(spec))
    target.save_pretrained("oracle/target")
    draft.save_pretrained("oracle/draft")
    # load the reference from disk: a cast in memory also rounds the rotary frequencies
    target = AutoModelForCausalLM.from_pretrained("oracle/target", dtype=torch.float32).eval()
    engine = sglang.Engine(
        model_path="oracle/target", dtype="float16", skip_tokenizer_init=True,
        context_length=64, mem_fraction_static=0.3, max_running_requests=128,
        random_seed=1,  # give every engine its own seed
        speculative_algorithm="STANDALONE", speculative_draft_model_path="oracle/draft",
        speculative_num_steps=3, speculative_eagle_topk=1, speculative_num_draft_tokens=4,
    )
    report = run_suite(
        "sglang",
        [Case("sglang-draft-T1", lambda: sglang_engine(engine), SamplingSettings())],
        target, torch.tensor(DEFAULT_PROMPT), new_tokens=3, n=20000, seed=0,
    )
    engine.shutdown()
    print(report["verdict"], report["cases"][0]["delta"], report["cases"][0]["gof"])
```

With top-k, top-p or min-p, float16 rounding can move a token across the
cutoff and change the distribution by more than `delta`. Compare the exact
distributions of the float16 and the float32 model first, and pick a cutoff
that no token is close to; the comments in
`benchmarks/configs/conformance_sglang_1b.yaml` give an example.

`seeded=False` leaves request seeds unset, as most users call SGLang.

The adapter adds up the rounds and accepted drafts SGLang returns with each
output. In SGLang 1.0.1 they differ from the exact law of a draft model that sees the
whole prompt (see [the `sglang` suite](#vllm-and-sglang)).

N-gram speculation drafts from a store shared by all requests, so most
requests of a large batch see a filled store. **For n-gram engines, set
`flush_every`.** Without it, SGLang 1.0.1 passes although it has the bug above, and
the adapter warns.
`flush_every=k` flushes SGLang's caches before every `k` requests; the runs
above used 128. Requests of one call reach the scheduler one by one, so early
ones can fill the store for later ones. The runs above therefore set the
environment variable `SGLANG_ENABLE_COLOCATED_BATCH_GEN=1`, which is off by
default, before starting the engine; the scheduler then waits for the whole
call. With `flush_every=1` it makes no difference.

Settings SGLang does not sample as the reference defines them are reported as
unsupported: temperature 0 or below 1e-6 (SGLang decodes greedily),
`min_p` on a speculative engine (SGLang refuses it), `repetition_penalty`
(SGLang counts generated tokens only), and `top_k` together with `top_p`
(SGLang applies `top_p` first).

`scripts/conformance_sglang.py` runs a whole pre-registered check from a
config, and `gpu_runs/modal_conformance_sglang.py` runs it on a Modal GPU in
SGLang's official image.

## Reading a report

The command line exits with 0 only if the output passes and the rounds do not fail,
with 1 if a test fails or the suite is invalid, and with 2 if the arguments cannot be
used. If vLLM or SGLang stops during their suites it exits with 3, and the file given
with `--out` keeps the finished cases, without a verdict.
A suite's `verdict` is `pass`, `fail` or `invalid`, and a case's is `pass`,
`fail` or `untested`; `untested` also lists the untested test cases.
`invalid_reasons` says why a suite is invalid, and `must_fail_not_run` lists must-fail controls that did not
run. Each case records its settings, `delta`, `pooled_prob`, `p_value`,
`statistic`, `df`, `tv_binned`, `tv_null_q99`, `impossible_samples` with examples, the time per
sample, and whether it was drawn as one batch (`batched`). `observed` and
`bin_probs` hold the per-bin counts and probabilities, so a case can be
re-scored without its samples; impossible samples are not in `observed`.
Reports written before a field existed lack it: no stored report has `delta`,
and the `transformers`, `flashspec` and first vLLM reports have no bin counts. The
report gives `must_fail_alpha`, the bar for must-fail controls. The `plan`
block records alpha, the correction, `N`, the seed, the prompt and the case
list, all fixed before any sampling.

Before calling a failure a bug, re-run that case with a fresh seed and four
times the samples. A real defect fails again, with a total variation distance
well above the noise floor; then reduce the configuration until the failure
has a single cause.

## Limits

- Samplers without `sample_many` are called one sequence at a time; engines
  that batch internally are only checked in batches through `sample_many`
  (as the vLLM and SGLang adapters do).
- The oracle's weights depend on the torch and `transformers` versions and on
  torch's CPU dispatch level (AVX2, AVX-512 or generic; `ATEN_CPU_CAPABILITY`
  picks one). Re-running a stored report reproduces its numbers closely, not
  exactly, on a different setup; the draft also changed slightly when its
  noise scale became thread-independent.
- One model architecture: the oracles are Llama models with full attention. Bugs in
  other layers, such as the state rollback of hybrid models with linear attention
  or Mamba layers, are out of reach.
- Small vocabularies only: the reference enumerates every continuation.
  Bugs that only appear with large vocabularies or long contexts are out of
  reach of this method.
- On a CPU, `transformers` skips `torch.compile` for assisted generation, so the
  compiled path is not covered there.
- A pass is evidence at each case's `delta`, not proof: smaller deviations can
  go unnoticed at the chosen `N`.
- The default continuation is 3 new tokens, or 4 in the `vllm` and `sglang` suites
  (`--new-tokens`), so a sequence
  spans only a few draft-and-verify rounds. Bugs that need many rounds, or a
  long rejected history, need a larger `--new-tokens` (the reference grows
  with the vocabulary to that power).
- Run time grows with `N` and the number of cases. At the default `N`, the
  stored reports' per-case seconds add up to about 13 minutes for the
  `flashspec` suite and about 30 for the `transformers` suite.

## Related work

Others test speculative decoding against exact references too:

- Ding et al., [Testing Processor Contracts in Speculative Decoding
  Engines](https://arxiv.org/abs/2611.04042) (preprint, November 2026), enumerate
  the distribution of tiny random models and compare engines with speculation on
  and off. They test `transformers`, llama-cpp-python and vLLM 0.8.5.
- Yang, [The "Lossless" Illusion](https://www.alphaxiv.org/abs/2610.speculative-decoding-distribution-shifts)
  (preprint, October 2026), loads lookup-table models with a known distribution
  into vLLM and SGLang and reports seven bugs.

Three tools cover cases this kit does not:

- [probec](https://github.com/DiaaAj/probec) builds checkpoints with known
  outputs for real architectures, including hybrid models, and runs them in vLLM
  and SGLang.
- [SpecSafe](https://github.com/sjennxienkdi/specsafe) compares outputs with and
  without speculation on hybrid models.
- [lossless](https://github.com/audenvenn/lossless) tests sampled output of real
  models with large vocabularies, from the engine's reported probabilities.

vLLM's own tests include a chi-square test of its rejection sampler with fixed
probabilities. This kit runs whole engines, with draft models that sample, and
reports the smallest deviation each test can detect.
