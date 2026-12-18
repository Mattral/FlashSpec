# Advisor: will speculative decoding be faster for you?

Assisted generation in `transformers` (`generate(assistant_model=draft)`) can
be slower than plain generation. Whether it pays off depends on how often
the draft agrees with the target on your prompts and on what a draft token
and a multi-token verify step cost on your hardware. Both vary a lot: a
draft that helps on one machine can hurt on another, and a verify step over
several tokens is not free everywhere.

`flashspec.advisor` measures both on your prompts and your machine, and
predicts the speedup of each draft-length setting before you deploy it.

```bash
pip install flashspec
python -m flashspec.advisor --target Qwen/Qwen2.5-1.5B-Instruct \
    --draft Qwen/Qwen2.5-0.5B-Instruct --prompts prompts.jsonl --chat
```

`prompts.jsonl` holds one `{"prompt": "..."}` per line, for example
`{"prompt": "def add(a, b):\n    \"\"\"Add two numbers.\"\"\""}`; a prompt may
contain newlines inside the string. A `.json` file with a list of strings,
or with FlashSpec's prompt-set layout (`{"prompts": [{"text": "..."}]}`),
also works. A `.txt` file holds one prompt per line, so it cannot hold
multi-line prompts. Use prompts like the ones you serve (the validations
used 12), and `--max-new-tokens` like your production setting.

What to expect: the advisor needs `transformers` 5.x and has been
validated on a laptop CPU only (see [Limits](#limits)). A run takes many
times as long as generating your prompts once, because it traces them,
times plain generation at five points and calibrates on assisted runs;
each stored validation result records it as `advise_seconds` per pair.
When it says "do not speculate", the useful levers are a smaller draft
model (the draft's cost often decides the outcome) and prompt lookup
(`generate(prompt_lookup_num_tokens=...)`), which the advisor does not
evaluate.

The output lists the predicted speedup of each policy, then either a
recommendation with the lines to set it, or "do not speculate" when no
policy beats plain generation by enough. "Enough" is the larger of the
margin (`--margin`, default 1.05) and the machine's own timing noise during
the run: the advisor times plain generation at five points and reports
their relative standard deviation. On a machine whose speed moves by 10%, a predicted 1.08x is
a coin flip, and the advisor says so instead of recommending it.

## Set the draft length on the draft model

`transformers` reads `num_assistant_tokens`, `num_assistant_tokens_schedule`
and `assistant_confidence_threshold` from the **draft model's**
`generation_config`. Passed to `generate()` they are ignored (up to at least
5.26), so this has no effect:

```python
target.generate(**inputs, assistant_model=draft, num_assistant_tokens=4)  # ignored
```

and this does:

```python
draft.generation_config.num_assistant_tokens = 4
draft.generation_config.assistant_confidence_threshold = 0.0
target.generate(**inputs, assistant_model=draft)
```

Without either, `transformers` drafts up to 20 tokens and stops a draft at
the first token the draft gives a probability below 0.4.

## How it works

1. **Trace.** The target generates greedily on each prompt, alone and timed.
   One forward of the draft over each prompt and output gives, at every
   position, whether the draft's top token equals the target's and how
   confident the draft is. After a position where the draft is wrong, the
   draft keeps proposing from its own wrong token; those proposals are
   generated only when a policy needs them.
2. **Replay.** For each policy, the advisor walks the same loop
   `transformers` runs: draft up to the length the policy allows, stop at
   the confidence threshold or at EOS, verify, accept the agreeing prefix,
   add the target's token, adjust the length for the heuristic schedule.
   For greedy decoding in float32 this is exact: the tests count the target
   and draft forwards of real assisted generation and compare them with the
   replay, for fixed and heuristic draft lengths, confidence thresholds,
   one or several EOS ids, and output budgets down to one token.
3. **Costs.** On your machine: the target's forward over `k` new tokens
   with a warm cache for every `k` a policy can verify; the prefills; the
   target's first forward, which covers the prompt and the first draft at
   once; the cost of a drafted token, from the draft's own `generate` timed
   at several lengths; and the fixed cost of a `generate` call and of a
   round, fitted to assisted runs on a fixed random prompt (not your
   prompts): very short ones, which pin the fixed costs, and ones at your
   output length and half of it.
4. **Prediction.** Rounds times costs gives the predicted time of each
   policy; plain generation is measured, not predicted, at five points
   spread over the cost measurement. A laptop CPU can change speed by more
   than 10% between phases of a run (mixed core types, power management);
   spreading the plain timings keeps the ratio from depending on which
   phase was fast.

The advisor runs both models with library-default generation settings.
`generate()` otherwise fills every setting a call leaves unset from the
checkpoint's `generation_config`, and some checkpoints ship a repetition
penalty or sampling there. When yours do, the output names those settings:
the prediction holds for calls that turn them off (for example
`repetition_penalty=1.0, do_sample=False`).

The output also gives a break-even acceptance per draft length: the
fraction of draft tokens that must be accepted for that length to tie
plain generation, under the usual simplification that each token is
accepted independently. The policies' predictions do not use that
simplification.

## Sampling

Add `--sample` to predict `do_sample=True` with `generate`'s defaults, or
set any of `--temperature`, `--top-k`, `--top-p` and `--min-p`:

```bash
python -m flashspec.advisor --target Qwen/Qwen2.5-1.5B-Instruct \
    --draft Qwen/Qwen2.5-0.5B-Instruct --prompts prompts.jsonl --chat \
    --temperature 0.7 --top-p 0.8 --top-k 20
```

With sampling, assisted generation accepts the draft's token `x` with
probability `min(1, p(x) / q(x))`, where `p` and `q` are the target's and the
draft's distributions after the warpers, and otherwise samples from the
residual. Every output token still follows the target alone. So the advisor
samples outputs with plain generation (`--paths` per prompt) and, along each
one, draws which positions the draft would have had accepted (`--draws`):
given the output, position `t` is accepted with probability
`min(1, q_t(y_t) / p_t(y_t))`, independently of the others. Each draw is
replayed like a greedy trace, and the prediction is the average. The tests
compare the mean target and draft forwards of real assisted sampling, over
many seeds, with this average.

Plain generation is timed on the same seeds, which reproduce the traced
outputs, so each output's predicted assisted time is compared with the plain
time of that same output.

With sampling, the per-token costs come from real assisted runs rather than
from separate benchmarks. Inside assisted generation the models do not run
as they do alone: `transformers` records past cache states on both models so
that a rejected draft can be rolled back, which costs time on every forward
of linear-attention layers (Qwen3.5), and the two models alternate on the
same cores. The calibration's assisted runs already run on a fixed random
prompt; forward hooks time each round's drafting and the target's verify
forward in them. The cost of a drafted token and of each verify size then
come from those runs (sizes the runs did not produce keep the benchmark,
scaled by the ratio seen on the others), and the per-call and per-round
costs are fitted on top. The calibration includes the longest draft length
being predicted, so the verify sizes it needs are observed. The JSON output
keeps the benchmark values (`draft_token_benchmark`,
`target_forward_benchmark`) and the number of rounds used (`in_run_rounds`).
Greedy predictions still use the benchmarks.

One detail matters for the numbers: from `transformers` 4.57 to at least
5.26, the draft model applies the sampling warpers twice. Its `generate`
receives the target's processor list, which already holds them, and adds them
again from the generation config, so with `temperature=0.7` the draft samples
at an effective `0.49`, and top-k and top-p run twice. The output is still
distributed as the target's, but the sharper draft clears the confidence
threshold more often, drafts longer, and has a different share of its tokens
accepted. This is reported upstream as
[huggingface/transformers#52027](https://github.com/huggingface/transformers/issues/52027).
The advisor does not assume either behaviour: once per run it checks how many
times the installed `transformers` applies the warpers to the draft (assisted
sampling on two tiny random models) and models that. The JSON output records
the count as `draft_warp_repeats`.

## Validation

The prediction was checked against measured assisted generation on held-out
prompts, with the pairs, prompts, protocol and pass rules committed before the
run (`benchmarks/advisor/validation_cpu_1.yaml`). Rules, per pair: the median
prediction error is at most 10% and the worst at most 20%; the recommended
policy reaches at least 0.95 of the best measured one, and "do not speculate"
is only right if no policy measures above 1.05x; a recommended policy never
measures slower than plain generation.

<!-- BEGIN GENERATED: advisor-validation (scripts/advisor_report.py) -->
*Made with the first cost model, which charged the first round's verify separately from the prefill and had no per-call term; superseded by the run below, kept as a record. It passed its rules, which measured error on the speedup; on assisted time its predictions were further off, as the time columns show.*

**`advisor-validation-cpu-1`: pass.** Intel(R) Core(TM) Ultra 5 226V, 4 threads, torch 2.15.0+cpu, transformers 5.26.0, at `734309b`. 12 prompts (mt_bench, humaneval) held out from tuning, 96 new tokens, greedy. Rules and plan: [`benchmarks/advisor/validation_cpu_1.yaml`](https://github.com/Mattral/FlashSpec/blob/main/benchmarks/advisor/validation_cpu_1.yaml); result: [`benchmarks/results/advisor/validation-cpu-1.json`](https://github.com/Mattral/FlashSpec/blob/main/benchmarks/results/advisor/validation-cpu-1.json). Its accuracy rule is on the speedup error.

| pair | advisor's choice | measured best | speedup error, median / worst | assisted-time error, median / worst | rules |
|---|---|---|---|---|---|
| pythia-1b+70m | g=20, conf=0.4 | g=20, conf=0.4 at 1.37x | 2.4% / 3.5% | 1.5% / 3.2% | pass |
| pythia-1b+410m | do not speculate | g=20, conf=0.4 at 0.92x | 6.8% / 7.8% | 10.9% / 11.7% | pass |
| smollm2-360m+135m | do not speculate | g=4 at 0.83x | 4.0% / 5.0% | 5.4% / 6.3% | pass |

Predicted and measured speedup per policy (plain generation = 1.00x). Errors are predicted / measured - 1, of the speedup and of the assisted time; the speedups divide by two plain timings taken separately (the advisor's and the measurement's), the assisted times do not:

| pair | policy | predicted | measured | speedup error | assisted-time error |
|---|---|---|---|---|---|
| pythia-1b+70m | g=1 | 0.84x | 0.82x | +2.7% | +1.3% |
| pythia-1b+70m | g=2 | 1.02x | 0.99x | +2.5% | +1.4% |
| pythia-1b+70m | g=4 | 1.22x | 1.21x | +0.7% | +3.2% |
| pythia-1b+70m | g=6 | 1.26x | 1.24x | +2.4% | +1.6% |
| pythia-1b+70m | g=8 | 1.28x | 1.23x | +3.5% | +0.4% |
| pythia-1b+70m | g=20, conf=0.4 | 1.39x | 1.37x | +1.5% | +2.4% |
| pythia-1b+410m | g=1 | 0.69x | 0.64x | +7.8% | -11.7% |
| pythia-1b+410m | g=2 | 0.80x | 0.75x | +6.5% | -10.6% |
| pythia-1b+410m | g=4 | 0.89x | 0.84x | +5.8% | -10.0% |
| pythia-1b+410m | g=6 | 0.88x | 0.82x | +7.4% | -11.4% |
| pythia-1b+410m | g=8 | 0.87x | 0.81x | +7.1% | -11.1% |
| pythia-1b+410m | g=20, conf=0.4 | 0.97x | 0.92x | +5.4% | -9.7% |
| smollm2-360m+135m | g=1 | 0.76x | 0.73x | +3.6% | -5.1% |
| smollm2-360m+135m | g=2 | 0.84x | 0.81x | +3.7% | -5.1% |
| smollm2-360m+135m | g=4 | 0.85x | 0.83x | +3.1% | -4.6% |
| smollm2-360m+135m | g=6 | 0.79x | 0.75x | +4.7% | -6.1% |
| smollm2-360m+135m | g=8 | 0.74x | 0.71x | +4.3% | -5.7% |
| smollm2-360m+135m | g=20, conf=0.4 | 0.85x | 0.81x | +5.0% | -6.3% |

**`advisor-validation-cpu-2`: pass.** Intel(R) Core(TM) Ultra 5 226V, 4 threads, torch 2.15.0+cpu, transformers 5.26.0, at `e620ef5`. 12 prompts (humaneval, humaneval_edit) held out from tuning, 96 new tokens, greedy. Rules and plan: [`benchmarks/advisor/validation_cpu_2.yaml`](https://github.com/Mattral/FlashSpec/blob/main/benchmarks/advisor/validation_cpu_2.yaml); result: [`benchmarks/results/advisor/validation-cpu-2.json`](https://github.com/Mattral/FlashSpec/blob/main/benchmarks/results/advisor/validation-cpu-2.json). Its accuracy rule is on the speedup error.

| pair | advisor's choice | measured best | speedup error, median / worst | assisted-time error, median / worst | rules |
|---|---|---|---|---|---|
| pythia-1b+70m | g=20, conf=0.4 | g=20, conf=0.4 at 1.38x | 3.6% / 3.9% | 1.9% / 2.2% | pass |
| pythia-1b+410m | do not speculate | g=20, conf=0.4 at 0.95x | 0.6% / 5.7% | 11.3% / 18.5% | pass |
| smollm2-360m+135m | do not speculate | g=6 at 1.00x | 0.6% / 1.1% | 0.9% / 1.7% | pass |
| qwen2.5-1.5b+0.5b | g=8 | g=8 at 1.15x | 1.3% / 2.9% | 0.9% / 2.5% | pass |

Predicted and measured speedup per policy (plain generation = 1.00x). Errors are predicted / measured - 1, of the speedup and of the assisted time; the speedups divide by two plain timings taken separately (the advisor's and the measurement's), the assisted times do not:

| pair | policy | predicted | measured | speedup error | assisted-time error |
|---|---|---|---|---|---|
| pythia-1b+70m | g=1 | 0.84x | 0.80x | +3.9% | -2.2% |
| pythia-1b+70m | g=2 | 1.00x | 0.97x | +2.9% | -1.3% |
| pythia-1b+70m | g=4 | 1.22x | 1.18x | +3.4% | -1.7% |
| pythia-1b+70m | g=6 | 1.25x | 1.21x | +3.8% | -2.1% |
| pythia-1b+70m | g=8 | 1.26x | 1.22x | +3.8% | -2.2% |
| pythia-1b+70m | g=20, conf=0.4 | 1.40x | 1.38x | +1.7% | -0.1% |
| pythia-1b+410m | g=1 | 0.62x | 0.66x | -5.7% | +18.5% |
| pythia-1b+410m | g=2 | 0.77x | 0.76x | +0.6% | +11.1% |
| pythia-1b+410m | g=4 | 0.86x | 0.86x | +0.4% | +11.2% |
| pythia-1b+410m | g=6 | 0.87x | 0.87x | +0.4% | +11.3% |
| pythia-1b+410m | g=8 | 0.86x | 0.87x | -1.2% | +13.1% |
| pythia-1b+410m | g=20, conf=0.4 | 0.96x | 0.95x | +0.7% | +11.0% |
| smollm2-360m+135m | g=1 | 0.77x | 0.77x | +1.1% | -1.7% |
| smollm2-360m+135m | g=2 | 0.90x | 0.89x | +0.6% | -1.2% |
| smollm2-360m+135m | g=4 | 0.99x | 1.00x | -0.9% | +0.3% |
| smollm2-360m+135m | g=6 | 0.99x | 1.00x | -0.6% | -0.1% |
| smollm2-360m+135m | g=8 | 0.98x | 0.98x | -0.1% | -0.6% |
| smollm2-360m+135m | g=20, conf=0.4 | 1.00x | 1.00x | +0.5% | -1.2% |
| qwen2.5-1.5b+0.5b | g=1 | 0.80x | 0.79x | +1.2% | -0.8% |
| qwen2.5-1.5b+0.5b | g=2 | 0.93x | 0.91x | +2.9% | -2.5% |
| qwen2.5-1.5b+0.5b | g=4 | 1.08x | 1.06x | +2.0% | -1.6% |
| qwen2.5-1.5b+0.5b | g=6 | 1.14x | 1.12x | +1.5% | -1.0% |
| qwen2.5-1.5b+0.5b | g=8 | 1.15x | 1.15x | -0.4% | +0.8% |
| qwen2.5-1.5b+0.5b | g=20, conf=0.4 | 1.14x | 1.14x | -0.4% | +0.8% |
<!-- END GENERATED: advisor-validation -->

In the current run every pair passed, and the advisor's choice was either the
measured best policy or "do not speculate" for a pair where nothing measured
faster than plain generation. For pythia-1b+410m the assisted-time errors are
much larger than the speedup errors: the machine ran slower during the
advisor's run than during the measurement, which moves plain and assisted
time together and leaves their ratio alone. That is why the accuracy rule is
on the speedup, the number the decision rests on. Treat a predicted speedup
near the threshold as a tie.

## Limits

- Validated on one CPU so far, and the current run's prompts are code tasks
  (completion and editing); chat and prose prompts were in the first run only. The timing code waits for the device on CUDA
  and MPS, but GPU predictions have not been checked against measurements yet.
- Sampling (temperature, top-k, top-p, min-p) is replayed exactly in
  expectation, but its predictions have not been checked against timed runs
  yet. Typical, epsilon, eta and top-h sampling are not modelled.
- Batch size 1, one device.
- The costs are measured at one context length (a typical prompt plus half
  the output); very long generations change the cost per token.
- Timing on a busy machine is noisy; run the advisor where you will serve,
  with the threads and background load you serve with. The validation
  above ran on an otherwise idle laptop, so it shows the advisor at its
  most accurate; a loaded server will see more noise (which the advisor
  measures and reports, and which raises its bar for recommending).
- A confidence threshold that `transformers` adapts (it does when
  scikit-learn is installed) is replayed as static; the output says so
  when it applies.
- The heuristic schedule is not among the default candidates:
  `transformers` writes its final draft length back to the draft model, so
  each request starts where the previous one ended.
- Exactness is tested in float32. In half precision, a one-pass forward and
  a token-by-token forward can break near-ties differently, so a few rounds
  may differ.
