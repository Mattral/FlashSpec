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

`prompts.jsonl` holds one `{"prompt": "..."}` per line (or use a text file
with one prompt per line). Use prompts like the ones you serve, and
`--max-new-tokens` like your production setting.

The output lists the predicted speedup of each policy, then either a
recommendation with the lines to set it, or "do not speculate" when no
policy beats plain generation by the margin (`--margin`, default 1.05).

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
   For greedy decoding this is exact: the tests count the target and draft
   forwards of real assisted generation and compare them with the replay,
   for every policy.
3. **Costs.** On your machine: the target's forward over `k` new tokens
   with a warm cache for every `k` a policy can verify, the prefills, and
   the cost of a round and of a drafted token, fitted to short assisted
   runs on a fixed random prompt (not your prompts).
4. **Prediction.** Rounds times costs gives the predicted time of each
   policy; plain generation is measured, not predicted.

The output also gives a break-even acceptance per draft length: the
fraction of draft tokens that must be accepted for that length to tie
plain generation, under the usual simplification that each token is
accepted independently. The policies' predictions do not use that
simplification.

## Validation

The prediction was checked against measured assisted generation on held-out
prompts, with the pairs, prompts, protocol and pass rules committed before the
run (`benchmarks/advisor/validation_cpu_1.yaml`). Rules, per pair: the median
prediction error is at most 10% and the worst at most 20%; the recommended
policy reaches at least 0.95 of the best measured one, and "do not speculate"
is only right if no policy measures above 1.05x; a recommended policy never
measures slower than plain generation.

<!-- BEGIN GENERATED: advisor-validation (scripts/advisor_report.py) -->
**`advisor-validation-cpu-1`: pass.** Intel(R) Core(TM) Ultra 5 226V, 4 threads, torch 2.15.0+cpu, transformers 5.26.0, at `734309b`. 12 prompts held out from tuning, 96 new tokens, greedy. Rules and plan: [`benchmarks/advisor/validation_cpu_1.yaml`](https://github.com/Mattral/FlashSpec/blob/main/benchmarks/advisor/validation_cpu_1.yaml); result: [`benchmarks/results/advisor/validation-cpu-1.json`](https://github.com/Mattral/FlashSpec/blob/main/benchmarks/results/advisor/validation-cpu-1.json).

| pair | advisor's choice | measured best | median error | worst error | rules |
|---|---|---|---|---|---|
| pythia-1b+70m | g=20, conf=0.4 | g=20, conf=0.4 at 1.37x | 2.4% | 3.5% | pass |
| pythia-1b+410m | do not speculate | g=20, conf=0.4 at 0.92x | 6.8% | 7.8% | pass |
| smollm2-360m+135m | do not speculate | g=4 at 0.83x | 4.0% | 5.0% | pass |

Predicted and measured speedup per policy (plain generation = 1.00x; error is predicted / measured - 1):

| pair | policy | predicted | measured | error |
|---|---|---|---|---|
| pythia-1b+70m | g=1 | 0.84x | 0.82x | +2.7% |
| pythia-1b+70m | g=2 | 1.02x | 0.99x | +2.5% |
| pythia-1b+70m | g=4 | 1.22x | 1.21x | +0.7% |
| pythia-1b+70m | g=6 | 1.26x | 1.24x | +2.4% |
| pythia-1b+70m | g=8 | 1.28x | 1.23x | +3.5% |
| pythia-1b+70m | g=20, conf=0.4 | 1.39x | 1.37x | +1.5% |
| pythia-1b+410m | g=1 | 0.69x | 0.64x | +7.8% |
| pythia-1b+410m | g=2 | 0.80x | 0.75x | +6.5% |
| pythia-1b+410m | g=4 | 0.89x | 0.84x | +5.8% |
| pythia-1b+410m | g=6 | 0.88x | 0.82x | +7.4% |
| pythia-1b+410m | g=8 | 0.87x | 0.81x | +7.1% |
| pythia-1b+410m | g=20, conf=0.4 | 0.97x | 0.92x | +5.4% |
| smollm2-360m+135m | g=1 | 0.76x | 0.73x | +3.6% |
| smollm2-360m+135m | g=2 | 0.84x | 0.81x | +3.7% |
| smollm2-360m+135m | g=4 | 0.85x | 0.83x | +3.1% |
| smollm2-360m+135m | g=6 | 0.79x | 0.75x | +4.7% |
| smollm2-360m+135m | g=8 | 0.74x | 0.71x | +4.3% |
| smollm2-360m+135m | g=20, conf=0.4 | 0.85x | 0.81x | +5.0% |
<!-- END GENERATED: advisor-validation -->

Every error in this run is positive: the advisor was slightly optimistic, most
with the largest draft. Treat a predicted speedup near the margin as a tie.

## Limits

- Validated on one CPU so far. The timing code waits for the device on CUDA
  and MPS, but GPU predictions have not been checked against measurements yet.
- Greedy decoding only. Sampling changes acceptance and is not modelled yet.
- Batch size 1, one device.
- The costs are measured at one context length (a typical prompt plus half
  the output); very long generations change the cost per token.
- Timing on a busy machine is noisy; run the advisor where you will serve.
- A confidence threshold that `transformers` adapts (it does when
  scikit-learn is installed) is replayed as static.
