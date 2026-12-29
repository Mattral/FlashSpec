# FlashSpec

Test whether speculative decoding keeps your model's output distribution, in vLLM, SGLang, `transformers` or your own code.

[![PyPI](https://img.shields.io/pypi/v/flashspec)](https://pypi.org/project/flashspec/)
[![Python](https://img.shields.io/pypi/pyversions/flashspec)](https://pypi.org/project/flashspec/)
[![CI](https://github.com/Mattral/FlashSpec/actions/workflows/ci.yml/badge.svg)](https://github.com/Mattral/FlashSpec/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-readthedocs-blue)](https://flashspec.readthedocs.io)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.20766119-blue)](https://doi.org/10.5281/zenodo.20766119)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](https://github.com/Mattral/FlashSpec/blob/main/LICENSE)

## What it is

Speculative decoding should give the same output distribution as sampling from the target model alone. A wrong sampler still writes fluent text, so a bug here is easy to miss. FlashSpec's **conformance kit** runs a decoder on tiny models whose exact output distribution can be computed, and tests its samples against it.

In SGLang 1.0.1 the kit reproduces [a bug another user had reported](https://github.com/sgl-project/sglang/issues/43725); the issue was closed for inactivity, and [the fix](https://github.com/sgl-project/sglang/pull/43742) is still open. In vLLM 0.35.0 and 0.36.0 the kit detects no deviation in the settings it covers. Some of these runs had a proposed crash fix applied ([results and limits](https://github.com/Mattral/FlashSpec/blob/main/docs/conformance.md#results)).

The package also has an advisor and an engine. Both get bug fixes, and no new features are planned for them.

| You want to know | Use | Needs |
|---|---|---|
| Does my speculative decoder keep the model's distribution? | the [conformance kit](https://github.com/Mattral/FlashSpec#test-a-speculative-decoder) | a CPU, `transformers` 5.x |
| Will `transformers` assisted generation be faster for my models and prompts? | the [advisor](https://github.com/Mattral/FlashSpec#advisor) | `transformers` 5.x; validated on CPU |
| Can I decode faster on one GPU, one request at a time? | the [engine](https://github.com/Mattral/FlashSpec#when-to-use-the-engine) | a CUDA GPU |

## Test a speculative decoder

This checks `transformers` assisted generation. After the install, which includes PyTorch, it takes about 90 seconds on a laptop CPU and downloads no models:

```bash
pip install flashspec
python -m flashspec.conformance run --suite transformers --samples 1000 --out report.json
```

The end of its output:

```text
           pass  assisted-static-rep1.3           p=0.124  delta=0.12  rounds: pass p=0.207
           pass  assisted-static-compiled-T1      p=0.0677  delta=0.118  rounds: pass p=0.944
           pass  prompt-lookup-T1                 p=0.527  delta=0.118  rounds: not modelled
suite verdict: pass
rounds verdict: pass
```

`delta` is the smallest total variation distance from the exact distribution that the test finds with about 90% probability. In this quick run it is 0.11 to 0.13 ([stored run](https://github.com/Mattral/FlashSpec/blob/main/benchmarks/results/conformance_first_try/transformers-2026-12-28.json)). Without `--samples 1000`, the test draws 20,000 samples per case and finds errors three to four times smaller; that took about 30 minutes ([stored run](https://github.com/Mattral/FlashSpec/blob/main/benchmarks/results/conformance/transformers-2026-12-06.json)). A pass means that no deviation of that size was detected. Smaller errors can go unnoticed, and so can bugs that need a large vocabulary or a long context ([limits](https://github.com/Mattral/FlashSpec/blob/main/docs/conformance.md#limits)).

The second verdict comes from the [rounds test](https://github.com/Mattral/FlashSpec/blob/main/docs/conformance.md#the-rounds-test). It compares how many verification rounds the decoder needed with the number calculated for these drafts, where the kit can calculate it. If only this test fails, either the drafts differ from what was declared, which costs speed, or the acceptance step has an error too small for the output test. The command exits with 1 if either test fails.

### Your own decoder

If your code can run the kit's tiny Llama models, wrap it in a function that returns the new token ids. This small decoder has a common mistake: after a rejection it draws from `p`, where it should draw from the part of `p` above `q`.

```python
import torch
from flashspec.conformance import Case, OracleSpec, SamplingSettings, build_oracle_pair, run_suite
from flashspec.conformance.suites import DEFAULT_PROMPT

target, draft = build_oracle_pair(OracleSpec())

@torch.no_grad()
def my_decoder(prompt_ids, new_tokens, settings):
    ids = prompt_ids
    for _ in range(new_tokens):
        p, q = (torch.softmax(model(ids[None]).logits[0, -1] / settings.temperature, dim=-1)
                for model in (target, draft))
        token = torch.multinomial(q, 1)
        if torch.rand(1) >= p[token] / q[token]:
            token = torch.multinomial(p, 1)  # wrong; right: (p - q).clamp(min=0)
        ids = torch.cat([ids, token])
    return tuple(ids[len(prompt_ids):].tolist())

case = Case("my-decoder", lambda: my_decoder, SamplingSettings(temperature=0.7))
report = run_suite("mine", [case], target, torch.tensor(DEFAULT_PROMPT), new_tokens=3, n=1000, seed=0)
print(report["verdict"])  # fail; with the right line: pass
```

Engines that load Hugging Face checkpoints or generate in batches: [testing another engine](https://github.com/Mattral/FlashSpec/blob/main/docs/conformance.md#testing-another-engine).

### vLLM and SGLang

These two suites start the engine, check it and shut it down: vLLM with a draft model, SGLang with a draft model and n-gram drafts. Install FlashSpec into the environment that has the engine, then run its suite:

```bash
pip install "flashspec>=0.7.0"
python -m flashspec.conformance run --suite vllm --engine-arg enforce_eager=true --out report.json
python -m flashspec.conformance run --suite sglang --out report.json  # in SGLang's environment
```

- Without `enforce_eager=true`, vLLM 0.35.0 and 0.36.0 can crash on a GPU ([proposed fix](https://github.com/vllm-project/vllm/pull/76906)). With it, CUDA graphs are not tested.
- We ran both suites on a Colab T4 with the default 20,000 samples per case ([plan](https://github.com/Mattral/FlashSpec/blob/main/benchmarks/configs/conformance_live_1.yaml), [reports](https://github.com/Mattral/FlashSpec/tree/main/benchmarks/results/conformance_live/colab-t4-1)). vLLM 0.36.0 passes in about 10 minutes. SGLang 1.0.1 takes about 26 minutes and fails, as expected, because of the bug above and because its draft model does not see the first prompt token ([proposed fix](https://github.com/sgl-project/sglang/pull/61392)).
- Use a GPU for the `vllm` suite. On our laptop CPU, some of vLLM 0.35.0's Triton kernels crash or give wrong results.

The other vLLM and SGLang results in the docs come from longer scripts. [What each suite covers](https://github.com/Mattral/FlashSpec/blob/main/docs/conformance.md#vllm-and-sglang).

## Install

```bash
pip install flashspec
```

You need Python 3.11 or later, PyTorch 2.2 or later and transformers 4.57.1 or later (the compiled path: 5.4 or later; the advisor and the conformance kit: 5.x). Source installs, Windows and macOS: [docs/install.md](https://github.com/Mattral/FlashSpec/blob/main/docs/install.md).

## Advisor

The advisor predicts whether `transformers` assisted generation will be faster for you. It replays `transformers` assisted generation over your own prompts, measures what each step costs on your machine, and predicts the speedup of each draft-length setting. Then it recommends one (with the lines to set it on the draft model, where `transformers` reads it) or says not to speculate. Greedy decoding; validated on CPU against measured runs with pre-registered pass rules ([docs/advisor.md](https://github.com/Mattral/FlashSpec/blob/main/docs/advisor.md)).

```bash
python -m flashspec.advisor --target Qwen/Qwen2.5-1.5B-Instruct \
    --draft Qwen/Qwen2.5-0.5B-Instruct --prompts prompts.jsonl --chat
```

## Engine

### When to use the engine

The engine wraps an existing HuggingFace causal LM and a smaller drafter that shares its tokenizer: the drafter proposes tokens, your model checks them in one forward pass, and the output is your model's own. Sampling keeps your model's distribution, and greedy mode gives the same tokens up to fp16 ties ([correctness](https://github.com/Mattral/FlashSpec#correctness)).

The measured scope is one Colab Tesla T4 running `Qwen/Qwen2.5-1.5B-Instruct` verified by `Qwen/Qwen2.5-0.5B-Instruct` at batch 1, where FlashSpec with default settings was faster than HuggingFace `generate` compiled the same way in every measured cell ([results](https://github.com/Mattral/FlashSpec#results)). The same config also ran as single runs on Modal T4, A100 and H100 GPUs, each on a different host; those are not general results for any GPU ([other GPUs](https://github.com/Mattral/FlashSpec#other-gpus-on-modal)). No other model pair has been timed. The engine is a single-device library with a small HTTP server, not a serving stack.

Use it when:

- you run a HuggingFace causal LM on a CUDA GPU, one request at a time (batch 1);
- you have a smaller drafter with the same tokenizer, or your outputs copy from the prompt (code edits, quoting), where the built-in prompt-lookup drafter needs no second model;
- you need your model's exact output, not an approximation of it.

Not yet:

- **CPU.** The recorded CPU end-to-end runs were slower than plain decoding ([history](https://github.com/Mattral/FlashSpec/blob/main/docs/benchmarks.md#historical-and-microbenchmark-results)). On CPU, the [advisor](https://github.com/Mattral/FlashSpec#advisor) tells you whether `transformers`' own assisted generation is faster for your models and prompts.
- **Batch > 1.** Larger batches use a generic loop that reads the device several times per step and has not been measured.
- **First-call latency.** On CUDA the first `generate` compiles and captures CUDA graphs, which can take minutes. `compile=False` skips that, but in the release run the eager path was slower than compiled HuggingFace ([every method](https://github.com/Mattral/FlashSpec/blob/main/docs/benchmarks.md#release-run-every-method)).
- **Speed on other model pairs.** Not measured. Other GPUs have only the single Modal runs above.

### Engine extras and container image

| extra | adds | when you want it |
|---|---|---|
| `flashspec[gpu]` | Triton (Linux only) | The compiled path; Linux CUDA builds of PyTorch already ship Triton. |
| `flashspec[serve]` | FastAPI, uvicorn, httpx, accelerate | The OpenAI-compatible server. |
| `flashspec[asm]` | `flashspec-asm-kernel` (Linux x86-64) | An experimental CPU kernel; no end-to-end speedup. |

Each release is also a server image on GitHub Container Registry, built from the PyPI release on CUDA 13.0 and run as a non-root user. It needs an NVIDIA GPU and the NVIDIA Container Toolkit, and by default serves the measured pair in fp16 on port 8000.

```bash
docker pull ghcr.io/mattral/flashspec:0.7.0
docker run --gpus all -p 8000:8000 ghcr.io/mattral/flashspec:0.7.0
```

### Engine quickstart

This loads the measured model pair, decodes greedily, and prints the text and the speed. With one model drafter the default `drafter_strategy="auto"` runs `composite-g6-f2`: prompt lookup when the context has a match, else the drafter (see [Choose a drafter](https://github.com/Mattral/FlashSpec#choose-a-drafter)). Without CUDA it falls back to CPU and float32, which is slow.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from flashspec import FlashSpecConfig, SamplingConfig, SpeculativeEngine
from flashspec.engine import HuggingFaceDrafter, TargetModel
target_id, drafter_id = "Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-0.5B-Instruct"  # same tokenizer
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dtype = torch.float16 if device.type == "cuda" else torch.float32
load = lambda name: AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(device)
target = TargetModel(target_id, device, dtype, model=load(target_id))
drafter = HuggingFaceDrafter(drafter_id, device, dtype, model=load(drafter_id))
config = FlashSpecConfig(device=str(device), sampling=SamplingConfig(temperature=0.0))  # greedy
engine = SpeculativeEngine(config, [drafter], target)
tokenizer = AutoTokenizer.from_pretrained(target_id)
prompt = tokenizer("def fibonacci(n):", return_tensors="pt").input_ids.to(device)
engine.generate(prompt, max_new_tokens=128)  # the first call on CUDA compiles (can take minutes)
result = engine.generate(prompt, max_new_tokens=128)
print(tokenizer.decode(result.output_ids[0, : result.n_tokens_generated], skip_special_tokens=True))
print(f"{result.tokens_per_second:.1f} tok/s, acceptance {result.acceptance_rate:.2f}")
print("drafter strategy:", engine.drafter_strategy)  # composite-g6-f2 with one model drafter
```

`output_ids` has shape `(batch, max_new_tokens)` and pads a row that stopped early with `-1`; `n_tokens_generated` counts the real tokens. `TargetModel` and `HuggingFaceDrafter` take the loaded modules through `model=`; without it, `TargetModel` loads with `device_map`, which needs `accelerate`.

### Recipes

The recipes reuse `target`, `drafter`, `device`, `prompt` and `tokenizer` from the quickstart.

#### Choose a drafter

Three kinds, all lossless: a **model drafter** (`HuggingFaceDrafter`, as in the quickstart); **prompt lookup** (`NgramDrafter`), which continues the most recent earlier match of the last 1 to 3 tokens and needs no second model; and a **composite**, which uses prompt lookup when the context has a match and the model drafter otherwise. `FlashSpecConfig.drafter_strategy` picks the arms when you do not pass `arms=` (the server's `--drafter-strategy` takes the same names):

| strategy | what drafts each step | drafters to pass |
|---|---|---|
| `"auto"` (default) | `"composite-g6-f2"` with one model drafter, else the `"bandit"` path | one or more |
| `"bandit"` | one arm per drafter at `sampling.gamma`, chosen online (experimental) | one or more |
| `"composite-g4"` | prompt lookup up to 4 tokens on a match, else the model drafter drafts 4 | a model drafter |
| `"composite-g6-f2"` | prompt lookup up to 6 tokens on a match, else the model drafter drafts 2 | a model drafter |

A composite runs at batch 1 with `variant` `"rejection"` or `"greedy"`; under `"auto"`, other calls use the model drafter at `sampling.gamma`, and an explicit composite raises. Lookup steps use Algorithm 1 with a one-hot draft distribution, so they stay lossless. `engine.drafter_strategy` and `engine.drafter_strategy_reason` say what ran and why, and `drafter_strategy="bandit"` restores the 0.2.0 behaviour.

```python
from flashspec import BanditConfig
from flashspec.engine import NgramDrafter

greedy = SamplingConfig(temperature=0.0)
composite = FlashSpecConfig(device=str(device), drafter_strategy="composite-g6-f2", sampling=greedy)
engine = SpeculativeEngine(composite, [drafter, NgramDrafter()], target)
result = engine.generate(prompt, max_new_tokens=64)
print(engine.arms, [step.drafter for step in result.arm_steps])  # drafter used at each step

lookup_only = FlashSpecConfig(device=str(device), drafter_strategy="bandit",  # one arm per drafter
                              bandit=BanditConfig(n_arms=1), sampling=greedy)
lookup = SpeculativeEngine(lookup_only, [NgramDrafter()], target)
```

The default was picked by a rule fixed before its run, and which drafter is fastest depends on the prompts ([how the default was chosen](https://github.com/Mattral/FlashSpec/blob/main/docs/benchmarks.md#release-run-every-method)). Several arms plus a selector (`UCB1Selector(n_arms=k)` or `ThompsonSelector(n_arms=k)` from `flashspec.bandit`, passed as `SpeculativeEngine`'s fourth argument) let a bandit choose online; that is experimental ([bandit](https://github.com/Mattral/FlashSpec/blob/main/docs/bandit.md)).

#### Greedy or sampling

```python
greedy = SamplingConfig(temperature=0.0)            # same tokens as generate's plain greedy (see Correctness)
sampled = SamplingConfig(temperature=0.7, seed=0)   # Algorithm 1: same distribution as the target
drafter.set_temperature(0.7)                        # draft at the target's temperature
config = FlashSpecConfig(device=str(device), sampling=sampled)
engine = SpeculativeEngine(config, [drafter], target)
result = engine.generate(prompt, max_new_tokens=64)
```

The default is `temperature=1.0`, which samples. `temperature=0.0` selects greedy. `seed` makes one call reproducible; `seed=None` uses the global RNG. `variant="typical"` is lossy and is not on the fast path.

#### Turn compile off

```python
config = FlashSpecConfig(device=str(device), compile=False, sampling=SamplingConfig(temperature=0.0))
engine = SpeculativeEngine(config, [drafter], target)
print(engine.compiled, "|", engine.compile_decision.reason)
```

The default `compile="auto"` turns the compiled path on when the device is CUDA, Triton is installed and transformers is 5.4 or later. The engine logs one line saying which path runs and why. Set `compile=False` before a compiled engine has run on the same `TargetModel` and drafter: the compiled path moves those wrappers onto static caches, and they stay there. The server takes `--compile off`.

#### Run the OpenAI-compatible server

```bash
pip install "flashspec[serve]"
python -m flashspec.serve --target Qwen/Qwen2.5-1.5B-Instruct --drafter Qwen/Qwen2.5-0.5B-Instruct \
    --device cuda:0 --dtype float16 --temperature 0
```

The server has `POST /v1/chat/completions`, `POST /v1/completions`, `GET /health` and `GET /metrics`, on one process and one device, with no streaming and no continuous batching. Temperature and gamma are fixed at start; a request with another temperature is rejected. Every flag: [server flags](https://github.com/Mattral/FlashSpec/blob/main/docs/api/index.md#server-flags); the container image and a request: [docs/examples.md](https://github.com/Mattral/FlashSpec/blob/main/docs/examples.md#serve-with-the-container-image).

#### Use your own drafter

Any HuggingFace causal LM with the target's tokenizer works as `HuggingFaceDrafter(model_id, device, dtype, model=...)`, also when its embedding table has another size than the target's (Qwen2.5-7B and Qwen2.5-0.5B differ this way). Anything else implements the `DraftModel` protocol; a worked example, the rules it must follow and the registry are in [docs/examples.md](https://github.com/Mattral/FlashSpec/blob/main/docs/examples.md#use-your-own-drafter).

### API at a glance

The compute dtype is the one the model wrappers load with or are given; `FlashSpecConfig.dtype` is recorded with the config and not applied.

<!-- BEGIN GENERATED: api (scripts/readme_api.py) -->
Generated from the code by `scripts/readme_api.py`; a test fails when it is stale. Fields and signatures are in the [API reference](https://flashspec.readthedocs.io/en/latest/api/).

| API | What it does |
|---|---|
| `flashspec.FlashSpecConfig` | Top-level FlashSpec runtime configuration. |
| `flashspec.SamplingConfig` | Configuration for speculative sampling. |
| `flashspec.BanditConfig` | Configuration for the online bandit draft selector. |
| `flashspec.SpeculativeEngine` | Adaptive speculative-decoding inference engine. |
| `flashspec.SpeculativeEngine.generate` | Run the speculative decoding generation loop. |
| `flashspec.GenerationResult` | Result of a single `SpeculativeEngine.generate` call. |
| `flashspec.engine.TargetModel` | Wrapper around a HuggingFace CausalLM used as the speculative verifier. |
| `flashspec.engine.HuggingFaceDrafter` | Draft model backed by a HuggingFace causal LM. |
| `flashspec.engine.load_drafters` | Instantiate drafters in arm order. |
| `flashspec.engine.NgramDrafter` | Prompt-lookup drafter: continue the most recent earlier match of the last n tokens. |
| `flashspec.engine.ArmSpec` | One bandit arm. |
| `flashspec.bandit.UCB1Selector` | UCB1 bandit selector for adaptive draft-model selection. |
| `flashspec.bandit.ThompsonSelector` | Thompson sampling bandit selector for draft-model selection. |
| `flashspec.engine.DraftModel` | Protocol that every draft model must satisfy. |
| `flashspec.register` | Class decorator that registers a draft model under `name`. |
| `flashspec.TRITON_AVAILABLE` | `True` only on Linux with Triton installed. |

Defaults that change behaviour:

- `compile="auto"`: the compiled path (static KV cache, CUDA graphs) runs when the device is CUDA, Triton is installed and transformers is 5.4 or later.
- `temperature=1.0`: the default samples (`variant="rejection"`); `temperature=0.0` is greedy.
- `drafter_strategy="auto"`: one model drafter runs `"composite-g6-f2"`; otherwise one arm per drafter at `gamma=4`.
- `BanditConfig(n_arms=2)`: a `BanditConfig` you pass must match the number of arms.
- `device="cuda:0"` and `max_new_tokens=512` unless you set them.

Server flags: [docs/api/index.md](https://github.com/Mattral/FlashSpec/blob/main/docs/api/index.md#server-flags).
<!-- END GENERATED: api -->

### Results

![Bar chart of tokens per second on a Tesla T4 for compiled FlashSpec, compiled HuggingFace generate and eager HuggingFace generate, on HumanEval and MT-Bench, greedy and T=0.7 (bundle 3c43e08, default settings). The values are in the table below.](https://raw.githubusercontent.com/Mattral/FlashSpec/main/docs/images/throughput_3c43e08.png)

<!-- BEGIN GENERATED: status (scripts/ingest_gpu_bundle.py) -->
Measured at git `3c43e08` on one Tesla T4: `Qwen/Qwen2.5-1.5B-Instruct` verified by `Qwen/Qwen2.5-0.5B-Instruct`, fp16, batch 1, drafter strategy `composite-g6-f2`, 10 prompts per set, 128 new tokens. Numbers are rounded to 3 significant figures.

| dataset | mode | FlashSpec tok/s | compiled HF tok/s | vs compiled HF | greedy match |
|---|---|---|---|---|---|
| humaneval | greedy | 84.2 | 50.8 | **1.67** (1.46 to 1.79) | 9/10 |
| humaneval | T=0.7 | 75.7 | 50.4 | **1.50** (1.33 to 1.70) | n/a |
| mt_bench | greedy | 65.6 | 51.6 | **1.27** (1.19 to 1.38) | 8/10 |
| mt_bench | T=0.7 | 63.1 | 50.2 | **1.26** (1.14 to 1.51) | n/a |

**vs compiled HF** is the median of per-prompt speedups over HuggingFace `generate` on a static cache compiled the same way (CUDA graphs); above 1 means FlashSpec was faster. In brackets: the 95% t-interval for the mean of the same per-prompt speedups, with each prompt timed once. **Greedy match** counts prompts whose tokens equal compiled HuggingFace's, token for token; sampled rows have none to count.

Cold start: the first compiled call in this run took 3 min 43 s (compilation and CUDA-graph capture); the table excludes it.

Eager FlashSpec, eager and assisted HuggingFace, acceptance and forward cost for the same run, at full precision: [docs/benchmarks.md](https://github.com/Mattral/FlashSpec/blob/main/docs/benchmarks.md#release-run-every-method).
<!-- END GENERATED: status -->

The chart (`scripts/readme_chart.py`) and the table read the same stored JSONs under [benchmarks/results/gpu/3c43e08](https://github.com/Mattral/FlashSpec/tree/main/benchmarks/results/gpu/3c43e08). Provenance, earlier bundles and microbenchmarks: [docs/benchmarks.md](https://github.com/Mattral/FlashSpec/blob/main/docs/benchmarks.md).

#### Other GPUs on Modal

<!-- BEGIN GENERATED: modal-gpus (scripts/gpu_compare_report.py) -->
The 0.3.0 release config ran unchanged on Modal at git `ed20144`: 2 runs on Tesla T4, 1 run on NVIDIA A100-SXM4-40GB and 1 run on NVIDIA H100 80GB HBM3, with the decision rules written into [the configs](https://github.com/Mattral/FlashSpec/blob/main/benchmarks/configs/qwen_modal_t4_control.yaml) before any run. Each is a single run of 10 prompts per set (128 new tokens, `composite-g6-f2`), and each landed on a different host, so none is a general result for its GPU, and at batch 1 a difference between GPUs is also a difference between hosts. Each cell is the median of per-prompt speedups of compiled FlashSpec over compiled HuggingFace `generate` (Rule A), with the ratio of median throughputs in brackets, rounded to 3 significant figures.

| run (GPU) | humaneval greedy | humaneval T=0.7 | mt_bench greedy | mt_bench T=0.7 |
|---|---|---|---|---|
| t4-control-1 (Tesla T4) | 1.67 (1.68) | 1.54 (1.55) | 1.22 (1.22) | 1.25 (1.22) |
| t4-control-2 (Tesla T4) | 1.69 (1.68) | 1.53 (1.52) | 1.28 (1.28) | 1.27 (1.26) |
| a100 (NVIDIA A100-SXM4-40GB) | 1.43 (1.43) | 1.42 (1.43) | 1.09 (1.10) | 1.08 (1.08) |
| h100 (NVIDIA H100 80GB HBM3) | 1.18 (1.14) | 1.14 (1.14) | 1.04 (0.985) | 1.03 (1.03) |

The 95% t-interval of the mean per-prompt speedup includes 1 in 3 of 16 cells, which therefore show no clear difference: a100 mt_bench T=0.7 (1.00 to 1.17); h100 mt_bench greedy (0.91 to 1.11); h100 mt_bench T=0.7 (0.92 to 1.11).

Hosts (the sandbox masks the CPU model name):

| run | cloud and region | CPU family | MHz |
|---|---|---|---|
| t4-control-1 | GCP, ap-southeast | GenuineIntel family 6 model 85, 14 CPUs | 2000 |
| t4-control-2 | AWS, us-west | GenuineIntel family 6 model 85, 18 CPUs | 3127 |
| a100 | OCI, us-east | AuthenticAMD family 25 model 1, 18 CPUs | 3249 |
| h100 | not reported, eu-south | GenuineIntel family 6 model 143, 18 CPUs | 2995 |

In h100, mt_bench greedy, the two statistics disagree: the median of per-prompt ratios is 1.04, but the median throughputs are 272 tok/s for compiled FlashSpec and 276 tok/s for compiled HF (ratio 0.985), so that cell is not evidence either way.

**Rule B failed**: 2 of 2 Modal T4 runs did not reproduce the Colab run (`3c43e08`) within S = 4.97%, the largest compiled-HF difference between earlier Colab T4 sessions (11 of 16 median-throughput differences exceed it). So the Modal rows are not comparable with the Colab T4 table above, and GPUs are compared only within Modal.

![Two panels. Left: compiled FlashSpec over compiled HuggingFace generate per dataset and mode, for the Colab T4 and each Modal run, with a dashed line at 1. Right: compiled FlashSpec median tokens per second for the same runs. The values are in the tables in this section.](https://raw.githubusercontent.com/Mattral/FlashSpec/main/docs/images/modal_gpus.png)

*Left: compiled FlashSpec over compiled HuggingFace `generate` per cell; the filled dot is the median of per-prompt ratios (Rule A), the open diamond beside it the ratio of median throughputs (informational), and the dashed line marks 1. Right: compiled FlashSpec median tokens per second. Every point is a single run of 10 prompts per set, and each Modal run landed on a different host (cloud, region and CPU clock differ; the CPU model is masked), so at batch 1 a difference between GPUs is also a difference between hosts. The Colab T4 is bundle `3c43e08`; the Modal runs are at `ed20144`. Rule B failed, so the Colab T4 is shown for reference, not as a baseline for the Modal runs.*

Everything else (Rule B per cell, run-to-run spread, output identity with the Colab run, cross-GPU throughput ratios, full-precision values) is in [report.md](https://github.com/Mattral/FlashSpec/blob/main/benchmarks/results/gpu_modal/report.md).
<!-- END GENERATED: modal-gpus -->

### How it works

Each batch-1 step does four things:

1. The drafter proposes gamma tokens, with gamma forwards on its own KV cache (a lookup drafter runs no model).
2. The target runs one forward over the pending token and the gamma drafts.
3. The accept/reject test runs on the device: Algorithm 1 rejection sampling at temperature > 0, or the longest prefix that matches the target's argmax at temperature 0.
4. One device-to-host read returns the accept count and the next token, and both caches are cropped by bookkeeping, with no extra forward.

With `compile` on, both models run on static KV caches and the fixed-shape decode and verify calls replay as CUDA graphs. Diagrams, batching and the proof sketch: [docs/architecture.md](https://github.com/Mattral/FlashSpec/blob/main/docs/architecture.md).

### Correctness

- **Sampling is lossless.** Rejection sampling follows Algorithm 1 of Leviathan et al. (2023): a draft token `x` is kept with probability `min(1, p(x)/q(x))`, and a rejection samples from `max(0, p - q)`, normalised, so the output follows your model's distribution for any drafter. CI checks this with chi-squared tests: [model drafters](https://github.com/Mattral/FlashSpec/blob/main/tests/integration/test_output_distribution.py) and [prompt lookup](https://github.com/Mattral/FlashSpec/blob/main/tests/integration/test_output_distribution_ngram.py), which also show the checks fail on deliberately wrong residuals.
- **Greedy equals HuggingFace's plain greedy.** At temperature 0 the output is what `model.generate(do_sample=False)` returns once the checkpoint's own generation settings are cleared (`model.generation_config = GenerationConfig()`), token for token. `generate` applies those settings in greedy mode too (Qwen2.5-Instruct ships `repetition_penalty=1.1`); FlashSpec does not read them. It also stops at an end token only if you name one, with `eos_token_ids` in `FlashSpecConfig` or in the `generate` call. CI checks the equality in float32 on CPU ([test_greedy_gold.py](https://github.com/Mattral/FlashSpec/blob/main/tests/unit/test_greedy_gold.py)).
- **The fp16 caveat.** On a GPU in fp16, kernels of different shapes can round an exact tie between the top two tokens differently, so greedy output can differ from HuggingFace at such a tie. A T4 diagnostic found every path token-exact in fp32 and every fp16 divergence at an exact top-2 tie ([diagnostic JSON](https://github.com/Mattral/FlashSpec/blob/main/benchmarks/results/diagnostics/width_gpu_t4_125d1a1.json)). The greedy-match column above counts matching prompts; the release run's mismatches are such ties ([details](https://github.com/Mattral/FlashSpec/blob/main/docs/benchmarks.md#the-030-release-measurement)).
- `variant="typical"` is lossy. `"rejection"` and `"greedy"` are the lossless variants.

## Status and limitations

FlashSpec is alpha, version 0.7.0.

- **Conformance kit.** Tiny Llama models with 16 tokens, and 3 or 4 new tokens. Large vocabularies, long contexts and other architectures are not covered ([limits](https://github.com/Mattral/FlashSpec/blob/main/docs/conformance.md#limits)). The other points are about the engine.
- **Measured scope.** The Colab T4 run in [Results](https://github.com/Mattral/FlashSpec#results): one model pair, fp16, batch 1, default settings. The Modal runs are single runs on different hosts, and Rule B failed, so they are not general results for their GPUs. Other model pairs and batch sizes are not timed; the Llama-3-8B H100 numbers in the docs are design targets. A separate check of correctness, not speed, passed with Qwen2.5-7B and Qwen2.5-0.5B on one NVIDIA A10 ([results](https://github.com/Mattral/FlashSpec/tree/main/benchmarks/results/engine_gpu_check)).
- **The first call compiles** (minutes on CUDA); later calls reuse the graphs, and the tables exclude that call.
- **Batch > 1** uses a generic loop that forwards only the largest group of rows sharing a context length.
- **Single device.** One process and one GPU or CPU; the server has no streaming, paged KV cache or continuous batching.
- **Windows and macOS.** `pip install flashspec` works, but Triton is Linux-only, so the compiled path is Linux + CUDA only.
- **Experimental:** the bandit selector, which did not beat the best fixed arm in its measured run ([docs/bandit.md](https://github.com/Mattral/FlashSpec/blob/main/docs/bandit.md)), and the Triton and assembly kernels, which are not on the generation path ([docs/kernels.md](https://github.com/Mattral/FlashSpec/blob/main/docs/kernels.md)).
- **Not scheduled:** a contextual bandit, a larger target and the batch > 1 path ([docs/postponed.md](https://github.com/Mattral/FlashSpec/blob/main/docs/postponed.md)).

## Citing

Cite the preprint, [10.5281/zenodo.20766119](https://doi.org/10.5281/zenodo.20766119) (Zenodo, June 2026); BibTeX-ready metadata is in [`CITATION.cff`](https://github.com/Mattral/FlashSpec/blob/main/CITATION.cff). [`paper/flashspec.tex`](https://github.com/Mattral/FlashSpec/blob/main/paper/flashspec.tex) is a later draft that has not been deposited.

## Contributing

See [CONTRIBUTING.md](https://github.com/Mattral/FlashSpec/blob/main/CONTRIBUTING.md). `make test` runs the unit and integration suites on CPU, with no GPU needed. Test commands, the repository layout and links to the papers and notebooks are in [docs/development.md](https://github.com/Mattral/FlashSpec/blob/main/docs/development.md). Changes are in the [CHANGELOG](https://github.com/Mattral/FlashSpec/blob/main/CHANGELOG.md); an index for AI agents is in [llms.txt](https://github.com/Mattral/FlashSpec/blob/main/llms.txt).

## License

Apache 2.0. See [LICENSE](https://github.com/Mattral/FlashSpec/blob/main/LICENSE).
