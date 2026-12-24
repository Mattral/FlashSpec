# Examples

The README quickstart and recipes are the main examples; a test runs
every Python block in the README and on this page, so they stay current.
The notebooks are in
[`notebooks/`](https://github.com/Mattral/FlashSpec/tree/main/notebooks).

## A CPU example with `load_drafters` (TinyLlama)

This was the quickstart before 0.3.0. It loads the drafter through
`load_drafters` (the registry path) instead of `HuggingFaceDrafter`, and
samples at temperature 1.0 on CPU in float32. With one model drafter and no
`BanditConfig`, the default `drafter_strategy="auto"` runs `composite-g6-f2`.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from flashspec import FlashSpecConfig, SamplingConfig, TRITON_AVAILABLE
from flashspec.engine import SpeculativeEngine, TargetModel, load_drafters

print(f"Triton kernels available: {TRITON_AVAILABLE}")

# Public checkpoints. Both report vocab_size 32000.
# Llama-3 reports vocab_size 128256. Do not pair it with this drafter.
drafter_id = "Felladrin/Llama-160M-Chat-v1"
target_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

config = FlashSpecConfig(
    device="cpu",
    dtype="float32",
    drafter_name=drafter_id,
    target_name=target_id,
    sampling=SamplingConfig(gamma=4, temperature=1.0),
    max_new_tokens=16,
)
# TargetModel(hub_id, device) passes device_map and needs accelerate,
# which this package does not depend on. Load the weights here and inject
# them, which is what benchmarks/harness.py does.
drafter_module = AutoModelForCausalLM.from_pretrained(
    drafter_id, torch_dtype=torch.float32
).to(config.device)
target_module = AutoModelForCausalLM.from_pretrained(
    target_id, torch_dtype=torch.float32
).to(config.device)
drafter_module.eval()
target_module.eval()
drafters = load_drafters(
    [drafter_id],
    device=config.device,
    dtype=torch.float32,
    temperature=config.sampling.temperature,
    models={drafter_id: drafter_module},
)
target = TargetModel(
    target_id,
    torch.device(config.device),
    torch.float32,
    model=target_module,
)
engine = SpeculativeEngine(config, drafters, target)
tokenizer = AutoTokenizer.from_pretrained(target_id)
prompt = tokenizer("The capital of France is", return_tensors="pt").input_ids
result = engine.generate(prompt, max_new_tokens=16)
new_ids = result.output_ids[0]
new_ids = new_ids[new_ids != -1]
print(tokenizer.decode(new_ids, skip_special_tokens=True))
```

Both checkpoints are public. `SpeculativeEngine` accepts a drafter and a target that share a tokenizer but have embedding tables of different sizes. `benchmarks/harness.py` and the advisor refuse such a pair, because HuggingFace assisted generation needs equal sizes. `notebooks/01_quickstart.py` is a separate CPU toy: the names are `"toy"`, the log-probs are random, and it does not download these checkpoints. With one drafter the bandit cannot adapt, and the loader says so.

## Use your own drafter

Any HuggingFace causal LM with the target's tokenizer works as `HuggingFaceDrafter(model_id, device, dtype, model=...)`. Anything else implements the `DraftModel` protocol: `generate_draft` returns `gamma` proposed ids and the log-probability rows they were drawn from, shape `(batch, gamma, vocab)` over the target's vocabulary, float32. The proposed ids must exist in the target's embedding table. `HuggingFaceDrafter` handles a table of another size than the target's itself.

The block below reuses `config`, `target` and `prompt` from the example above.

```python
class RepeatLast:
    """Proposes the last token gamma times; its q is one-hot, so Algorithm 1 stays exact."""

    def __init__(self, vocab_size: int) -> None:
        self.vocab_size = vocab_size

    def generate_draft(self, input_ids: torch.Tensor, gamma: int) -> tuple[torch.Tensor, torch.Tensor]:
        ids = input_ids[:, -1:].repeat(1, gamma)
        return ids, self.compute_logprobs(input_ids, ids)

    def compute_logprobs(self, input_ids: torch.Tensor, draft_token_ids: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.one_hot(draft_token_ids, self.vocab_size).float().log()

own = SpeculativeEngine(config, [RepeatLast(target.vocab_size)], target)
result = own.generate(prompt, max_new_tokens=32)
```

The proposals must be draws from the distribution you return; Algorithm 1 is then exact for any drafter, and a poor drafter only lowers the acceptance rate. Under the default `"auto"` your drafter becomes the composite's fallback; pass `drafter_strategy="bandit"` to run it alone. To build a drafter by name with `load_drafters`, decorate its class with `@flashspec.register("name")`.

## Serve with the container image

The release image runs the same server as the README's `python -m flashspec.serve`
recipe. Arguments replace its default command, so pass `--host 0.0.0.0`. The
volume keeps downloaded checkpoints between runs. The `curl` line sends one
request:

```bash
docker run --gpus all -p 8000:8000 -v flashspec-hf:/home/flashspec/.cache/huggingface ghcr.io/mattral/flashspec:0.5.0 \
    --target Qwen/Qwen2.5-1.5B-Instruct --drafter Qwen/Qwen2.5-0.5B-Instruct \
    --device cuda:0 --dtype float16 --temperature 0 --host 0.0.0.0
```

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Name three primary colors."}], "max_tokens": 32}'
```

