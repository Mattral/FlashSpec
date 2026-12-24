"""Check the engine's compiled path on a GPU against a config with fixed rules.

    python scripts/engine_gpu_check.py --config benchmarks/configs/engine_gpu_check_1.yaml \
        --out result.json

The rules are in the config's header. Exit code 0 when all hold, 1 otherwise.
``gpu_runs/modal_engine_check.py`` runs it on Modal.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flashspec import FlashSpecConfig, SamplingConfig, SpeculativeEngine, __version__  # noqa: E402
from flashspec.engine import HuggingFaceDrafter, TargetModel  # noqa: E402


def logit_gaps(model: Any, prompt: torch.Tensor, answer: torch.Tensor) -> torch.Tensor:  # noqa: ANN401
    """Top logit minus the logit of each answer token, from one forward without a cache."""
    ids = torch.cat([prompt, answer], dim=1)
    with torch.no_grad():
        logits = model(ids, use_cache=False).logits[0, prompt.shape[1] - 1 : -1].float()
    chosen = logits.gather(-1, answer[0].unsqueeze(-1)).squeeze(-1)
    return logits.max(-1).values - chosen


def engine_problems(engine: SpeculativeEngine, target: Any, drafter: Any) -> list[str]:  # noqa: ANN401
    """Why this engine did not run on the compiled path, if it did not."""
    problems = [] if engine.compiled else [f"not compiled: {engine.compile_decision.reason}"]
    for name, owner in (("target", target), ("drafter", drafter)):
        session = owner._inc
        if not getattr(session, "_cache_used", False) or not session.enabled:
            problems.append(f"{name}: static cache not in use")
        if getattr(session, "compile_fallback_reason", None):
            problems.append(f"{name}: {session.compile_fallback_reason}")
    return problems


def check_pair(config: dict[str, Any], device: torch.device) -> dict[str, Any]:
    """Run the real pair with tables of different sizes."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = getattr(torch, config["dtype"])
    models = {
        role: AutoModelForCausalLM.from_pretrained(config[role], dtype=dtype).to(device).eval()
        for role in ("target", "drafter")
    }
    tokenizer = AutoTokenizer.from_pretrained(config["target"])
    target = TargetModel(config["target"], device, dtype, model=models["target"])
    drafter = HuggingFaceDrafter(config["drafter"], device, dtype, model=models["drafter"])
    vocab = {"target": target.vocab_size, "drafter": drafter.vocab_size}
    problems: list[str] = []
    if vocab != config["expected_vocab"] or vocab["target"] == vocab["drafter"]:
        problems.append(f"vocabulary sizes {vocab}")
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": text}], add_generation_prompt=True, return_tensors="pt"
        )
        for text in config["prompts"]
    ]
    prompts = [(ids if torch.is_tensor(ids) else ids["input_ids"]).to(device) for ids in prompts]
    rows: list[dict[str, Any]] = []
    answers: dict[int, torch.Tensor] = {}
    n = int(config["new_tokens"])
    for temperature in config["temperatures"]:
        if temperature > 0:
            drafter.set_temperature(temperature)
        engine = SpeculativeEngine(
            FlashSpecConfig(
                device=str(device),
                sampling=SamplingConfig(temperature=temperature, seed=int(config["seed"])),
            ),
            [drafter],
            target,
        )
        for index, prompt in enumerate(prompts):
            result = engine.generate(prompt, max_new_tokens=n)
            answer = result.output_ids.to(device)
            row: dict[str, Any] = {
                "temperature": temperature,
                "prompt": index,
                "tokens": int(result.n_tokens_generated),
                "acceptance": float(result.acceptance_rate),
                "max_id": int(answer.max()),
                "problems": engine_problems(engine, target, drafter),
                "text": tokenizer.decode(answer[0]),
            }
            if row["tokens"] != n or not 0 <= int(answer.min()) <= row["max_id"] < vocab["target"]:
                row["problems"].append("wrong length or id out of range")
            if temperature == 0:
                answers[index] = answer
                gaps = logit_gaps(models["target"], prompt, answer)
                row["max_logit_gap"] = float(gaps.max())
                row["not_argmax"] = int((gaps > 0).sum())
                if row["max_logit_gap"] > config["max_logit_gap"]:
                    row["problems"].append("a greedy token is not the target's argmax")
            rows.append(row)
    control = [
        float(logit_gaps(models["target"], prompts[(i + 1) % len(prompts)], answer).max())
        for i, answer in answers.items()
    ]
    if min(control) <= config["max_logit_gap"]:
        problems.append("the control did not exceed the allowed gap")
    sampled = [row["acceptance"] for row in rows if row["temperature"] > 0]
    acceptance = sum(sampled) / len(sampled)
    if acceptance < config["min_acceptance"]:
        problems.append(f"sampled acceptance {acceptance:.3f}")
    problems += [
        f"T={r['temperature']} prompt {r['prompt']}: {p}" for r in rows for p in r["problems"]
    ]
    return {
        "vocab": vocab,
        "rows": rows,
        "control_max_logit_gap": control,
        "sampled_acceptance": acceptance,
        "problems": problems,
    }


def check_families(config: dict[str, Any], device: torch.device) -> dict[str, Any]:
    """Compare greedy output of tiny models with the target decoding alone, in float32."""
    from tests.unit.test_model_families import _FAMILIES, _model

    llama_shape = {
        "hidden_size": 24,
        "intermediate_size": 40,
        "num_hidden_layers": 1,
        "num_attention_heads": 3,
        "num_key_value_heads": 1,
    }
    n = int(config["family_new_tokens"])
    prompt = torch.randint(1, 96, (1, 20), generator=torch.Generator().manual_seed(3)).to(device)
    rows: list[dict[str, Any]] = []
    for family in config["families"]:
        for role in ("target", "drafter"):
            other = _model(*_FAMILIES[family], seed=0).to(device)
            llama = _model("LlamaConfig", llama_shape, seed=1).to(device)
            big, small = (other, llama) if role == "target" else (llama, other)
            ids = prompt
            with torch.no_grad():
                for _ in range(n):
                    logits = big(ids, use_cache=False).logits[:, -1]
                    ids = torch.cat([ids, logits.argmax(-1, keepdim=True)], 1)
            expected = ids[:, prompt.shape[1] :]
            target = TargetModel("target", device, torch.float32, model=big)
            drafter = HuggingFaceDrafter("drafter", device, torch.float32, model=small)
            engine = SpeculativeEngine(
                FlashSpecConfig(device=str(device), sampling=SamplingConfig(temperature=0.0)),
                [drafter],
                target,
            )
            matches = []
            for _ in range(2):
                out = engine.generate(prompt, max_new_tokens=n).output_ids.to(device)
                matches.append(int((out == expected).sum()))
            rows.append(
                {
                    "family": family,
                    "role": role,
                    "matching_tokens": matches,
                    "distinct_tokens": len(set(expected[0].tolist())),
                    "notes": engine_problems(engine, target, drafter),
                }
            )
    problems = [
        f"{r['family']} as {r['role']}: {r['matching_tokens']} of {n} tokens match"
        for r in rows
        if r["matching_tokens"] != [n, n]
    ]
    # The Llama and Qwen2 pair must use the compiled path; the others may fall back.
    problems += [
        f"qwen2 as {r['role']}: {note}"
        for r in rows
        if r["family"] == "qwen2"
        for note in r["notes"]
    ]
    return {"rows": rows, "problems": problems}


def main(argv: list[str] | None = None) -> int:
    """Run every part and write the result, also when a part raises."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--parts", default="families,pair")
    args = parser.parse_args(argv)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    device = torch.device(args.device)
    import transformers

    result: dict[str, Any] = {
        "config": config,
        "flashspec": __version__,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "parts": {},
    }
    checks = {"families": check_families, "pair": check_pair}
    for name in args.parts.split(","):
        started = time.monotonic()
        try:
            part = checks[name](config, device)
        except Exception as exc:  # noqa: BLE001 - recorded as a failure
            part = {"problems": [f"{type(exc).__name__}: {exc}"[:2000]]}
        part["seconds"] = time.monotonic() - started
        result["parts"][name] = part
        print(name, "problems:", part["problems"], flush=True)
    result["passed"] = set(result["parts"]) == set(checks) and not any(
        part["problems"] for part in result["parts"].values()
    )
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("passed:", result["passed"])
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
