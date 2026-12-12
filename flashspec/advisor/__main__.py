"""Command line: ``python -m flashspec.advisor``.

Example::

    python -m flashspec.advisor --target Qwen/Qwen2.5-1.5B-Instruct
        --draft Qwen/Qwen2.5-0.5B-Instruct --prompts prompts.jsonl --chat
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from flashspec.advisor.advise import Advice, Prediction, advise, replay_verified
from flashspec.advisor.sampling import Sampling

DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}


def read_prompts(path: Path) -> list[str]:
    """Read prompts from a file.

    * ``.jsonl``: one JSON object per line with a ``"prompt"`` field (a
      prompt may span several lines inside the string);
    * ``.json``: a list of strings, or ``{"prompts": [{"text": ...}, ...]}``
      (the layout of FlashSpec's prompt sets);
    * ``.txt``: one prompt per line, so a prompt cannot contain a newline.
    """
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl":
        prompts = []
        for number, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict) or "prompt" not in row:
                raise ValueError(f'{path}:{number}: expected an object with a "prompt" field')
            prompts.append(str(row["prompt"]))
        return prompts
    if path.suffix == ".json":
        data = json.loads(text)
        rows = data["prompts"] if isinstance(data, dict) and "prompts" in data else data
        if not isinstance(rows, list):
            raise ValueError(f'{path}: expected a list of prompts or {{"prompts": [...]}}')
        return [str(r["text"]) if isinstance(r, dict) else str(r) for r in rows]
    if path.suffix == ".txt":
        return [line for line in text.splitlines() if line.strip()]
    raise ValueError(
        f"{path}: unknown prompt file type {path.suffix!r}; use .jsonl, .json or .txt "
        "(.txt holds one prompt per line, so multi-line prompts need .jsonl or .json)"
    )


def _load(args: argparse.Namespace) -> tuple[Any, Any, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = DTYPES[args.dtype]
    tokenizer = AutoTokenizer.from_pretrained(args.target)
    models = []
    for name in (args.target, args.draft):
        model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(args.device)
        model.train(False)
        models.append(model)
    return tokenizer, models[0], models[1]


def _encode(tokenizer: Any, prompt: str, chat: bool) -> torch.Tensor:  # noqa: ANN401
    if chat:
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], add_generation_prompt=True, return_tensors="pt"
        )
        ids = ids["input_ids"] if isinstance(ids, dict) or hasattr(ids, "keys") else ids
        return torch.as_tensor(ids).reshape(-1)
    return torch.as_tensor(tokenizer(prompt, return_tensors="pt")["input_ids"]).reshape(-1)


def _sampling(args: argparse.Namespace) -> Sampling | None:
    """Return the sampling settings the arguments ask for, or ``None`` for greedy."""
    given = {
        name: value
        for name in ("temperature", "top_k", "top_p", "min_p")
        if (value := getattr(args, name)) is not None
    }
    if not (args.sample or given):
        return None
    return Sampling(**given)


def render(advice: Advice) -> str:
    """Human-readable summary of an :class:`Advice`."""
    if advice.sampling is None:
        mode = "greedy decoding"
        agreement = f"the draft agrees with the target on {advice.acceptance:.0%} of tokens"
    else:
        settings = ", ".join(f"{k}={v}" for k, v in advice.sampling.items() if v is not None)
        mode = f"sampling ({settings}); predictions are expectations over sampled outputs"
        agreement = f"mean probability that a draft token is accepted: {advice.acceptance:.0%}"
    lines = [
        f"{mode}; plain generation: {advice.plain_seconds:.3g} s for {advice.tokens} tokens "
        f"({advice.prompts} prompts); {agreement}",
        f"timing noise: plain generation varied by +/-{advice.timing_noise:.0%} during this run; "
        f"a policy is recommended only at {advice.threshold:.2f}x or more "
        f"(margin {advice.margin:.2f}x)",
        "",
        f"{'policy':<24}{'predicted speedup':>18}{'target forwards':>17}",
    ]
    for p in advice.predictions:
        lines.append(f"{p.policy:<24}{p.speedup:>17.2f}x{p.rounds:>17}")
    lines.append("")
    chosen: Prediction | None = None
    if advice.recommended is None:
        best = advice.best()
        lines += [
            f"recommendation: do not speculate. The best policy ({best.policy}) is predicted "
            f"at {best.speedup:.2f}x, below the {advice.threshold:.2f}x needed.",
            "    options: a smaller draft model (the draft's cost often decides the outcome), "
            "prompt lookup (generate(prompt_lookup_num_tokens=...), not evaluated here), "
            "or plain generation.",
        ]
    else:
        chosen = next(p for p in advice.predictions if p.policy == advice.recommended)
        lines += [
            f"recommendation: {chosen.policy} ({chosen.speedup:.2f}x predicted). "
            "Set it on the draft model; as generate() arguments these are ignored:",
            f"    draft.generation_config.num_assistant_tokens = {chosen.num_assistant_tokens}",
            f"    draft.generation_config.num_assistant_tokens_schedule = {chosen.schedule!r}",
            "    draft.generation_config.assistant_confidence_threshold = "
            f"{chosen.confidence_threshold or 0.0}",
        ]
    if chosen is not None and chosen.confidence_threshold and advice.adaptive_threshold:
        lines.append(
            "note: scikit-learn is installed, so transformers adapts the confidence threshold "
            "during generation; the prediction assumes it stays fixed."
        )
    for role, fields in advice.checkpoint_overrides.items():
        settings = ", ".join(f"{k}={v!r}" for k, v in fields.items())
        lines.append(
            f"warning: the {role}'s generation_config sets {settings}; generate() applies it "
            "unless the call overrides it. The advisor ran without it (no penalties; greedy, or "
            "the sampling settings given here), so the prediction holds only for calls that "
            "turn it off."
        )
    checkpoint_sampling = {
        k: v
        for k, v in advice.checkpoint_overrides.get("target", {}).items()
        if k in ("temperature", "top_k", "top_p", "min_p")
    }
    if checkpoint_sampling:
        flags = " ".join(f"--{k.replace('_', '-')} {v}" for k, v in checkpoint_sampling.items())
        lines.append(
            "to predict sampling with the target checkpoint's own settings, run again with "
            f"--sample {flags}"
        )
    if advice.sampling is not None and (advice.draft_warp_repeats or 1) > 1:
        lines.append(
            "note: this transformers version applies the sampling warpers "
            f"{advice.draft_warp_repeats} times to the draft model (huggingface/transformers"
            "#52027); the prediction includes this."
        )
    needed = ", ".join(
        f"{k}: {'never' if v is None else f'{v:.0%}'}"
        for k, v in advice.break_even_acceptance.items()
    )
    lines.append(f"break-even acceptance (i.i.d. estimate) {needed}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Entry point for ``python -m flashspec.advisor``."""
    parser = argparse.ArgumentParser(
        prog="python -m flashspec.advisor",
        description="Predict whether assisted generation (greedy) is faster on your prompts.",
    )
    parser.add_argument("--target", required=True, help="target model id or path")
    parser.add_argument("--draft", required=True, help="draft model id or path (same tokenizer)")
    parser.add_argument("--prompts", type=Path, required=True, help=".jsonl or one prompt per line")
    parser.add_argument("--chat", action="store_true", help="apply the chat template")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=sorted(DTYPES), default="float32")
    parser.add_argument("--threads", type=int, default=None, help="torch CPU threads")
    parser.add_argument("--margin", type=float, default=1.05)
    sampling = parser.add_argument_group(
        "sampling", "predict do_sample=True; any of these turns sampling on"
    )
    sampling.add_argument("--sample", action="store_true", help="sample with generate's defaults")
    sampling.add_argument("--temperature", type=float, default=None)
    sampling.add_argument("--top-k", type=int, default=None)
    sampling.add_argument("--top-p", type=float, default=None)
    sampling.add_argument("--min-p", type=float, default=None)
    sampling.add_argument("--paths", type=int, default=2, help="sampled outputs per prompt")
    sampling.add_argument("--draws", type=int, default=8, help="acceptance draws per output")
    parser.add_argument("--out", type=Path, default=None, help="write the full result as JSON")
    args = parser.parse_args(argv)

    if args.threads:
        torch.set_num_threads(args.threads)
    if not replay_verified():
        import transformers

        print(
            f"warning: transformers {transformers.__version__} is not the version family the "
            "advisor's replay is tested against (5.x); its assisted loop may differ, so the "
            "predictions may be off.",
            file=sys.stderr,
        )
    tokenizer, target, draft = _load(args)
    prompts = [_encode(tokenizer, p, args.chat) for p in read_prompts(args.prompts)]
    print(
        f"advisor: {len(prompts)} prompts, {args.max_new_tokens} new tokens each. It traces them, "
        "times plain generation at five points, measures costs and calibrates on assisted "
        "runs: expect many times the time of generating these prompts once.",
        file=sys.stderr,
        flush=True,
    )
    eos = target.generation_config.eos_token_id
    advice = advise(
        target,
        draft,
        prompts,
        args.max_new_tokens,
        eos,
        margin=args.margin,
        sampling=_sampling(args),
        paths=args.paths,
        draws=args.draws,
    )
    print(render(advice))
    if args.out:
        args.out.write_text(json.dumps(asdict(advice), indent=2) + "\n", encoding="utf-8")
        print(f"wrote {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
