"""Exact effect of verifying drafts at another temperature than they were drawn with.

    python scripts/draft_temperature_effect.py benchmarks/configs/conformance_vllm_4.yaml

Standard verification accepts a draft x with probability min(1, p(x) / q(x)) and otherwise draws
from max(p - q, 0), normalized. The output follows the target p only if q is the distribution x was
drawn from. This prints the binned total variation between the output and p when it is not.

Every token after the first is at a draft position, whatever was accepted before it, because
the drafts cover all remaining tokens. So one rule gives the distribution of each of them.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
import yaml

from flashspec.conformance import (
    OracleSpec,
    SamplingSettings,
    build_oracle_pair,
    exact_continuations,
)
from flashspec.conformance.reference import Continuation, logits_processors
from flashspec.conformance.stats import Binning, make_binning

MIN_DRAFT_TEMPERATURE = 0.01  # vLLM's floor for a positive draft temperature

Logits = Callable[[tuple[Continuation, ...]], tuple[torch.Tensor, torch.Tensor]]


def verified(
    p: torch.Tensor, drawn: torch.Tensor, assumed: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the output distribution and the acceptance rate, row by row."""
    accept = torch.where(assumed > 0, (p / assumed).clamp(max=1), torch.ones_like(p))
    kept = drawn * accept
    rest = (p - assumed).clamp(min=0)
    total = rest.sum(-1, keepdim=True)
    rest = torch.where(total > 1e-12, rest / total.clamp(min=1e-300), p)
    rate = kept.sum(-1, keepdim=True)
    return kept + (1 - rate) * rest, rate.squeeze(-1)


def output_law(
    logits: Logits, new_tokens: int, draw_at: float, verify_at: float
) -> tuple[dict[Continuation, float], list[float]]:
    """Return every continuation's probability and the acceptance rate at each draft position."""
    law: dict[Continuation, float] = {(): 1.0}
    rates = []
    for position in range(new_tokens):
        prefixes = tuple(law)
        p, draft = logits(prefixes)
        out = p
        if position > 0:
            q_drawn, q_assumed = (draft / draw_at).softmax(-1), (draft / verify_at).softmax(-1)
            out, rate = verified(p, q_drawn, q_assumed)
            rates.append(sum(law[x] * float(r) for x, r in zip(prefixes, rate, strict=True)))
        law = {
            (*x, token): law[x] * float(prob)
            for x, row in zip(prefixes, out, strict=True)
            for token, prob in enumerate(row)
            if prob > 0
        }
    return law, rates


def binned_tv(law: dict[Continuation, float], binning: Binning) -> float:
    """Total variation over the bins of the test."""
    mass = [law.get(c, 0.0) for c in binning.own]
    if binning.has_other:
        mass.append(1 - sum(mass))
    return 0.5 * sum(abs(a - b) for a, b in zip(mass, binning.probs, strict=True))


def effects(
    config: dict[str, Any], pair: str, setting: str, scales: list[float]
) -> dict[float, dict[str, Any]]:
    """Return, per scale, the first round's acceptance rates and the effect of both mistakes."""
    oracle, prompt = config["oracle"], list(config["prompt"])
    spec = OracleSpec(
        hidden_size=oracle["hidden_size"],
        intermediate_size=oracle["intermediate_size"],
        seed=oracle["seed"],
        draft_noise=oracle["pairs"][pair]["draft_noise"],
    )
    target, draft = (model.float().eval() for model in build_oracle_pair(spec))
    settings = SamplingSettings(**config["settings"][setting])
    processors = logits_processors(settings, len(prompt))
    cache: dict[tuple[Continuation, ...], tuple[torch.Tensor, torch.Tensor]] = {}

    def logits(prefixes: tuple[Continuation, ...]) -> tuple[torch.Tensor, torch.Tensor]:
        if prefixes not in cache:
            batch = torch.tensor([[*prompt, *x] for x in prefixes])
            with torch.no_grad():
                scores = processors(batch, target(batch).logits[:, -1].float())  # type: ignore[arg-type]
                cache[prefixes] = (scores.double().softmax(-1), draft(batch).logits[:, -1].double())
        return cache[prefixes]

    k, n = config["new_tokens"], config["statistics"]["n_per_case"]
    exact = exact_continuations(target, torch.tensor(prompt), k, settings)
    binning = make_binning(exact, n)
    out = {}
    for scale in scales:
        t = settings.temperature
        scaled = max(scale * t, MIN_DRAFT_TEMPERATURE)
        right, rates = output_law(logits, k, scaled, scaled)
        if binned_tv(right, binning) > 1e-9:
            raise RuntimeError("the right temperature does not give the target's distribution")
        out[scale] = {
            "accept": [round(r, 4) for r in rates],
            "target": round(binned_tv(output_law(logits, k, t, scaled)[0], binning), 4),
            "reverse": round(binned_tv(output_law(logits, k, scaled, t)[0], binning), 4),
        }
    return out


def main() -> None:
    """Print the effect for every pair, setting and scale of a config."""
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    config = yaml.safe_load(parser.parse_args().config.read_text())
    for pair in config["oracle"]["pairs"]:
        for setting in config["settings"]:
            for scale, row in effects(config, pair, setting, [0.5, 2.0, 0.001]).items():
                print(f"{pair} {setting} x{scale}: {row}", flush=True)


if __name__ == "__main__":
    main()
