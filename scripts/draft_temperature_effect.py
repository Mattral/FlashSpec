"""Predictions for a draft temperature check: the effect of a mistake, and the accepted drafts.

    python scripts/draft_temperature_effect.py benchmarks/configs/conformance_vllm_4.yaml

Standard verification accepts a draft x with probability min(1, p(x) / q(x)) and otherwise draws
from max(p - q, 0), normalized. The output follows the target p only if q is the distribution x was
drawn from. This prints the binned total variation between the output and p when it is not.

Every token after the first is at a draft position, whatever was accepted before it, because
the drafts cover all remaining tokens. So one rule gives the distribution of each of them.

A draft temperature that is wrong for both steps leaves the output right and changes only how
many drafts are accepted. ``simulate`` predicts those counts, for standard and for block
verification (arXiv 2403.10444), by sampling whole requests round by round.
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
    accept = torch.where(assumed > 0, (p / assumed).clamp(max=1), (p > 0).double())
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


class Scores:
    """A model's logits after the prompt and a batch of continuations of one length."""

    def __init__(self, model: Any, prompt: list[int], processors: Any = None) -> None:  # noqa: ANN401
        self.model, self.prompt, self.processors = model, prompt, processors

    def __call__(self, new: torch.Tensor) -> torch.Tensor:
        """Return one row of logits per row of ``new``; equal rows are computed once."""
        ids = torch.cat([torch.tensor([self.prompt]).expand(len(new), -1), new], 1)
        rows, index = torch.unique(ids, dim=0, return_inverse=True)
        out = []
        with torch.no_grad():
            for part in rows.split(4096):
                scores = self.model(part).logits[:, -1].float()
                out.append(scores if self.processors is None else self.processors(part, scores))
        return torch.cat(out).double()[index]


def _draw(probs: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    return torch.multinomial(probs, 1, generator=generator).squeeze(-1)


def verify_round(
    p: torch.Tensor,
    q: torch.Tensor,
    drafts: torch.Tensor,
    block: bool,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return how many of each row's ``k`` drafts are accepted, and the token drawn after them.

    ``p`` has ``k + 1`` target distributions per row, ``q`` the ``k`` draft distributions the
    verification assumes.
    """
    n, k = drafts.shape
    at = torch.arange(n)
    u = torch.rand(n, k, dtype=torch.double, generator=generator)
    weight = torch.ones(n, k + 1, dtype=torch.double)  # block: probability left for the prefix
    accepted = torch.zeros(n, dtype=torch.long)
    alive = torch.ones(n, dtype=torch.bool)
    for i in range(k):
        ratio = p[at, i, drafts[:, i]] / q[at, i, drafts[:, i]].clamp(min=1e-300)
        if block:
            weight[:, i + 1] = (weight[:, i] * ratio).clamp(max=1)
            left = weight[:, i + 1]
            if i + 1 < k:
                more = (left[:, None] * p[:, i + 1] - q[:, i + 1]).clamp(min=0).sum(-1)
                total = more + 1 - left
                chance = torch.where(total > 0, more / total.clamp(min=1e-300), left)
            else:
                chance = left
            accepted = torch.where(u[:, i] <= chance, i + 1, accepted)
        else:
            alive &= u[:, i] < ratio
            accepted += alive
    ahead = torch.cat([q, torch.zeros_like(q[:, :1])], 1)[at, accepted]
    target = p[at, accepted]
    rest = (weight[at, accepted][:, None] * target - ahead).clamp(min=0)
    rest = torch.where(rest.sum(-1, keepdim=True) > 1e-300, rest, target)
    return accepted, _draw(rest, generator)


def simulate(
    target: Scores,
    draft: Scores,
    new_tokens: int,
    draw_at: float,
    verify_at: float,
    *,
    block: bool,
    n: int,
    k: int = 3,
    seed: int = 0,
) -> tuple[torch.Tensor, list[float]]:
    """Sample ``n`` requests; return their tokens and the accepted drafts per request and position.

    A temperature of 0 draws the draft model's most likely token, as a one-hot distribution.
    """
    generator = torch.Generator().manual_seed(seed)

    def draft_law(logits: torch.Tensor, temperature: float) -> torch.Tensor:
        if temperature == 0:
            return torch.nn.functional.one_hot(logits.argmax(-1), logits.shape[-1]).double()
        return (logits / temperature).softmax(-1)

    out = torch.zeros(n, new_tokens, dtype=torch.long)
    out[:, 0] = _draw(target(out[:, :0]).softmax(-1), generator)
    length = torch.ones(n, dtype=torch.long)
    counts = torch.zeros(k)
    for size in range(1, new_tokens):
        rows = torch.nonzero(length == size).squeeze(-1)  # every request with ``size`` tokens
        if not len(rows):
            continue
        tokens = out[rows, :size]
        p, q = [], []
        for _ in range(k):
            p.append(target(tokens).softmax(-1))
            logits = draft(tokens)
            q.append(draft_law(logits, verify_at))
            tokens = torch.cat([tokens, _draw(draft_law(logits, draw_at), generator)[:, None]], 1)
        p.append(target(tokens).softmax(-1))
        accepted, last = verify_round(
            torch.stack(p, 1), torch.stack(q, 1), tokens[:, size:], block, generator
        )
        counts += torch.stack([(accepted > i).sum() for i in range(k)])
        full = torch.cat([tokens, last[:, None]], 1)
        full[torch.arange(len(rows)), size + accepted] = last
        kept = min(new_tokens, full.shape[1])
        out[rows, :kept] = full[:, :kept]
        length[rows] = (size + accepted + 1).clamp(max=new_tokens)
    return out, (counts / n).tolist()


def predict(config: dict[str, Any], pair: str, method: str, setting: str, n: int) -> list[float]:
    """Return a case's accepted drafts per sample at each position, with those of its companions.

    For a must-fail control that draws at the target's temperature, return the binned total
    variation of its output instead.
    """
    oracle, prompt = config["oracle"], list(config["prompt"])
    plan = config["methods"][method]
    k, new_tokens = config["engine"]["num_speculative_tokens"], config["new_tokens"]
    models = build_oracle_pair(
        OracleSpec(
            hidden_size=oracle["hidden_size"],
            intermediate_size=oracle["intermediate_size"],
            seed=oracle["seed"],
            draft_noise=oracle["pairs"][pair]["draft_noise"],
        )
    )
    target, draft = (model.float().eval() for model in models)
    scale = plan["spec"].get("draft_temperature_scale", 1.0)
    block = plan["spec"].get("rejection_sample_method") == "block"

    def run(settings: SamplingSettings, draw_at_target: bool) -> tuple[torch.Tensor, list[float]]:
        t = settings.temperature
        scaled = max(scale * t, MIN_DRAFT_TEMPERATURE) if scale else 0.0
        scores = Scores(target, prompt, logits_processors(settings, len(prompt)))
        drawn = t if draw_at_target else scaled
        return simulate(
            scores, Scores(draft, prompt), new_tokens, drawn, scaled, block=block, n=n, k=k
        )

    settings = SamplingSettings(**config["settings"][setting])
    samples, counts = run(settings, plan.get("mistake") == "target")
    if plan["family"] == "must_fail":
        exact = exact_continuations(target, torch.tensor(prompt), new_tokens, settings)
        rows, times = torch.unique(samples, dim=0, return_counts=True)
        law = {tuple(x): c / n for x, c in zip(rows.tolist(), times.tolist(), strict=True)}
        return [binned_tv(law, make_binning(exact, config["statistics"]["n_per_case"]))]
    for other in plan.get("companions", []):
        if other["temperature"] == 0:
            added = greedy_accepts(target, draft, prompt, new_tokens, k)
        else:
            _, added = run(SamplingSettings(**other), False)
        counts = [a + b / len(plan["companions"]) for a, b in zip(counts, added, strict=True)]
    return counts


def greedy_accepts(
    target: Any,  # noqa: ANN401
    draft: Any,  # noqa: ANN401
    prompt: list[int],
    new_tokens: int,
    k: int,
) -> list[float]:
    """Return the accepted drafts per position of one request at temperature 0."""

    def best(model: Any, ids: list[int]) -> int:  # noqa: ANN401
        with torch.no_grad():
            return int(model(torch.tensor([ids])).logits[0, -1].argmax())

    ids, counts = [*prompt, best(target, prompt)], [0.0] * k
    while len(ids) - len(prompt) < new_tokens:
        drafts: list[int] = []
        for _ in range(k):
            drafts.append(best(draft, ids + drafts))
        for i, token in enumerate(drafts):
            if token != best(target, ids):
                break
            counts[i] += 1
            ids.append(token)
        ids.append(best(target, ids))
    return counts


def main() -> None:
    """Print the effect of a mistake, then the predicted counts of every planned case."""
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("--n", type=int, default=200_000, help="simulated requests per case")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    for pair in config["oracle"]["pairs"]:
        for setting in config["settings"]:
            for scale, row in effects(config, pair, setting, [0.5, 2.0, 0.001]).items():
                print(f"{pair} {setting} x{scale}: {row}", flush=True)
    for name, plan in config["methods"].items():
        tested = plan["family"] == "test" or plan.get("mistake") == "target"
        if plan["spec"] is None or not tested:
            continue
        for setting in plan.get("settings", config["settings"]):
            row = predict(config, plan["pairs"][0], name, setting, args.n)
            print(f"{name} {setting}: {[round(x, 3) for x in row]}", flush=True)


if __name__ == "__main__":
    main()
