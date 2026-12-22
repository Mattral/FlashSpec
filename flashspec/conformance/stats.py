"""Goodness-of-fit statistics for sampled continuations.

The test is a one-sample Pearson chi-square of observed continuation
counts against the exact distribution. Bins are fixed before sampling,
from the exact distribution and the planned sample count alone: every
continuation whose expected count is at least ``min_expected`` gets its
own bin and the rest share one. p-values use the regularised upper
incomplete gamma function from ``torch.special``, so no SciPy is needed.

A sample with exact probability zero (for example a token that top-k
removed) cannot occur under the reference at all; it fails the check
outright and is reported separately.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import torch

__all__ = [
    "Binning",
    "GoodnessOfFit",
    "chi_square_gof",
    "chi_square_sf",
    "detectable_tv",
    "holm",
    "make_binning",
    "null_tv_quantile",
]

Continuation = tuple[int, ...]
OTHER = "other"


def chi_square_sf(statistic: float, df: int) -> float:
    """Upper tail probability of a chi-square distribution."""
    if df <= 0:
        return 1.0
    value = torch.special.gammaincc(
        torch.tensor(df / 2.0, dtype=torch.float64),
        torch.tensor(max(statistic, 0.0) / 2.0, dtype=torch.float64),
    )
    return float(value)


def _noncentral_sf(critical: float, df: int, noncentrality: float) -> float:
    """Upper tail of a noncentral chi-square: a Poisson mixture of central ones."""
    half = noncentrality / 2.0
    terms = int(half + 12.0 * math.sqrt(half + 1.0) + 20.0)
    j = torch.arange(terms, dtype=torch.float64)
    log_weight = j * math.log(half) - half - torch.lgamma(j + 1.0) if half > 0 else None
    weight = torch.exp(log_weight) if log_weight is not None else (j == 0).double()
    tail = torch.special.gammaincc(
        df / 2.0 + j, torch.full_like(j, critical / 2.0, dtype=torch.float64)
    )
    return float((weight * tail).sum())


def _bisect(is_low: Callable[[float], bool], high: float) -> float:
    low = 0.0
    while is_low(high):
        low, high = high, 2.0 * high
    for _ in range(60):
        middle = (low + high) / 2.0
        low, high = (middle, high) if is_low(middle) else (low, middle)
    return high


def detectable_tv(df: int, n: int, alpha: float, power: float = 0.9) -> float | None:
    """Smallest binned TV distance the test rejects with probability ``power``.

    Any deviation with a binned total variation of at least this value has
    noncentrality of at least ``4 * n * TV**2``, whatever its shape. The power
    comes from the large-sample (noncentral chi-square) approximation. With
    hundreds of bins near the minimum expected count, the true power at this
    value is lower for deviations that move mass from rare to common bins.
    Returns None with a single bin, where the test cannot reject and only
    impossible samples are caught.
    """
    if not (0 < alpha < 1 and 0 < power < 1):
        raise ValueError(f"alpha and power must be between 0 and 1, got {alpha} and {power}")
    if df <= 0 or n <= 0:
        return None
    critical = _bisect(lambda x: chi_square_sf(x, df) > alpha, float(df + 10))
    noncentrality = _bisect(lambda x: _noncentral_sf(critical, df, x) < power, 10.0)
    return math.sqrt(noncentrality / n) / 2.0


@dataclass(frozen=True)
class Binning:
    """Bins fixed before sampling.

    Attributes
    ----------
    own : tuple of continuations
        Continuations that get their own bin.
    probs : tuple of float
        Exact probability of each bin; the last entry is the shared bin
        when ``has_other`` is true.
    has_other : bool
        Whether the remaining continuations share one bin.
    """

    own: tuple[Continuation, ...]
    probs: tuple[float, ...]
    has_other: bool

    def bin_of(self, continuation: Continuation) -> int:
        """Return the bin index of a continuation."""
        try:
            return self.own.index(continuation)
        except ValueError:
            return len(self.own)


def make_binning(exact: Mapping[Continuation, float], n: int, min_expected: float = 5.0) -> Binning:
    """Fix the bins for ``n`` samples from the exact distribution."""
    ranked = sorted(exact.items(), key=lambda item: (-item[1], item[0]))
    own = [c for c, p in ranked if p * n >= min_expected]
    rest = sum(p for c, p in ranked if p * n < min_expected)
    if rest * n < min_expected and rest > 0 and own:
        # Too little left for a valid shared bin: fold the smallest own bin in.
        smallest = own.pop()
        rest += exact[smallest]
    probs = [exact[c] for c in own]
    has_other = rest > 0
    if has_other:
        probs.append(rest)
    return Binning(own=tuple(own), probs=tuple(probs), has_other=has_other)


@dataclass
class GoodnessOfFit:
    """Result of comparing sampled continuations with the exact distribution."""

    n: int
    bins: int
    statistic: float
    df: int
    p_value: float
    tv_binned: float
    tv_null_q99: float
    impossible_samples: int
    impossible_examples: list[list[int]] = field(default_factory=list)
    observed: list[int] = field(default_factory=list)
    bin_probs: list[float] = field(default_factory=list)

    @property
    def passed_alone(self) -> bool:
        """True when this single test does not reject at alpha 0.01."""
        return self.impossible_samples == 0 and self.p_value >= 0.01


def null_tv_quantile(
    probs: Sequence[float], n: int, quantile: float = 0.99, draws: int = 200
) -> float:
    """Quantile of the binned TV distance when sampling exactly from ``probs``.

    It shows how large a TV distance plain sampling noise produces at this
    sample count: observed values near it are noise, not evidence. Uses its
    own seeded generator, so it never disturbs the global RNG of the engine
    under test.
    """
    p = torch.tensor(probs, dtype=torch.float64)
    p = p / p.sum()
    generator = torch.Generator().manual_seed(12345)
    draws_idx = torch.multinomial(p.expand(draws, -1), n, replacement=True, generator=generator)
    counts = torch.zeros(draws, p.numel(), dtype=torch.float64)
    counts.scatter_add_(1, draws_idx, torch.ones_like(draws_idx, dtype=torch.float64))
    tv = 0.5 * (counts / n - p).abs().sum(dim=1)
    return float(torch.quantile(tv, quantile))


def chi_square_gof(
    samples: Sequence[Continuation],
    exact: Mapping[Continuation, float],
    binning: Binning,
) -> GoodnessOfFit:
    """Pearson chi-square of sampled continuations against the exact distribution."""
    n = len(samples)
    counts = [0] * len(binning.probs)
    impossible: list[Continuation] = []
    for sample in samples:
        if exact.get(sample, 0.0) <= 0.0:
            impossible.append(sample)
            continue
        counts[binning.bin_of(sample)] += 1
    expected = [p * n for p in binning.probs]
    statistic = sum((c - e) ** 2 / e for c, e in zip(counts, expected, strict=True) if e > 0)
    df = len(binning.probs) - 1
    p_value = 0.0 if impossible else chi_square_sf(statistic, df)
    tv = (
        0.5 * sum(abs(c / n - p) for c, p in zip(counts, binning.probs, strict=True))
        if n
        else math.nan
    )
    tv_null = null_tv_quantile(binning.probs, n) if n else math.nan
    return GoodnessOfFit(
        n=n,
        bins=len(binning.probs),
        statistic=statistic,
        df=df,
        p_value=p_value,
        tv_binned=tv,
        tv_null_q99=tv_null,
        impossible_samples=len(impossible),
        impossible_examples=[list(s) for s in impossible[:5]],
        # Kept so a report can be re-scored (or pooled across runs) without the samples.
        observed=counts,
        bin_probs=list(binning.probs),
    )


def holm(p_values: Sequence[float], alpha: float) -> list[bool]:
    """Holm-Bonferroni: which hypotheses are rejected at family-wise ``alpha``."""
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    rejected = [False] * len(p_values)
    m = len(p_values)
    for rank, i in enumerate(order):
        if p_values[i] <= alpha / (m - rank):
            rejected[i] = True
        else:
            break
    return rejected
