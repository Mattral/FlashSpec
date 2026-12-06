"""Replay assisted generation over a greedy trace, without running it.

Along the target's greedy output ``y``, everything assisted generation does
is determined by two things the draft model says at each position: whether
its argmax equals ``y_t`` and how confident it is. This module walks the
same loop ``transformers`` runs (draft, verify, accept, adjust the draft
length) over those recorded values and returns the size of every
iteration. It does no model work, so it can be checked exhaustively.

The loop follows ``transformers`` 5.x (``_assisted_decoding`` and
``AssistedCandidateGenerator``):

* the draft length is ``min(num_assistant_tokens, max_len - cur_len - 1)``;
* with a confidence threshold, the draft stops after the first token whose
  own probability is below it (that token is still proposed);
* the target verifies the proposals and one more position in one forward,
  accepts the matching prefix and adds its own token;
* the ``"heuristic"`` schedule adds 2 to the draft length after a fully
  accepted draft and subtracts 1 (down to 1) otherwise.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

__all__ = ["GreedyTrace", "Iteration", "Policy", "replay"]

Schedule = Literal["constant", "heuristic"]


@dataclass(frozen=True)
class Policy:
    """How the draft length is chosen; mirrors the ``generate`` arguments.

    Attributes
    ----------
    num_assistant_tokens : int
        Draft length at the start (``num_assistant_tokens``).
    schedule : {"constant", "heuristic"}
        ``num_assistant_tokens_schedule``.
    confidence_threshold : float or None
        ``assistant_confidence_threshold``; ``None`` or 0 turns it off. A
        static threshold only: ``transformers`` adapts it when scikit-learn
        is installed, which this replay does not model.
    """

    num_assistant_tokens: int
    schedule: Schedule = "constant"
    confidence_threshold: float | None = None

    def __post_init__(self) -> None:
        if self.num_assistant_tokens < 1:
            raise ValueError("num_assistant_tokens must be at least 1")
        if self.schedule not in ("constant", "heuristic"):
            raise ValueError(f"unknown schedule {self.schedule!r}")

    def label(self) -> str:
        """Short description, e.g. ``"g=4"`` or ``"g=20, conf=0.4"``."""
        parts = [f"g={self.num_assistant_tokens}"]
        if self.schedule != "constant":
            parts.append(self.schedule)
        if self.confidence_threshold:
            parts.append(f"conf={self.confidence_threshold:g}")
        return ", ".join(parts)


@dataclass(frozen=True)
class GreedyTrace:
    """What the draft says along the target's greedy output.

    Attributes
    ----------
    matches : Sequence[bool]
        ``matches[t]``: the draft's argmax at output position ``t``, given
        the target's tokens before it, equals the target's token.
    confidence : Sequence[float]
        The draft's probability of its own argmax at position ``t``.
    max_new_tokens : int
        The ``max_new_tokens`` of the run; drafts never reach past it.
    ended_at_eos : bool
        The target's output ends with EOS (then a draft that matches up to
        the end stops at that EOS too).
    after_mismatch : Callable[[int, int], Sequence[float]] or None
        ``after_mismatch(u, n)``: confidences of the next tokens, at most
        ``n``, that the draft proposes after its wrong token at position
        ``u``. Fewer when the draft stops at EOS (none when the wrong token
        is EOS). ``None`` assumes the draft never stops at EOS there; a
        confidence threshold then cannot be replayed.
    draft_stops_at_eos : bool
        False when the run has no EOS token: without a confidence threshold
        the draft then always proposes the full draft length, and
        ``after_mismatch`` is not consulted.
    """

    matches: Sequence[bool]
    confidence: Sequence[float]
    max_new_tokens: int
    ended_at_eos: bool = False
    after_mismatch: Callable[[int, int], Sequence[float]] | None = None
    draft_stops_at_eos: bool = True

    def __post_init__(self) -> None:
        if len(self.matches) != len(self.confidence):
            raise ValueError("matches and confidence must have the same length")
        if not 0 < len(self.matches) <= self.max_new_tokens:
            raise ValueError("the trace must hold between 1 and max_new_tokens positions")


@dataclass(frozen=True)
class Iteration:
    """One draft-and-verify round.

    Attributes
    ----------
    start : int
        Output position the round starts at.
    drafted : int
        Tokens the draft proposed (draft forwards in the round).
    accepted : int
        Proposals the target accepted.
    emitted : int
        Tokens the round adds to the output: ``accepted + 1``, or fewer
        when the output ends inside the round.
    """

    start: int
    drafted: int
    accepted: int
    emitted: int

    @property
    def verified(self) -> int:
        """Tokens in the target's forward: the proposals plus one."""
        return self.drafted + 1


def _run_length(matches: Sequence[bool], start: int) -> int:
    n = 0
    while start + n < len(matches) and matches[start + n]:
        n += 1
    return n


def _stop_at(confidences: Sequence[float], threshold: float) -> int | None:
    """Index of the first confidence below the threshold, if any."""
    for j, value in enumerate(confidences):
        if value < threshold:
            return j
    return None


def _drafted(trace: GreedyTrace, start: int, limit: int, run: int, threshold: float) -> int:
    """Tokens the draft proposes in a round that starts at ``start``."""
    remaining = len(trace.matches) - start
    if run == remaining:
        # The draft agrees with everything left. Without EOS, limit < remaining;
        # with EOS, the draft proposes that EOS last and stops.
        along = min(limit, run)
        stop = _stop_at(trace.confidence[start : start + along], threshold)
        return along if stop is None else stop + 1
    along = min(limit, run + 1)  # the agreeing run, then the wrong token
    stop = _stop_at(trace.confidence[start : start + along], threshold)
    if stop is not None:
        return stop + 1
    if limit <= run + 1:
        return limit
    if threshold <= 0 and not trace.draft_stops_at_eos:
        return limit
    if trace.after_mismatch is None:
        if threshold > 0:
            raise ValueError("a confidence threshold needs after_mismatch confidences")
        return limit
    tail = trace.after_mismatch(start + run, limit - run - 1)
    stop = _stop_at(tail, threshold)
    return run + 1 + (len(tail) if stop is None else stop + 1)


def replay(trace: GreedyTrace, policy: Policy) -> list[Iteration]:
    """Return the rounds assisted generation runs on this trace.

    Parameters
    ----------
    trace : GreedyTrace
        Matches and confidences along the target's greedy output.
    policy : Policy
        Draft-length settings.

    Returns
    -------
    list[Iteration]
        One entry per target forward, in order; the first one runs over
        the prompt and the first draft together. Their ``emitted`` counts
        add up to the output length.
    """
    length = len(trace.matches)
    threshold = policy.confidence_threshold or 0.0
    gamma = policy.num_assistant_tokens
    rounds: list[Iteration] = []
    position = 0
    while position < length:
        limit = min(gamma, trace.max_new_tokens - position - 1)
        run = _run_length(trace.matches, position)
        drafted = _drafted(trace, position, limit, run, threshold) if limit > 0 else 0
        accepted = min(run, drafted)
        emitted = min(accepted + 1, length - position)
        rounds.append(Iteration(position, drafted, accepted, emitted))
        position += emitted
        if policy.schedule == "heuristic":
            gamma = gamma + 2 if accepted == drafted else max(1, gamma - 1)
    return rounds
