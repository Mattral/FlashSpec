"""Deliberate mistakes for the must-fail controls of the vLLM conformance runs.

vLLM adds the class named in ``worker_extension_cls`` to its worker, and ``LLM.collective_rpc``
calls the method below there. vLLM's own files stay as they are, and engines without the
extension are not affected.
"""

from __future__ import annotations

import inspect
from typing import Any

EXTENSION = "scripts.vllm_mistakes.WrongDraftTemperature"


class WrongDraftTemperature:
    """Draw the drafts at another temperature than the one vLLM verifies them with."""

    model_runner: Any

    def draft_at_wrong_temperature(self, kind: str) -> str:
        """Change the temperature ``propose`` gets; the verification keeps the right one.

        ``target``: each request's own temperature, without ``draft_temperature_scale``.
        ``next_slot``: the draft temperature of the neighbouring request slot. It only shows
        when requests with different temperatures run together.
        """
        runner = self.model_runner
        states = runner.sampler.sampling_states
        if kind not in ("target", "next_slot"):
            raise ValueError(f"unknown mistake: {kind}")
        if states.draft_temperature is states.temperature:
            raise RuntimeError("vLLM has no separate draft temperature: the mistake does nothing")
        original = runner.speculator.propose
        signature = inspect.signature(original)

        def propose(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
            bound = signature.bind(*args, **kwargs)
            bound.arguments["temperature"] = (
                states.temperature.gpu if kind == "target" else states.draft_temperature.gpu.roll(1)
            )
            return original(*bound.args, **bound.kwargs)

        runner.speculator.propose = propose
        return kind
