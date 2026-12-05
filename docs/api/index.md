# API Reference

::: flashspec
    options:
      members:
        - SpeculativeEngine
        - GenerationResult
        - FlashSpecConfig
        - BanditConfig
        - SamplingConfig
        - MetricsConfig
        - register
        - get_drafter
        - list_drafters

## Server flags

`python -m flashspec.serve` takes these flags (`pip install "flashspec[serve]"`).

<!-- BEGIN GENERATED: server-flags (scripts/readme_api.py) -->
Generated from the server's parser by `scripts/readme_api.py`; a test fails when it is stale.

| flag | default | choices |
|---|---|---|
| `--target` | required |  |
| `--drafter` (repeatable) | required |  |
| `--device` | `"cpu"` |  |
| `--host` | `"127.0.0.1"` |  |
| `--port` | `8000` |  |
| `--batch-size` | `1` |  |
| `--max-wait-ms` | `2.0` |  |
| `--max-queue` | `32` |  |
| `--gamma` | `4` |  |
| `--max-new-tokens` | `128` |  |
| `--temperature` | `1.0` |  |
| `--drafter-strategy` | `"auto"` | "auto", "bandit", "composite-g4", "composite-g6-f2" |
| `--strategy` | `"ucb1"` | "ucb1", "thompson" |
| `--dtype` | `"float32"` | "float32", "bfloat16", "float16" |
| `--compile` | `"auto"` | "auto", "on", "off" |
<!-- END GENERATED: server-flags -->
