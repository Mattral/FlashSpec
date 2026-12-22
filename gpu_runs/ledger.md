# Modal cost ledger

One row per `modal run` (one Modal app ID each), including runs that failed or
never started. **Billed** is the settled amount for that app ID as Modal's billing
report shows it, copied once the UTC day of the run has closed (the report covers
complete intervals only):

```bash
modal billing report --start <run date> --end <day after> --json --show-resources
```

Save that output unedited as `gpu_runs/billing/<run date>.json`, then sum the
`cost` of the rows whose `object_id` is the app ID (a test checks every cell and
the total against the stored files). No estimate goes in this table; until a day has settled, its Billed cell says `pending`. Duration is
`container_seconds` from the run record in `gpu_runs/runs/` (the container's own
clock, from function start to return); the bill also covers container start-up.

Credits: about $19, expiring 2026-12-30 (from the user, not from the billing page).

| # | date (UTC) | label | Modal app ID | GPU requested | GPU seen | commit | duration (s) | billed (USD, settled) | outcome | notes |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 2026-12-05 | t4-smoke | ap-Moll1vbQ4YFxuOhKe3KV3y | T4 | Tesla T4 | 75ef4bd | 32.1 | 0.01259161 | ok (all smoke checks passed) | first image build in this app; no benchmark |
| 2 | 2026-12-05 | t4-smoke | ap-MqqGVgjyj1HI0TuLBgWpUS | T4 | Tesla T4 | ed20144 | 31.1 | 0.00810281 | ok (all smoke checks passed) | second smoke after the CPU-identity fix (#62); no benchmark |
| 3 | 2026-12-05 | t4-control-1 | ap-WQRt0JamMaFXJ4B4o3SwYf | T4 | Tesla T4 | ed20144 | 1613.2 | 0.34360192 | ok (exit 0, ingested, Rule A valid) | GCP ap-southeast |
| 4 | 2026-12-05 | t4-control-2 | ap-GjvfIXziR0GTtJ5yIl2Oy7 | T4 | Tesla T4 | ed20144 | 1322.3 | 0.28059403 | ok (exit 0, ingested, Rule A valid) | AWS us-west |
| 5 | 2026-12-05 | a100 | ap-52HQfSysESfMzk3lKA4ZcO | A100-40GB | NVIDIA A100-SXM4-40GB | ed20144 | 921.1 | 0.61802668 | ok (exit 0, ingested, Rule A valid) | OCI us-east |
| 6 | 2026-12-05 | h100 | ap-0BikYKTLhsqUDi7JHgzjdM | H100! | NVIDIA H100 80GB HBM3 | ed20144 | 744.9 | 0.93771983 | ok (exit 0, ingested, Rule A valid) | cloud not reported, eu-south |
| 7 | 2026-12-21 | vllm-pilot-smoke | ap-eVNS1nO3m9yWOVH4XU2UdC | T4 | Tesla T4 | 13d869b | 86.0 | 0.02919924 | error (every case: CUDA initialization error in forked vLLM workers) | pilot for conformance_vllm_1; fixed by spawning workers |
| 8 | 2026-12-21 | vllm-pilot-smoke | ap-Vu0QOm6WebeYwVc5iCW8a2 | T4 | Tesla T4 | 13d869b | 688.1 | 0.16720385 | error (every case: GPU warm-up asks for 20 logprobs, vocabulary is 16) | fixed with max_logprobs=0 |
| 9 | 2026-12-21 | vllm-pilot-smoke | ap-PgKqEGopZRu1OPSfPxXeaR | T4 | Tesla T4 | 13d869b | 392.1 | 0.09583335 | ok (all 28 cases ran, n=50) | |
| 10 | 2026-12-21 | vllm-pilot | ap-kJ4aniHpdNxSgUBgMBabpN | T4 | Tesla T4 | 13d869b | 525.2 | 0.12716515 | ok (all 98 cases ran, n=2000) | sizing input for conformance_vllm_1; not a scored run |
| 11 | 2026-12-21 | conformance-vllm a10g-smoke | ap-0Mgu5Zh504l5LJpHJmHOJ4 | A10G | NVIDIA A10 | 098d71c | 473.0 | 0.18694429 | ok (16 cases at n=50000, not frozen) | run record gpu_runs/runs/20261221T134726Z_conformance-vllm-a10g-smoke.json |
| 12 | 2026-12-21 | conformance-vllm a10g-smoke-2 | ap-4Fc6iuId6IpOhv8p6FhL9e | A10G | NVIDIA A10 | c2aaa10 | 309.1 | 0.12187315 | ok (10 cases at n=50000, not frozen) | run record gpu_runs/runs/20261221T141256Z_conformance-vllm-a10g-smoke-2.json |
| 13 | 2026-12-21 | conformance-vllm a10g-pilot-full | ap-b03PB9ZyfsFbgc9BuU6A27 | A10G | NVIDIA A10 | 5437204 | 398.5 | 0.14991174 | ok (all 108 cases at n=2000, not frozen) | run record gpu_runs/runs/ (a10g-pilot-full) |
| 14 | 2026-12-21 | conformance-vllm a10g-main | ap-OD8Sc7OKvjeoT1cQkUKtGy | A10G | NVIDIA A10 | 5437204 | 2530.9 | 0.92230470 | ok (frozen run: 108 cases at n=50000, decision NO_DEVIATION_DETECTED, audited) | run record gpu_runs/runs/ (a10g-main) |
| 15 | 2026-12-21 | conformance-vllm a10g-1a | ap-mQulFjHCajDwNwhL1XTgvm | A10G | NVIDIA A10 | f5f7029 | 663.5 | 0.24473777 | ok (frozen follow-up: 6 cases at n=200000, decision NO_DEVIATION_DETECTED) | config conformance_vllm_1a.yaml |
| 16 | 2026-12-21 | conformance-vllm a10g-1b-smoke | ap-52zNC5yZETCXHO8IEM3ugV | A10G | none | 51fd643 | 0.0 | 0.00112907 | failed before any container started: Modal could not determine the Python version of the official vLLM image (Python 3.14); no run record | conformance_vllm_1b.yaml, replaced by the pip image plus FlashInfer kernels |
| 17 | 2026-12-21 | conformance-vllm a10g-1b-smoke | ap-kMPj45DTm7xaX12QbLIxJ0 | A10G | none | 40f8d77 | 0.0 | 0.00141695 | failed in the image build: "vllm download-kernels" needs a GPU to start; no container ran, no run record | image now runs FlashInfer's installer with --sm 86 |
| 18 | 2026-12-21 | conformance-vllm a10g-1b-smoke | ap-Y341pXo6z36BW3yH15PiYn | A10G | NVIDIA A10 | c08f852 | 57.5 | 0.02711846 | ok (4 cases at n=2000, not frozen; plain unseeded drew 8000 of 8000 tokens with the fused sampler) | run record gpu_runs/runs/ (a10g-1b-smoke) |
| 19 | 2026-12-21 | conformance-vllm a10g-1b | ap-9YYLgWYHlpNrPJwmHmBXp7 | A10G | NVIDIA A10 | bdc7d5d | 973.6 | 0.35657777 | ok (frozen follow-up: 40 cases at n=50000, decision NO_DEVIATION_DETECTED; unseeded plain tests drew every token with FlashInfer's fused sampler) | config conformance_vllm_1b.yaml (frozen at c08f852) |

Total settled: $4.63205237 (USD, 19 runs; days 2026-12-05 and 2026-12-21 from `gpu_runs/billing/2026-12-05.json` and `gpu_runs/billing/2026-12-21.json`, each the unedited `modal billing report --start <day> --end <day after> --json --show-resources` output). Rows 7-10 (T4 pilot runs for conformance_vllm_1) predate the vLLM Modal app and have no file in `gpu_runs/runs/`; their durations are the containers' own `container_seconds`. Runs 16 and 17 ran no container; Modal billed a small amount for each.
