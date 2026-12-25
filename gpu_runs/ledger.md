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
| 20 | 2026-12-22 | conformance-sglang a10g-smoke | ap-FL18tBURDizjzWooobuJwS | A10G | NVIDIA A10 | 6797098 | 50.2 | 0.03403256 | failed at engine start: FlashInfer attention has no float32 kernels | not a scored run; pip image |
| 21 | 2026-12-22 | conformance-sglang a10g-smoke | ap-cVZYz1Drft7GCq7FozBWgB | A10G | none | 69acd10 | 0.0 | 0.00024312 | stopped by hand during the image build (wrong package index address); no container ran, no run record | commit later amended to a31ad90 |
| 22 | 2026-12-22 | conformance-sglang a10g-smoke | ap-fgW7SBtQW9RV3kV9CMrLLU | A10G | NVIDIA A10 | a31ad90 | 49.4 | 0.03299520 | failed at engine start: SGLang's rmsnorm kernel has no float32 version | the check uses float16 from here on |
| 23 | 2026-12-22 | conformance-sglang a10g-smoke | ap-AYkVMaFBbZjTpnSU9z3Zgi | A10G | NVIDIA A10 | bab9b7a | 47.8 | 0.04564258 | failed at engine start: the pip image has no full CUDA toolkit for kernel builds | preempted once and restarted by Modal |
| 24 | 2026-12-22 | image-probe | ap-AXvWTl0z3ldZ3FsppAWilA | none (CPU) | none | none | not recorded | 0.00154734 | ok (located nvcc in the pip image) | scratch script, no run record |
| 25 | 2026-12-22 | image-probe | ap-sTCry26BQFy9QQBvYJwCWs | none (CPU) | none | none | not recorded | 0.00112730 | failed: FlashInfer needs a target GPU architecture when no GPU is present | scratch script, no run record |
| 26 | 2026-12-22 | image-probe | ap-Ss2HWJJ0CvXfyvecNMGoH2 | none (CPU) | none | none | not recorded | 0.00547845 | failed: the pip image compiles kernels but cannot link them | scratch script, no run record |
| 27 | 2026-12-22 | image-probe | ap-KP7aWOimzX0ked3l9taCJF | none (CPU) | none | none | not recorded | 0.01299195 | ok (SGLang's official image compiles and links the kernels) | scratch script, no run record |
| 28 | 2026-12-22 | conformance-sglang a10g-smoke | ap-vdnmIHuc3I7mG5kQoCRmQG | A10G | NVIDIA A10 | 8af6729 | 414.4 | 0.17063207 | ok (34 cases at n=1000, not frozen) | official image from here on |
| 29 | 2026-12-22 | conformance-sglang a10g-main | ap-OLFHWwszwZQb7zmcuFPFSi | A10G | NVIDIA A10 | 8af6729 | 1298.6 | 0.52392631 | stopped at case 17 of 101: SGLang refuses min_p with speculation; no verdict | config conformance_sglang_1.yaml, replaced by 1b |
| 30 | 2026-12-22 | conformance-sglang a10g-smoke | ap-dFsOYxb6rHFJO2010UqOhf | A10G | NVIDIA A10 | 50887e4 | 370.8 | 0.15311556 | ok (all 86 cases ran at n=300, not frozen; too few samples for the must-fail controls) | config conformance_sglang_1b.yaml |
| 31 | 2026-12-22 | conformance-sglang a10g-main | ap-DoRqbQR3ZQhW2GvJvlWbTL | A10G | NVIDIA A10 | 50887e4 | 8372.8 | 3.34321936 | ok (frozen run: 86 cases at n=50000, decision KNOWN_BUG_REPRODUCTION) | config conformance_sglang_1b.yaml |
| 32 | 2026-12-22 | conformance-sglang a10g-1c-smoke | ap-MOTzqme2vVqL26pz9AtdgC | A10G | none | 70886c5 | 0.0 | 0.00002304 | failed in the image build: the check on the patched line was wrong; no container ran, no run record | now pinned by file hash |
| 33 | 2026-12-22 | conformance-sglang a10g-1c-smoke | ap-lHesIEgtUw8xKvticFRVKd | A10G | NVIDIA A10 | 011082a | 232.9 | 0.09813003 | ok (all 17 cases ran at n=300, not frozen; too few samples for the must-fail control) | config conformance_sglang_1c.yaml |
| 34 | 2026-12-22 | docs-example | ap-y6aOF7hngXRlEhbakoYelb | A10G | NVIDIA A10 | none | not recorded | 0.05930874 | ok (the SGLang example of docs/conformance.md, run as written at the time: pass) | scratch script, no run record; the example now loads its reference from disk |
| 35 | 2026-12-22 | conformance-sglang a10g-1c | ap-kMoP4shl9LjLH40U2A8dcX | A10G | NVIDIA A10 | 011082a | 1409.3 | 1.48064743 | ok (frozen follow-up: 17 cases at n=50000, decision NO_DEVIATION_DETECTED) | Modal preempted and restarted it three times; the duration is the last attempt's, the bill covers all |
| 36 | 2026-12-23 | conformance-vllm a10g-2-smoke | ap-a9quECfoHxMM9xzoG9tK0v | A10G | NVIDIA A10 | bb079e8 | 426.3 | 0.18337920 | ok (all 47 cases ran at n=1000, not frozen) | first version of config conformance_vllm_2.yaml; voided by its own acceptance floor, later corrected |
| 37 | 2026-12-23 | conformance-vllm a10g-2-smoke-2 | ap-Kwi9Dxx8z8cA7cGmg4KVuJ | A10G | NVIDIA A10 | 551bafa | 223.1 | 0.08351641 | ok (16 cases at n=1000, not frozen) | config conformance_vllm_2.yaml, seeds 2900 up |
| 38 | 2026-12-23 | conformance-vllm a10g-2 | ap-2ry0Lu10ndl6zC0jFXgJOW | A10G | NVIDIA A10 | 551bafa | 1409.3 | 0.51489366 | ok (frozen: 55 cases at n=50000, decision NO_DEVIATION_DETECTED) | config conformance_vllm_2.yaml |
| 39 | 2026-12-23 | conformance-vllm a10g-3-smoke | ap-jw6hjEsalaiaqnuCPlXZVJ | A10G | NVIDIA A10 | 1ca0fa2 | not recorded | 0.19765029 | failed (vLLM's engine process crashed in the first case; stopped by hand after about 9 minutes) | config conformance_vllm_3.yaml, first version, seeds 3400 up |
| 40 | 2026-12-24 | engine-gpu-check | ap-15O61BwzKE4N33yFh72kpQ | A10G | NVIDIA A10 | 2354d6d | 574.4 | 0.21265175 | ok (check passed) | config engine_gpu_check_1.yaml, before the 0.6.0 release |

Total settled: $11.78720472 (USD, 40 runs; days 2026-12-05 and 2026-12-21 to 2026-12-24 from the files of those dates in `gpu_runs/billing/`, each the unedited `modal billing report --start <day> --end <day after> --json --show-resources` output). Rows 7-10 (T4 pilot runs for conformance_vllm_1) predate the vLLM Modal app and have no file in `gpu_runs/runs/`; their durations are the containers' own `container_seconds`. Runs 16 and 17 ran no container; Modal billed a small amount for each.
