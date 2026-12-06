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

Total settled: $2.20063688 (USD, 6 runs; day 2026-12-05 from `gpu_runs/billing/2026-12-05.json`, the unedited `modal billing report --start 2026-12-05 --end 2026-12-06 --json --show-resources` output). No run is pending.
