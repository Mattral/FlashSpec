# Modal cost ledger

One row per `modal run` (one Modal app ID each), including runs that failed or
never started. **Billed** is the settled amount for that app ID as Modal's billing
report shows it, copied once the UTC day of the run has closed (the report covers
complete intervals only):

```bash
modal billing report --start <run date> --end <day after> --json --show-resources
```

Sum the `cost` of the rows whose `object_id` is the app ID. No estimate goes in
this table; until a day has settled, its Billed cell says `pending`. Duration is
`container_seconds` from the run record in `gpu_runs/runs/` (the container's own
clock, from function start to return); the bill also covers container start-up.

Credits: about $19, expiring 2026-12-30 (from the user, not from the billing page).

| # | date (UTC) | label | Modal app ID | GPU requested | GPU seen | commit | duration (s) | billed (USD, settled) | outcome | notes |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 2026-12-05 | t4-smoke | ap-Moll1vbQ4YFxuOhKe3KV3y | T4 | Tesla T4 | 75ef4bd | 32.1 | pending | ok (all smoke checks passed) | first image build in this app; no benchmark |

Total settled: $0.00 (1 run pending settlement).
