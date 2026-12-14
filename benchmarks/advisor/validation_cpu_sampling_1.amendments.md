# Amendments to validation_cpu_sampling_1.yaml

The config is unchanged after the run started. Deviations are recorded here before any action
they lead to.

## Amendment 1 (2026-12-14, before any re-run)

**What happened.** `pythia-1b+70m` ran from 02:20 to 09:42 (commit 3e83cd8). Windows entered
Modern Standby at 01:22:40 (Kernel-Power event 506, reason "Idle Timeout", five minutes after
the display turned off) and stayed there until 07:22:08 (event 507, keyboard input). From about
03:00 the run slowed sharply: CPU temperature fell from about 74 °C to 39–48 °C, and nine of the
advisor's 80 calibration runs (#62–#70) took 867–1390 s, against 6.8–9.4 s from the advisor's own
forward-cost model for the same runs (median measured/model ratio over all 80 runs: 1.63). The
fitted per-round overhead became 14.8 s (0.11 s in the Qwen3.5 tuning run), and every predicted
speedup came out near 0.02x against 0.74–0.89x measured. The heat guard did not pause the run:
it watches temperature and AC power, and neither crossed its limits.

**Classification.** Disturbed by the machine's power state, as the config's run plan provides
for. The result is reported as recorded (R1 fail, R2 pass, R3 pass) and labelled disturbed; it
says nothing about the prediction model's accuracy on these prompts.

**Action.** `pythia-1b+70m` is run again, with the same config and the same commit (3e83cd8),
with the display kept on so that Modern Standby cannot start. Both runs are reported. After every
run, the Kernel-Power 506/507 events in its time window are checked; a run that overlaps Modern
Standby is labelled disturbed. No code, rule, prompt or pair changes.

**Noise study.** The local sampling noise study that set the tolerances ran from 23:54 to 02:17.
Its `pythia-1b+70m` half (23:54–00:33) was before Modern Standby; it gave the largest deviation
(SD 3.8% for 16 prompts), which alone set the R2 tolerance. Its `qwen3.5-2b+0.8b` half was partly
in Modern Standby after 01:22; its per-seed times did not slow, but the power state changed
during it, so those values are labelled disturbed. They set no rule.

**Found, fixed after this validation.** The advisor accepted calibration runs that disagreed
140-fold and printed a prediction without warning. A check for inconsistent calibration timings
is planned after the validation, so the validated code stays the same for every pair.
