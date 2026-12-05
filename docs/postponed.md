# Postponed

These items are waiting on a package upload or a GPU. They are not
blockers. CPU work, the test suite, and the single-device server can
move without them.

## Publishing

- Releases go to PyPI through `publish.yml` (trusted publishing, run by
  hand on a `v<version>` tag; see `PUBLISHING.md`). 0.2.0 is on PyPI with a
  provenance attestation for both files, and its GitHub Release is
  published.
- The Zenodo record 10.5281/zenodo.20766119 was still the 2026-06-19
  version when checked on 2026-10-26. The draft for a later deposit is
  `paper/flashspec.tex` (October 2026, software 0.2.0). Updating and
  depositing it stays with the maintainer.
- The PyPI project `flashspec` at 0.1.2 was yanked by the maintainer.
  Do not install `flashspec==0.1.2`. There is no `v0.1.2` tag.
  `flashspec-asm-kernel` 0.1.2 is a different package.

## Packaging

- `flashspec-asm-kernel` 0.1.2 on PyPI is a manylinux x86-64 wheel and
  contains `libflashspec_asm.so`. The `asm` extra requires >= 0.1.2.
  Release 0.1.0 was an sdist with no shared library. This checkout has
  not loaded the 0.1.2 wheel. The recorded files
  `benchmarks/results/residual_linux_gha.json` and
  `benchmarks/results/residual_linux_gha_1b0cda3.json` are source builds.
- `notebooks/04_gpu_measurement.ipynb` still clones flashspec-asm and
  runs `make` when the wheel does not select the kernel.

## Generation measurements

- A longer CPU run than the one HumanEval/23 sample at git `f59b5b4`
  (`n_samples=1`, 16 new tokens, `n_warmup=0`).
- A longer TinyLlama T4 run than the recorded `n_samples=8` pair.
- Two model drafters on a real target. Phase 6 (bundle `3e38251`) measured
  one model drafter (Qwen2.5-0.5B) and prompt lookup as bandit arms; two
  different model drafters have not been measured.
- A larger target with the same drafter (Qwen2.5-3B-Instruct on the T4;
  no config exists yet; watch for NaN/inf in fp16).
- Batch sizes above 1 on a GPU. Only batch 1 has been measured.
- **A contextual bandit, run once.** The Phase 6 bandit had no context, and the best fixed arm changed between consecutive prompts of the mixed workload more often than not. A pre-registered design: the context is the next lookup's match length bucket ({0, 1-2, 3-4, >= 5}), which the step's single device read already carries; with no match the arms are Qwen at gamma 2, 4 and 6, otherwise n-gram and Qwen at gamma 2, 4 and 6; the value per (context, arm) is total emitted tokens / total seconds, not a mean of per-step ratios; UCB1, normalised, verify width 7. Its exit criteria would be fixed before the run (beat `composite-g4` and every fixed arm on the mixed workload in both modes, within 5% of each set's best fixed arm, faster than compiled HuggingFace everywhere, no new greedy mismatches), and a miss would be recorded without tuning or a second attempt. The oracle ceiling estimated from the Phase 6 bundle is small, so near parity with the composite strategy is the expected outcome. It is not implemented.
- Llama-3-8B, or any larger target, is not scheduled, and neither is a
  Llama H100 run (it costs money). 0.2.0 and 0.3.0 were measured on a Colab
  Tesla T4. The 0.3.0 config was also run on Modal (two T4 runs, one A100,
  one H100; README section *Other GPUs on Modal*). Repeat runs on the A100
  and H100 are not scheduled.

This repository has no self-hosted GPU runner, so it has no GPU
workflow. The former GPU Tests and H100 benchmark workflows were removed.
GPU measurements run by hand on a Colab T4 with
`notebooks/04_gpu_measurement.ipynb`, or on Modal with `gpu_runs/`.
