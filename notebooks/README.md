# FlashSpec Notebooks

This checkout ships `01_quickstart.py`, `01_quickstart.ipynb`,
`02_bandit_analysis.ipynb`, `03_kernel_profiling.ipynb`, and
`04_gpu_measurement.ipynb`. `01_quickstart.py` is the CPU toy. The
notebooks are the longer walkthroughs. To generate text with the engine,
start from the Quickstart in the top-level README instead.

The two tools that work without the engine need no notebook: the advisor
(`python -m flashspec.advisor`, [docs/advisor.md](../docs/advisor.md))
and the conformance kit (`python -m flashspec.conformance`,
[docs/conformance.md](../docs/conformance.md)).

`04_gpu_measurement.ipynb` is the notebook that was run on a free Colab
T4. The `n_samples=8` JSON and the bar chart are in
`benchmarks/results/`. An H100 is not required. The probe cell refuses a
GPU that does not meet its compute-capability and memory checks. The
optional ASM cell installs `flashspec-asm-kernel` >= 0.1.2 and builds
flashspec-asm from source when that wheel does not select the kernel. A rerun
still downloads `flashspec_bring_back.zip`. Copy new JSON into
`benchmarks/results/`. Colab Drive is not this repo.
The PyPI project `flashspec` at 0.1.2 was yanked. Do not install it.
`flashspec-asm-kernel` 0.1.2 is a different package.

`05_vllm_stale_padding.ipynb` runs `scripts/vllm_stale_padding.py` on a free
Colab T4: does leftover data in padded rows crash vLLM 0.35.0? It writes the
script and `benchmarks/configs/vllm_stale_padding_2.yaml` into the runtime
unchanged and downloads the results as a zip. The stored results are in
`benchmarks/results/vllm_stale_padding/`.

`06_vllm_graph_check.ipynb`, `07_vllm_graph_repeat.ipynb` and
`08_vllm_draft_temperature.ipynb` run `scripts/conformance_vllm.py` on a free
Colab T4 with `benchmarks/configs/conformance_vllm_3.yaml`,
`conformance_vllm_3a.yaml` and `conformance_vllm_4.yaml`.
Each pins the commit it runs. The stored results are in
`benchmarks/results/conformance_vllm/`.

`notebooks/colab_triton_tests.py` runs the Triton GPU parity tests and
writes `colab_triton_tests.log`. Download that log. CI does not run
those tests.

The Colab badges below point at `main`. The matching notebooks are in
this checkout: `01_quickstart.ipynb`, `02_bandit_analysis.ipynb`,
`03_kernel_profiling.ipynb`, and `04_gpu_measurement.ipynb`.

Easily launch and explore FlashSpec notebooks in Google Colab:

| Notebook | Launch Badge | Description |
|----------|--------------|-------------|
| Quickstart | <a href="https://colab.research.google.com/github/Mattral/FlashSpec/blob/main/notebooks/01_quickstart.ipynb"><img alt="Quickstart" src="https://img.shields.io/badge/Open%20Quickstart-Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white"></a> | Toy walkthrough of the building blocks (draft-length bandit, rejection sampling, trackers); no model |
| Bandit Analysis | <a href="https://colab.research.google.com/github/Mattral/FlashSpec/blob/main/notebooks/02_bandit_analysis.ipynb"><img alt="Bandit Analysis" src="https://img.shields.io/badge/Open%20Bandit%20Analysis-Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white"></a> | Regret simulation of the draft-length bandits (UCB1, Thompson, oracle); not contextual |
| Kernel Profiling | <a href="https://colab.research.google.com/github/Mattral/FlashSpec/blob/main/notebooks/03_kernel_profiling.ipynb"><img alt="Kernel Profiling" src="https://img.shields.io/badge/Open%20Kernel%20Profiling-Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white"></a> | Triton verification kernel timings; the reference column was timed on the host CPU |
| GPU measurement | <a href="https://colab.research.google.com/github/Mattral/FlashSpec/blob/main/notebooks/04_gpu_measurement.ipynb"><img alt="GPU measurement" src="https://img.shields.io/badge/Open%20GPU%20Measurement-Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white"></a> | The measurement protocol behind the stored T4 results; pinned to the measured commit |

---
