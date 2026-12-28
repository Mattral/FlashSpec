# FlashSpec

**Test whether speculative decoding keeps your model's output distribution, in
vLLM, SGLang, `transformers` or your own code.**

Start with the [conformance kit](conformance.md). The package also has an advisor
and a speculative decoding engine; both get bug fixes, and no new features are
planned for them.

The engine was measured on one model pair, one Tesla T4, batch 1, with compile on; see
[Benchmarks](benchmarks.md) and the README tables. The bandit draft
selector is experimental (measured once over seven arms, in Phase 6, where
it did not beat the best fixed arm), and the Triton and assembly kernels
are experimental and not on the generation critical path.

---

## Navigation

- **[Conformance kit](conformance.md)** — is a speculative decoder lossless? A statistical test for any implementation
- **[Advisor](advisor.md)** — will `transformers` assisted generation be faster for your models, prompts and machine? Works without the engine, on CPU
- **[Install](install.md)** — every install route, platform notes, requirements
- **[Examples](examples.md)** — a CPU example with `load_drafters`, your own drafter, and the server's container image; the README has the quickstart and recipes
- **[Architecture](architecture.md)** — system design, sequence diagram, correctness guarantee
- **[Kernels](kernels.md)** — experimental Triton kernels (not called by the engine): tiling, SRAM analysis, H100 roofline arithmetic (not a profile)
- **[Bandit](bandit.md)** — experimental UCB1/Thompson selector, regret bound, windowed statistics
- **[Benchmarks](benchmarks.md)** — committed results, targets, and how a run is recorded
- **[Development](development.md)** — tests, repository layout, links
- **[Postponed](postponed.md)** — packaging and GPU measurements that are not blockers
- **[API Reference](api/index.md)** — auto-generated from docstrings

## Quick links

- [GitHub repository](https://github.com/Mattral/FlashSpec)
- [Zenodo record (June 2026)](https://doi.org/10.5281/zenodo.20766119)
- Draft preprint: `paper/flashspec.tex` (October 2026). Not deposited and not on arXiv.
- [Benchmark results](benchmarks.md)
- [llms.txt](https://github.com/Mattral/FlashSpec/blob/main/llms.txt) — an index of these docs for AI agents ([llmstxt.org](https://llmstxt.org) format); the built site serves a copy at `/llms.txt`
