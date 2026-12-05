# GPU runs on Modal

Pre-registered FlashSpec measurements on GPUs other than the Colab T4. Every
number that reaches the README, docs or paper comes from a result JSON in a
bundle these runs return; nothing here is typed by hand.

| file | what it is |
|---|---|
| `modal_app.py` | Modal app: T4 smoke and one labelled measurement per `modal run` |
| `runner.py` | Plain Python: pinned checkout and guard, environment record, bundle build |
| `ledger.md` | Cost ledger: one row per run, settled amounts only |
| `runs/` | One JSON record per run: written as `started` with the app ID and function call ID before waiting, then rewritten with the outcome |

## The runs

Labels, configs and GPUs are fixed in `runner.py` (`RUNS`). The decision rules
are written in the configs before any run, and `scripts/gpu_compare_report.py`
applies them.

| label | config | Modal GPU |
|---|---|---|
| `t4-control-1`, `t4-control-2` | `benchmarks/configs/qwen_modal_t4_control.yaml` | `T4` |
| `a100` | `benchmarks/configs/qwen_modal_a100.yaml` | `A100-40GB` |
| `h100` | `benchmarks/configs/qwen_modal_h100.yaml` | `H100!` |

`A100-40GB` and `H100!` stop Modal from running the job on an 80 GB A100 or an
H200 instead.

## The pinned commit

Runs are pinned to the merge commit of #62, not #61. The configs say "the merge commit of the PR that added this file", which means #61 (`75ef4bd`). The ledger's commit column gives the commit each run used.

The launcher refuses to start unless:

- the commit is on `origin/main`;
- `flashspec/`, `benchmarks/` (except `configs/`, `results/` and `README.md`)
  and `pyproject.toml` are byte-identical to the 0.3.2 release commit `2fc7f84`;
- the local `gpu_runs/` equals that commit's, so the container runs the
  pinned launcher.

The container clones the repository and checks the same guard on its own
copy. The image pins Python 3.13, torch 2.11.0+cu130 and transformers 5.20.2,
the versions the Colab T4 bundles record, and caches the two Qwen models at
build time. Downloading them is CPU work, not GPU time.

## Order

```bash
git switch --detach <merge commit>
```

```bash
modal run --detach gpu_runs/modal_app.py --action smoke --commit <merge commit>
```

```bash
modal run --detach gpu_runs/modal_app.py --action measure --commit <merge commit> --label t4-control-1
```

Always pass `--detach`. With it, the run keeps going if this terminal or its
connection dies.

The smoke runs on a T4 and measures nothing. Each check is recorded as
passed or failed, with its error, and a failure doesn't stop the next check.
It checks that:

- CUDA is visible, and it records the driver version;
- `benchmarks.harness` imports from the pinned clone;
- a tiny function runs under `torch.compile(mode="reduce-overhead")`, which
  needs Inductor, Triton code generation, gcc from `build-essential` and CUDA
  graphs, and matches eager;
- one hand-written Triton kernel launches correctly;
- both models load in fp16 and produce finite logits.

After `t4-control-1`, run `t4-control-2`, `a100` and `h100` the same way. After each run:

```bash
python scripts/ingest_modal_bundle.py benchmarks/results/incoming/flashspec_gpu_bundle_<commit>_<label>.zip
```

```bash
python scripts/gpu_compare_report.py
```

## Recovery when the terminal dies

The container writes each bundle, and the smoke report, to the Modal Volume
`flashspec-gpu-bundles` under `<full commit>/<label>/` before it returns. A
run record still marked `started` means the local side never received the
result. Fetch it from the Volume:

```bash
modal volume ls flashspec-gpu-bundles <full commit>/<label>
```

```bash
modal volume get flashspec-gpu-bundles <full commit>/<label>/<zip name> benchmarks/results/incoming/
```

Then finish the run record by hand from `modal app list` and the zip, and
note in the ledger that it was recovered.

## Where results go

Bundles unpack to `benchmarks/results/gpu_modal/<label>/<commit>/`.
`benchmarks/results/gpu/` and the README's generated T4 tables are left as
they are.

## What `diagnostics/modal_env.json` records

The run label and the host CPU identity. Modal containers run under gVisor,
where `lscpu` reported the model name as "unknown" in the first smoke. So
`cpu_model` comes from `lscpu` when it gives a name, and otherwise from
`/proc/cpuinfo`. Both raw values are kept in `cpu_info`, together with the
vendor, family, model, stepping, microcode, MHz, cache size and the AVX-512
and AMX flags, so the CPU can be identified even when neither source names
it. The record also holds the gcc version, the `nvidia-smi` rows (GPU name,
driver, memory, power limit, max SM clock), torch and CUDA availability, and the
torch, Triton, transformers, flashspec, numpy and pydantic versions. It also
holds the cached model snapshot revisions and these Modal variables:
`MODAL_CLOUD_PROVIDER`, `MODAL_ENVIRONMENT`, `MODAL_IMAGE_ID`, `MODAL_REGION`
and `MODAL_TASK_ID`. No other environment variable is copied, because a
container can hold tokens.
