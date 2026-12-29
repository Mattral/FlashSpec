#!/bin/bash
# Runs benchmarks/configs/conformance_live_1.yaml on a fresh Colab T4. Results go to /content/out.
set -o pipefail; cd /content; mkdir -p out; say() { echo "$(date -u +%H:%M:%S) $*"; }
FLASHSPEC="flashspec @ git+https://github.com/Mattral/FlashSpec@2e8b828"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | tee out/gpu.txt
pip install -q uv
setup() {  # each engine gets an environment of its own; they pin different versions of torch
    uv venv -q --seed --python 3.12 "env-$1" && uv pip install -q --python "env-$1/bin/python" "$2" \
        && "env-$1/bin/python" -m pip install -q --force-reinstall --no-deps "$FLASHSPEC"
    say "setup $1 exit $?"; uv pip freeze --python "env-$1/bin/python" > "out/packages-$1.txt"
}
setup vllm vllm==0.36.0 > out/setup-vllm.log 2>&1 & setup sglang sglang==1.0.1 > out/setup-sglang.log 2>&1 & wait
tail -n 3 out/setup-*.log
arm() {  # name, environment, time limit in seconds, arguments
    local name=$1 env=$2 limit=$3; shift 3; say "arm $name"
    PATH="/content/env-$env/bin:$PATH" timeout "$limit" python -m flashspec.conformance run "$@" \
        --out "out/$name.json" > "out/$name.log" 2>&1
    say "arm $name exit $?"; grep -aE "verdict|pass|fail|invalid|error:" "out/$name.log" | cut -c1-160 | tail -n 30
}
arm vllm vllm 2400 --suite vllm --engine-arg enforce_eager=true
arm sglang sglang 3600 --suite sglang
arm vllm-graphs vllm 1200 --suite vllm --samples 4000
say "ALL DONE"
