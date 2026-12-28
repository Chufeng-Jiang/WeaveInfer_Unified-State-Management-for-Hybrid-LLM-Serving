#!/usr/bin/env bash
# Run from the FlexEngine root. Use isolated, version-pinned source trees.
set -euo pipefail
py="${PYTHON:-.venv/bin/python}"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}" HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
out="${1:-results/rtx5090-42}"
old="${BASELINE_41:-results/baselines/5070862/src}"
if [[ -e "$out" ]]; then
    echo "Choose a new output directory: $out" >&2
    exit 1
fi
# A GPU may appear in nvidia-smi even when the driver refuses new contexts.
nvidia-smi --query-gpu=name,driver_version,memory.used,utilization.gpu --format=csv
"$py" - <<'PY'
import torch
if torch.cuda.device_count() != 1 or "RTX 5090" not in torch.cuda.get_device_name(0):
    raise SystemExit("Select exactly one RTX 5090 for this experiment")
assert torch.ones(1, device="cuda").item() == 1
print("CUDA context and device transfer OK", flush=True)
PY
if [[ ! -e "$old" ]]; then
    mkdir -p "$old"
    git archive 507086280f8f5c66e699439247098bbf03ea5e25 src | tar xf - --strip-components=1 -C "$old"
fi
PYTHONPATH="$old" "$py" -c 'import flexengine; assert flexengine.__version__ == "4.1.0"'
PYTHONPATH=src "$py" -c 'import flexengine; assert flexengine.__version__ == "4.2.0"'
mkdir -p "$out"
find "$old/flexengine" src/flexengine -type f -name '*.py' -print0 | sort -z | xargs -0 sha256sum > "$out/source.sha256"
# The ablation harness substitutes operations in the frozen 4.1 path only.
PYTHONPATH="$old" "$py" -u scripts/probe_precision42.py --model Qwen/Qwen3.5-4B > "$out/numerics41.log" 2>&1
PYTHONPATH=src FLEX_RUN_SCHEDULER_TESTS=1 "$py" -m pytest -qs --tb=short \
    tests/gpu/test_packed41.py tests/gpu/test_graph42.py tests/gpu/test_ragged41.py \
    tests/gpu/test_decode34.py::test_qwen_graph_buckets_padding_reorder_and_shared_page_guards \
    tests/unit/test_grouped42.py > "$out/numerics42.log" 2>&1
for model in 4B 9B; do
    versions=(41 42)
    if [[ "$model" == 9B ]]; then versions=(42 41); fi
    # Reverse the launch order in a second pair. Keep both measurements
    # and the device telemetry separate so clock drift is visible.
    for suffix in "" "-reverse"; do
        order=("${versions[@]}")
        if [[ -n "$suffix" ]]; then order=("${versions[1]}" "${versions[0]}"); fi
        for v in "${order[@]}"; do
            source_dir=src
            if [[ "$v" == 41 ]]; then source_dir="$old"; fi
            base="$out/decode$suffix-$model-$v"
            echo "Decode Qwen3.5-$model v$v$suffix"
            (
                nvidia-smi --query-gpu=timestamp,temperature.gpu,power.draw,clocks.sm,memory.used,utilization.gpu \
                    --format=csv,nounits -lms 500 > "$base-monitor.csv" &
                monitor=$!
                trap 'kill "$monitor" 2>/dev/null || true; wait "$monitor" || true' EXIT
                PYTHONPATH="$source_dir" "$py" -u scripts/bench_decode42.py --model "Qwen/Qwen3.5-$model" \
                    --output "$out/decode$suffix/$model-$v.json" > "$base.log" 2>&1
            )
        done
    done
    for v in "${versions[@]}"; do
        source_dir=src
        if [[ "$v" == 41 ]]; then source_dir="$old"; fi
        echo "Saturation Qwen3.5-$model v$v"
        PYTHONPATH="$source_dir" "$py" -u scripts/bench_capacity42.py --model "Qwen/Qwen3.5-$model" \
            --output "$out/cap$v/$model" --hub "$HF_HOME/hub" --requests 1000 --rounds 3 \
            --rates 128 16 20 24 28 32 36 --probe-requests 160 --probes-once > "$out/cap-$model-$v.log" 2>&1
    done
    for suffix in "" "-reverse"; do
        PYTHONPATH=src "$py" scripts/compare_capacity42.py \
            --baseline "$out/cap41/$model" --candidate "$out/cap42/$model" \
            --decode-baseline "$out/decode$suffix/$model-41.json" \
            --decode-candidate "$out/decode$suffix/$model-42.json" \
            --output "$out/comparison$suffix/$model"
    done
done
sha256sum --quiet -c "$out/source.sha256"
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
