#!/usr/bin/env bash
# Run from the project root on one CUDA device with the pinned model snapshots.
set -euo pipefail
export WEAVEINFER_RUN_REAL_MODEL_TESTS=1 WEAVEINFER_RUN_QWEN3_TESTS=1 WEAVEINFER_RUN_HYBRID_TESTS=1
export WEAVEINFER_RUN_CROSS_ARCH_TESTS=1 WEAVEINFER_RUN_SCHEDULER_TESTS=1 WEAVEINFER_RUN_COLD_QUALITY=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" TOKENIZERS_PARALLELISM=false
# Child Python processes must import this checkout even without an editable install.
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
py="${PYTHON:-python}"
"$py" -c 'import torch; torch.cuda.init(); print(torch.cuda.get_device_name(0))'
# Pass the complete list explicitly. Some GPU environments filter Triton files
# during recursive pytest discovery.
exec "$py" -m pytest -ra tests/*/test_*.py "$@"
