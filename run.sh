#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8
export SPARK_LOCAL_IP=127.0.0.1
for stage in fetch prepare_experiment run_experiment analyze_results run_ablation run_benchmark matched_prefix_experiment run_warm_benchmark; do
  echo "$stage"
  .venv/bin/python -u "$stage.py" 2>&1 | tee "$stage.log"
done
