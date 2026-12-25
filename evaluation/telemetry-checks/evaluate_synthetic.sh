#!/usr/bin/env bash
set -euo pipefail
ROOT=${1:?path to ACPDAD repository}
OUT=${2:?empty output directory}
export PYTHONPATH="$ROOT/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$OUT"
python -m acpdad.workflow generate --config "$ROOT/config/simulation.json" --output "$OUT/data" --seed 95150000 --set runs_per_class.train=0 --set runs_per_class.val=0 --set runs_per_class.test=12
python -m acpdad.workflow evaluate --data "$OUT/data" --model "$ROOT/models/selected" --split test --output "$OUT/evaluation"
