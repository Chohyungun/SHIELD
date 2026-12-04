#!/usr/bin/env bash
# Run from a clone after installing the detection and FL extras.
set -euo pipefail

if [[ $# -ne 1 || -z "$1" ]]; then
  echo "Usage: bash scripts/detector-demo.sh NEW_OUTPUT_DIRECTORY" >&2
  exit 2
fi
output=$(mkdir -p "$(dirname -- "$1")" && cd "$(dirname -- "$1")" && pwd -P)/$(basename -- "$1")
cd "$(dirname -- "$0")/.."
python_bin=${SHIELD_PYTHON:-"$PWD/.venv/bin/python"}
if [[ ! -x "$python_bin" ]]; then
  echo 'Install the environment with: uv sync --locked --extra detection --extra fl' >&2
  exit 2
fi
mkdir "$output"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 YOLO_CONFIG_DIR="$output/yolo-config"

"$python_bin" -m data.prepare fixture --out "$output/data"
data="$output/data/training"
work="$output/models"
configs=(--config configs/train/base.yaml --config configs/train/e02_v1.yaml
         --config configs/train/e02_terminal_smoke.yaml)
runs=()
for silo in s1 s2 s3; do
  "$python_bin" -m training.run "${configs[@]}" --set arm=local --set "local_silo=$silo" \
    --data "$data" --work "$work" --run-id "local-$silo"
  runs+=(--run-id "local-$silo")
done
"$python_bin" -m training.run "${configs[@]}" --data "$data" --work "$work" --run-id pooled
"$python_bin" -m fl.simulate "${configs[@]}" --set arm=fedavg \
  --data "$data" --work "$work" --run-id fedavg
"$python_bin" -m training.detector_val --data "$data" --work "$work" \
  "${runs[@]}" --run-id pooled --run-id fedavg --out "$output/val-comparison.json"
echo "$output/val-comparison.json"
