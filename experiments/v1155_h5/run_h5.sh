#!/usr/bin/env bash
set -euo pipefail

# One-command launcher for V11.5.5 HDF5-aligned full baseline validation + frame-by-frame plotting.
# Example (Stage-A 200-episode audit):
#   RADAR_DATA=/mnt/disk1/wangzihan/ghost_v11/data/v1131_if \
#   OUT_DIR=/mnt/disk1/wangzihan/ghost_v11/runs/v1155_audit200 \
#   STAGE=audit200 bash experiments/v1155_h5/run_h5.sh
#
# Example (Full 33,000-episode dataset):
#   RADAR_DATA=/mnt/disk1/wangzihan/ghost_v11/data/v1131_if \
#   OUT_DIR=/mnt/disk1/wangzihan/ghost_v11/runs/v1155_full \
#   STAGE=full bash experiments/v1155_h5/run_h5.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PY:-python3}"
RADAR_DATA="${RADAR_DATA:?Please set RADAR_DATA to the v1131_if dataset root}"
OUT_DIR="${OUT_DIR:?Please set OUT_DIR to an output directory outside RADAR_DATA}"
STAGE="${STAGE:-audit200}"
DEVICE="${DEVICE:-cpu}"
SEED="${SEED:-54}"

export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

if [[ "$STAGE" == "audit200" ]]; then
  "$PY" "$SCRIPT_DIR/run_h5_validation.py" \
    --data "$RADAR_DATA" \
    --out "$OUT_DIR" \
    --splits test,ood \
    --max-train 200 --max-val 120 --max-test 100 --max-ood 100 \
    --device "$DEVICE" --seed "$SEED" \
    --plot
elif [[ "$STAGE" == "full" ]]; then
  "$PY" "$SCRIPT_DIR/run_h5_validation.py" \
    --data "$RADAR_DATA" \
    --out "$OUT_DIR" \
    --splits test,ood \
    --device "$DEVICE" --seed "$SEED" \
    --plot
else
  echo "Unknown STAGE='$STAGE' (expected 'audit200' or 'full')" >&2
  exit 1
fi
