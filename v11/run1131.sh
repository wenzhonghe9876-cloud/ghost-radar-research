#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
WORK=${WORK:?export WORK before running}
PY=${PY:-python}
stage=${1:-check}
mode=${MODE:-if}
case "$stage" in check|30|300|1000|full) ;; *) echo 'expected check, 30, 300, 1000 or full'; exit 2;; esac
case "$mode" in rd|if) ;; *) exit 2;; esac
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
mkdir -p "$WORK/logs" "$WORK/data"
run="$WORK/data/v1131_new_${mode}"
args=(--device "${DEVICE:-cuda:0}" --mode "$mode" --reserve-gib "${RESERVE_GIB:-500}" --chunk "${CHUNK:-8}")
"$PY" -u v11/full1131.py --stage check --out "${run}_check" "${args[@]}"
if [[ "$stage" != check ]]; then
    "$PY" -u v11/full1131.py --stage "$stage" --out "$run" "${args[@]}"
fi
