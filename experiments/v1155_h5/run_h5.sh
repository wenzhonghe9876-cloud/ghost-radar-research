#!/usr/bin/env bash
set -euo pipefail

# One-command launcher (with built-in tmux support) for V11.5.5 HDF5-aligned full baseline validation.
#
# Supported STAGE values:
#   audit_data : E1 read-only dataset integrity audit (--audit-only)
#   audit200   : Stage-A stratified 200-train / 120-val / 100-test / 100-ood (200-frame) validation + plots
#   full       : Stage-B full 33,000-episode x 200-frame dataset validation + plots
#   multiseed  : Run STAGE_BASE (audit200 or full) across SEEDS (default "54 55 56") + aggregate mean+/-std
#
# Built-in tmux launch (recommended for remote servers so SSH disconnects never kill jobs):
#   USE_TMUX=1 TMUX_SESSION=v1155_full \
#   RADAR_DATA=/mnt/disk1/wangzihan/ghost_v11/data/v1131_if \
#   OUT_DIR=/mnt/disk1/wangzihan/ghost_v11/runs/v1155_full \
#   STAGE=full WORKERS=16 DEVICE=cuda:0 \
#   bash experiments/v1155_h5/run_h5.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PY:-python3}"
RADAR_DATA="${RADAR_DATA:?Please set RADAR_DATA to the v1131_if dataset root}"
OUT_DIR="${OUT_DIR:?Please set OUT_DIR to an output directory outside RADAR_DATA}"
STAGE="${STAGE:-audit200}"
STAGE_BASE="${STAGE_BASE:-full}"
DEVICE="${DEVICE:-cpu}"
WORKERS="${WORKERS:-8}"
SEED="${SEED:-54}"
SEEDS="${SEEDS:-54 55 56}"
SPLITS="${SPLITS:-test,ood}"
CKPT_DIR="${CKPT_DIR:-}"
USE_TMUX="${USE_TMUX:-0}"
TMUX_SESSION="${TMUX_SESSION:-v1155_${STAGE}}"

# Optional self-launch inside a detached tmux session with full tee logging
if [[ "$USE_TMUX" == "1" ]]; then
  if ! command -v tmux >/dev/null 2>&1; then
    echo "ERROR: USE_TMUX=1 requested, but 'tmux' is not installed on this machine." >&2
    exit 1
  fi
  if tmux has-session -t "$TMUX_SESSION" 2>/dev/null; then
    echo "ERROR: tmux session '$TMUX_SESSION' already exists. Attach with: tmux attach -t $TMUX_SESSION" >&2
    exit 1
  fi
  mkdir -p "$OUT_DIR"
  LOG_FILE="$OUT_DIR/tmux_${STAGE}.log"
  CMD=(
    env
    "USE_TMUX=0"
    "PY=$PY"
    "RADAR_DATA=$RADAR_DATA"
    "OUT_DIR=$OUT_DIR"
    "STAGE=$STAGE"
    "STAGE_BASE=$STAGE_BASE"
    "DEVICE=$DEVICE"
    "WORKERS=$WORKERS"
    "SEED=$SEED"
    "SEEDS=$SEEDS"
    "SPLITS=$SPLITS"
    "CKPT_DIR=$CKPT_DIR"
    bash "$SCRIPT_DIR/run_h5.sh"
  )
  # Quote safely for tmux shell execution and tee stdout/stderr to LOG_FILE
  printf -v QUOTED_CMD '%q ' "${CMD[@]}"
  tmux new-session -d -s "$TMUX_SESSION" \
    "bash -lc '${QUOTED_CMD} 2>&1 | tee -a $(printf '%q' "$LOG_FILE"); echo \"[DONE exit=\$?] \$(date)\" | tee -a $(printf '%q' "$LOG_FILE"); exec bash'"
  echo "Started tmux session: $TMUX_SESSION"
  echo "Log file:             $LOG_FILE"
  echo "Attach:               tmux attach -t $TMUX_SESSION"
  echo "Tail log:             tail -f $LOG_FILE"
  exit 0
fi

export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$OUT_DIR"

EXTRA_ARGS=()
if [[ -n "$CKPT_DIR" ]]; then
  EXTRA_ARGS+=(--ckpt-dir "$CKPT_DIR")
fi

run_single() {
  local stg="$1"
  local out="$2"
  local sd="$3"
  if [[ "$stg" == "audit_data" ]]; then
    "$PY" "$SCRIPT_DIR/run_h5_validation.py" \
      --data "$RADAR_DATA" \
      --out "$out" \
      --audit-only \
      --audit-sample "${AUDIT_SAMPLE:-300}" \
      --seed "$sd"
  elif [[ "$stg" == "audit200" ]]; then
    "$PY" "$SCRIPT_DIR/run_h5_validation.py" \
      --data "$RADAR_DATA" \
      --out "$out" \
      --splits "$SPLITS" \
      --max-train 200 --max-val 120 --max-test 100 --max-ood 100 \
      --workers "$WORKERS" --device "$DEVICE" --seed "$sd" \
      "${EXTRA_ARGS[@]}" \
      --plot
  elif [[ "$stg" == "full" ]]; then
    "$PY" "$SCRIPT_DIR/run_h5_validation.py" \
      --data "$RADAR_DATA" \
      --out "$out" \
      --splits "$SPLITS" \
      --workers "$WORKERS" --device "$DEVICE" --seed "$sd" \
      "${EXTRA_ARGS[@]}" \
      --plot
  else
    echo "Unknown STAGE='$stg' (expected: audit_data | audit200 | full | multiseed)" >&2
    exit 1
  fi
}

if [[ "$STAGE" == "multiseed" ]]; then
  SEED_DIRS=()
  for s in $SEEDS; do
    SD_OUT="$OUT_DIR/seed_${s}"
    echo "=== Running multiseed ($STAGE_BASE) seed=$s -> $SD_OUT ==="
    run_single "$STAGE_BASE" "$SD_OUT" "$s"
    SEED_DIRS+=("$SD_OUT")
  done
  "$PY" "$SCRIPT_DIR/aggregate_seeds.py" \
    --dirs "${SEED_DIRS[@]}" \
    --out "$OUT_DIR/multiseed_summary" \
    --splits "$SPLITS"
else
  run_single "$STAGE" "$OUT_DIR" "$SEED"
fi
