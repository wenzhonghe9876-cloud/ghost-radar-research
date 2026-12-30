#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
if [[ ! -s final51early.pkl || ! -s gate53.pt ]]; then bash run53.sh; fi
python data54.py
python tune54.py
python validate54.py
python plot54.py
python stress54.py
python uncertainty54.py
