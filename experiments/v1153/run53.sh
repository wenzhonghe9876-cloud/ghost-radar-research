#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python prepare53.py
python cache53.py train val final
python learn50.py
python heads53.py
python suite53.py
python check53.py
python plot53.py
