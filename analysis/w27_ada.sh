#!/bin/bash
set -eu
cd ~/scRegNet
source ~/venv312/bin/activate
export W27_MOTIF=1 W27_ADA=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for s in 0 1 2; do
    python -u analysis/w27.py "$1" "$s" &
done
wait
