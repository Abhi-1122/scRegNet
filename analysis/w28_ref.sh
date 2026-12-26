#!/bin/bash
set -eu
cd ~/scRegNet
source ~/venv312/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
pids=()
for i in 0 1 2 3 4; do
 python -u analysis/w28_ref.py "$1" "$i" &
 pids+=($!)
done
for pid in "${pids[@]}"; do wait "$pid"; done
