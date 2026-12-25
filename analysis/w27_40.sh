#!/bin/bash
set -eu
cd ~/scRegNet
source ~/venv312/bin/activate
export W27_ADA=1 W27_FRACS=f40 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for m in 0 1; do
    pids=()
    for s in 0 1 2; do
        W27_MOTIF=$m python -u analysis/w27.py "$1" "$s" &
        pids+=($!)
    done
    for pid in "${pids[@]}"; do wait "$pid"; done
done
