#!/bin/bash
set -eu
cd ~/scRegNet
source ~/venv312/bin/activate
export W27_FRACS=f40 W27_SUFFIX=_40
for prefix in w27 w27m; do
    W27_PREFIX=$prefix python analysis/w27_report.py > analysis/out/${prefix}_40_report.txt
done
