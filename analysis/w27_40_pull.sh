#!/bin/bash
set -eu
while true; do
    rsync -a --include='w27*_*_f40_*_s?.json' --exclude='*' ada:scRegNet/analysis/out/pair/ analysis/out/pair/
    python3.12 analysis/w27_log.py --f40
    n=$(find analysis/out/pair -name 'w27*_*_f40_*_s?.json' | wc -l)
    echo "$n / 48"
    if [ "$n" = 48 ]; then break; fi
    ssh ada 'squeue -u $USER -h -o %j' | grep -q '^w2740_' || break
    sleep 30
done
