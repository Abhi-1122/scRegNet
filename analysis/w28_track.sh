#!/bin/bash
for i in {1..160}; do
    rsync -a --include='*.json' --exclude='*' ada:scRegNet/analysis/out/w28check/ analysis/out/w28check/
    python3.12 analysis/w28_track.py
    if [[ $(find analysis/out/w28check -name '*.json'|wc -l) -eq 620 ]]; then break; fi
    sleep 25
done
