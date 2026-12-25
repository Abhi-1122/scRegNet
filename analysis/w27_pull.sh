#!/bin/bash
set -eu
while true; do
  rsync -a --include='w27m_*.json' --exclude='*' ada:scRegNet/analysis/out/pair/ analysis/out/pair/
  python3.12 analysis/w27m_log.py
  n=$(find analysis/out/pair -name 'w27m_*.json'|wc -l)
  echo "$n / 48"
  if [ "$n" = 48 ]; then break; fi
  ssh ada 'squeue -u $USER -h -o %j' | grep -q '^w27m' || break
  sleep 45
done
