#!/bin/bash
# W24: every 15 min pull new w24 json from ada (json only), append new runs to results.txt, refresh the report.
# Ends when neither machine has w24 work left.
cd "$(dirname "$0")/.."
while true; do
  rsync -a --include='w24_*.json' --exclude='*' ada:scRegNet/analysis/out/pair/ analysis/out/pair/ 2>/dev/null
  python3.12 analysis/w24_log.py
  python3.12 analysis/w24_pertf.py >/dev/null 2>&1; python3.12 analysis/w24_report.py >/dev/null 2>&1
  ada=$(ssh ada 'squeue -u $USER -h -o %j' 2>/dev/null | grep -c '^w24'); lap=$(pgrep -fc 'queue.sh analysis/jobs/w24_lap')
  echo "[$(date +%T)] ada jobs $ada, laptop queue $lap"
  [ "$ada" = 0 ] && [ "$lap" = 0 ] && break
  sleep 900
done
