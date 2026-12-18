#!/bin/bash
# W25: every 10 min pull the small ada json, log new results to results.txt, look for crashed jobs (Traceback/Error/Killed in the .out files on
# both machines). Exits with "FAILED ..." on the first crash, or "all 240 jobs done" when every job has a json.
cd "$(dirname "$0")/.."
while true; do
  lap=$(grep -l -E 'Traceback|Error|Killed' analysis/out/pair/w25_*.out 2>/dev/null)
  ada=$(ssh ada 'cd scRegNet && grep -l -E "Traceback|Error|Killed" analysis/out/pair/w25_*.out 2>/dev/null' 2>/dev/null)
  if [ -n "$lap$ada" ]; then echo "FAILED laptop: $lap"; echo "FAILED ada: $ada"; exit 1; fi
  analysis/w25_ada_pull.sh > /dev/null 2>&1; python3.12 analysis/w25_log.py > /dev/null
  n=$(ls analysis/out/pair/w25_*_s[0-9].json 2>/dev/null | wc -l)
  echo "[$(date +%T)] $n/240 json"
  [ "$n" -ge 240 ] && { echo "all 240 jobs done"; exit 0; }
  sleep 600
done
