#!/bin/bash
# W24: every 10 min look for crashed w24 runs (Traceback/Error/Killed in their .out) on the laptop and on ada.
# Exits (printing the failed run names) as soon as any is found, or when no w24 work is left anywhere.
cd "$(dirname "$0")/.."
while true; do
  lap=$(grep -l -E 'Traceback|Error|Killed|CUDA out of memory' analysis/out/pair/w24_*.out 2>/dev/null)
  ada=$(ssh ada 'cd scRegNet && grep -l -E "Traceback|Error|Killed|CUDA out of memory" analysis/out/pair/w24_*.out 2>/dev/null' 2>/dev/null)
  if [ -n "$lap$ada" ]; then echo "FAILED laptop: $lap"; echo "FAILED ada: $ada"; exit 1; fi
  na=$(ssh ada 'squeue -u $USER -h -o %j' 2>/dev/null | grep -c '^w24'); nl=$(pgrep -fc 'queue.sh analysis/jobs/w24_lap')
  [ "$na" = 0 ] && [ "$nl" = 0 ] && { echo "no w24 work left, no failures"; exit 0; }
  sleep 600
done
