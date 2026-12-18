#!/bin/bash
# W25: copy back only the small result json from ada (they hold per-TF AUROC, no npz).
#   analysis/w25_ada_pull.sh         pull now
#   analysis/w25_ada_pull.sh wait    wait until no w25 job is queued on ada, then pull
cd "$(dirname "$0")/.."
if [ "$1" = wait ]; then
  while [ "$(ssh ada 'squeue -u $USER -h -o %j' | grep -c '^w25')" -gt 0 ]; do sleep 300; done
fi
rsync -a --include='w25_*.json' --exclude='*' ada:scRegNet/analysis/out/pair/ analysis/out/pair/
echo "pulled; $(ls analysis/out/pair/w25_*.json | wc -l) w25 json files"
