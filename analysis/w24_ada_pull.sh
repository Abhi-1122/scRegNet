#!/bin/bash
# W24: copy back only the small outputs from ada (result json + per-TF AUROC csv), never the npz grids.
#   analysis/w24_ada_pull.sh         pull now (per-TF csv computed on ada first)
#   analysis/w24_ada_pull.sh wait    wait until no w24 job is queued on ada, then pull
cd "$(dirname "$0")/.."
if [ "$1" = wait ]; then
  while [ "$(ssh ada 'squeue -u $USER -h -o %j' | grep -c '^w24')" -gt 0 ]; do sleep 600; done
fi
ssh ada 'cd scRegNet && srun -A research -p u22 --qos=medium -c 2 --mem=4G -t 20 bash -c "source ~/venv312/bin/activate; python analysis/w24_pertf.py"'
rsync -a --include='w24_*.json' --exclude='*' ada:scRegNet/analysis/out/pair/ analysis/out/pair/
rsync -a ada:scRegNet/analysis/out/w24_pertf_ada.csv analysis/out/
echo "pulled $(ls analysis/out/pair/w24_*.json | wc -l) w24 json files"
