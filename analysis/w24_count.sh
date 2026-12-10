#!/bin/bash
# W24 progress: finished runs per job file on the laptop and on ada (ada: counts json files remotely)
cd "$(dirname "$0")/.."
for f in analysis/jobs/w24_lap.txt; do n=$(grep -c . $f); d=$(cut -d' ' -f1 $f | while read j; do [ -f analysis/out/pair/$j.json ] && echo; done | wc -l); echo "laptop $d/$n"; done
ssh ada 'cd scRegNet && for i in 1 2 3 4; do f=analysis/jobs/w24_ada$i.txt; n=$(grep -c . $f); d=$(cut -d" " -f1 $f | while read j; do [ -f analysis/out/pair/$j.json ] && echo; done | wc -l); echo "ada$i $d/$n"; done; squeue -u $USER -h -o "%j %T %M"'
