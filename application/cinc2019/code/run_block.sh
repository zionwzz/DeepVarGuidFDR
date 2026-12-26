#!/bin/bash
# One block: networks; first stage with the analytic, tolerance-null and score-scale analyses; second stage.
#   bash code/run_block.sh <block>
set -euo pipefail
B=$1
W="${W:-$(cd "$(dirname "$0")/.." && pwd)}"
C=$W/code
R=$W/work/blocks/$B/run
mkdir -p $R
cp $W/work/config_run.json $R/config_run.json
if [ ! -s $R/extract.csv ]; then
  python3 -I $C/application/fit_population.py --cohort $W/work/blocks/$B/cohort.csv --config $R/config_run.json --out $R --threads 1 > $R/fit.log 2>&1
fi
if [ ! -s $R/results/patient_screening.csv ]; then
  python3 -I $C/application/run_application.py --data $R/extract.csv --out $R/results --q 0.05 --tolerance-level 2.0 --tolerance-sd-ratio 1.25 > $R/screen.log 2>&1
fi
if [ ! -s $R/second_stage/subjects.csv ]; then
  python3 -I $C/apply_second_stage.py --run $R --tables $W/tables > $R/second_stage.log 2>&1
fi
echo "$B done $(date -u +%H:%M:%S)"
