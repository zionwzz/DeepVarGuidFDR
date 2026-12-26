#!/bin/bash
# The study with series of 12 and 24 epochs (Supplementary Section S5.5).
#
#   bash run_short_series.sh <code folder> <output folder>
#
# <code folder> contains application/ and simulations/ (application/cinc2019/code of the repository).  About three and a half hours on two cores for the 88 configurations and a little more than an
# hour for the seven that are run again with 3000 fresh cohorts.
set -euo pipefail
ROOT="$(cd "${1:?code folder}" && pwd)"
OUT="${2:?output folder}"
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="${PYTHON:-python3}"
export PYTHONPATH="$ROOT/simulations/second_stage_parts:$HERE${PYTHONPATH:+:$PYTHONPATH}"
$PY "$HERE/known_truth.py" --package "$ROOT" --pools "$HERE/pools" --out "$OUT/main" --tables "$OUT/tables"
AGAIN="$($PY "$HERE/summarise_cells.py" --cells "$OUT/main/cells" --out "$OUT/results" | sed 's/.*to run again: //')"
$PY "$HERE/known_truth.py" --package "$ROOT" --pools "$HERE/pools" --out "$OUT/replication" --tables "$OUT/tables" \
    --only-cells "$AGAIN" --replicates-null 3000 --cell-offset 70000 --only-two-stage
$PY "$HERE/summarise_cells.py" --cells "$OUT/replication/cells" --out "$OUT/results" --replication
$PY "$HERE/report_short_series.py" --results "$OUT/results" --out "$OUT/report"
