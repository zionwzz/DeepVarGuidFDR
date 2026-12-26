#!/bin/bash
# The main simulation study: its six experiments.
#
#   bash run_main_study.sh start [workers]   check the environment, prepare, start the workers (default: physical cores - 1)
#   bash run_main_study.sh status            batches and repetitions done, workers running
#   bash run_main_study.sh finalise          summaries and plain tables of what is done so far
#   bash run_main_study.sh stop              stop the workers (finished batches are kept; start again to continue)
#
# The Python used is $PY (default python3).  Results: simulations/results/main_study.
# While workers run, the summaries and tables are rewritten every half hour.
cd "$(dirname "$0")" || exit 1
SELF="$(pwd)/$(basename "$0")"
PY="${PY:-python3}"
OUT=simulations/results/main_study
ORDER="R H G K S N"
mkdir -p logs
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1

workers() {                 # process ids of the workers that are still running
  [ -f logs/workers.pid ] || return 0
  for p in $(cat logs/workers.pid); do
    ps -p "$p" -o command= 2>/dev/null | grep -q "main_study" && echo "$p"
  done
}
summaries() {
  "$PY" -m simulations.main_study_finalise --output "$OUT" > logs/finalise.log 2>&1
  "$PY" -m simulations.main_study_tables --output "$OUT" > logs/tables.log 2>&1
}

case "${1:-status}" in
  start)
    if [ -n "$(workers)" ]; then echo "Workers are already running (bash run_main_study.sh stop stops them)."; exit 1; fi
    N="${2:-}"
    if [ -z "$N" ]; then
      N=$(sysctl -n hw.physicalcpu 2>/dev/null || nproc 2>/dev/null || echo 2); N=$((N - 1)); [ "$N" -lt 1 ] && N=1
    fi
    "$PY" -c "import numpy, scipy, pandas, sklearn, torch; print('python ok: numpy', numpy.__version__, 'scipy', scipy.__version__, 'pandas', pandas.__version__, 'torch', torch.__version__)" || { echo "A package is missing in $PY"; exit 1; }
    echo "Trial repetitions (a few minutes) ..."
    TRIAL="logs/trial_$(date +%Y%m%d_%H%M%S)"
    "$PY" -m simulations.main_study --warm || exit 1
    "$PY" -m simulations.main_study --experiments R H N --cells R_t5 H_app_k4.0 N_G_M100 --test-batch 1 --max-reps 1 --output "$TRIAL" || { echo "The trial failed; nothing was started."; exit 1; }
    "$PY" -m simulations.main_study_finalise --output "$TRIAL" > /dev/null || { echo "The trial summary failed; nothing was started."; exit 1; }
    "$PY" -m simulations.main_study --prepare --clear-locks --output "$OUT" || exit 1
    rm -f logs/workers.pid logs/all_done.txt
    for k in $(seq 1 "$N"); do
      nohup nice -n 5 "$PY" -m simulations.main_study --experiments $ORDER --output "$OUT" > "logs/worker_$k.log" 2>&1 &
      pid=$!
      echo "$pid" >> logs/workers.pid
      if command -v caffeinate > /dev/null; then nohup caffeinate -i -w "$pid" > /dev/null 2>&1 & fi
      sleep 2
    done
    nohup bash "$SELF" _report > logs/reporter.log 2>&1 &
    echo "$!" > logs/reporter.pid
    echo "$N workers started.  bash run_main_study.sh status shows progress.  Keep the computer awake and on power."
    ;;
  _report)
    sleep 120
    while [ -n "$(workers)" ]; do summaries; sleep 1800; done
    summaries
    "$PY" -m simulations.main_study_progress --output "$OUT" --check > /dev/null && date > logs/all_done.txt
    ;;
  status)
    "$PY" -m simulations.main_study_progress --output "$OUT"
    echo "workers running: $(workers | wc -l | tr -d ' ')"
    [ -f logs/all_done.txt ] && echo "all done: $(cat logs/all_done.txt)"
    ;;
  finalise)
    "$PY" -m simulations.main_study_finalise --output "$OUT" && "$PY" -m simulations.main_study_tables --output "$OUT"
    ;;
  stop)
    [ -f logs/reporter.pid ] && kill "$(cat logs/reporter.pid)" 2>/dev/null
    stopped=0
    for p in $(workers); do kill "$p" 2>/dev/null && stopped=$((stopped + 1)); done
    echo "$stopped workers stopped."
    ;;
  *) echo "usage: bash run_main_study.sh start [workers] | status | finalise | stop" ;;
esac
