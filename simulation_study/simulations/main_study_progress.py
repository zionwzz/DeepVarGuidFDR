"""Progress of the main simulation study: batches and repetitions written, by experiment.

    python -m simulations.main_study_progress --output simulations/results/main_study
"""
from __future__ import annotations

import argparse
from pathlib import Path
import time

from simulations import main_study as runner


def progress(out):
    rows, now = [], time.time()
    for experiment in runner.EXPERIMENTS:
        tasks = runner.task_list([experiment])
        done = [t for t in tasks if runner.batch_path(out, experiment, t[1].cell_id, t[2], t[3]).exists()]
        folder = out / experiment / "batches"
        locks = list(folder.glob("*.lock")) if folder.exists() else []
        failed = list(folder.glob("*.error.txt")) if folder.exists() else []
        stamps = sorted(runner.batch_path(out, experiment, t[1].cell_id, t[2], t[3]).stat().st_mtime for t in done)
        rows.append({"experiment": experiment, "batches": len(done), "planned_batches": len(tasks),
                     "repetitions": sum(t[3] - t[2] for t in done), "planned_repetitions": sum(t[3] - t[2] for t in tasks),
                     "in_work": len(locks), "failed": len(failed), "last_batch_min_ago": round((now - stamps[-1]) / 60, 1) if stamps else None})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default="simulations/results/main_study")
    ap.add_argument("--check", action="store_true", help="exit status 0 only if every batch is written")
    a = ap.parse_args()
    out = Path(a.output)
    if a.check:
        raise SystemExit(0 if all(r["batches"] == r["planned_batches"] for r in progress(out)) else 1)
    print(f"{'exp':4s}{'batches':>14s}{'repetitions':>18s}{'in work':>9s}{'failed':>8s}{'last batch (min ago)':>22s}")
    for r in progress(out):
        print(f"{r['experiment']:4s}{r['batches']:>7d}/{r['planned_batches']:<6d}{r['repetitions']:>9d}/{r['planned_repetitions']:<8d}"
              f"{r['in_work']:>9d}{r['failed']:>8d}{str(r['last_batch_min_ago']):>22s}")


if __name__ == "__main__":
    main()
