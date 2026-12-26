"""Boundary experiment: family size and sparsity at the detection boundary (Section 4.5, Supplementary Section S5.6).

A cell has m patients, of whom floor(m^(1 - beta)) are nonnull, and nu = ceil(10 (log m)^2) residual degrees of
freedom.  The exact sufficient statistics of the Gaussian model with known population functions and correlation are
drawn directly, with signal strength r = beta * (r / beta) divided between the level and the scale:

    joint       r_a = r_c = r / 2        63 cells: m in {500, 2000, 20000}, beta in {0.3, 0.5, 0.7}, seven ratios r / beta
    level only  r_a = r                  at m = 2000, beta = 0.5, with the supports, signs and latent variables of the
    scale only  r_c = r                  joint cell

Procedures: group SLOPE (GS) and the BH procedure (BH) on the pair of the level score and the scale score, and the
union of two scalar SLOPE fits at q / 2, on the Student level score and on the scale score (Union).

    python -m simulations.boundary_experiment --output simulations/results/boundary_experiment

writes batches/<cell>_<start>_<stop>.csv (one row per repetition, procedure and nominal level), summary.csv,
manifest.json and completion.json.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, replace
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import time

import numpy as np

from simulations import core, simulation_base as sb
from simulations.calibrated_slope import group_slope, joint_bh_penalties, normal_bh_penalties, slope_prox

QS = (.05, .10)
STREAMS = core.SeedWords((628000521, 3766639704, 2626828863, 1905932316))
RATIOS = (0.5, 0.8, 1.0, 1.2, 1.5, 2.0, 3.0)
BATCH = 50


@dataclass(frozen=True)
class Design:
    cell_id: str
    reps: int = 500
    m: int = 2000
    n: int = 579                    # nu + 1
    beta: float = .5
    r_ratio: float = 1.
    direction: str = 'both'         # both, level or scale


def designs():
    out = []
    for m in (500, 2000, 20000):
        for beta in (0.3, 0.5, 0.7):
            for ratio in RATIOS:
                cell, n = f'B_m{m}_b{beta}_x{ratio}', 1 + math.ceil(10 * math.log(m) ** 2)
                out.append(Design(cell, m=m, n=n, beta=beta, r_ratio=ratio))
                if m == 2000 and beta == .5:
                    for direction in ('level', 'scale'):
                        out.append(Design(cell + '_' + direction, m=m, n=n, beta=beta, r_ratio=ratio, direction=direction))
    return out


def select(pair, q, method):
    if method == 'GS':
        return np.linalg.norm(group_slope(pair, joint_bh_penalties(len(pair), q)), axis=1) > 0
    return core.adjust(np.exp(-.5 * np.square(pair).sum(1)), q, 'BH')


def boundary_statistics(d, rep):
    """The pair, the Student level score and the truth of one repetition; the three directions share one stream."""
    rng = core.stable_rng(STREAMS, f'B_m{d.m}_b{d.beta}_x{d.r_ratio}', rep, 'boundary')
    s = math.floor(d.m ** (1 - d.beta))
    truth = np.zeros(d.m, bool)
    truth[rng.choice(d.m, s, replace=False)] = True
    r = d.beta * d.r_ratio
    ra = r if d.direction == 'level' else (0 if d.direction == 'scale' else r / 2)
    rc = r - ra
    mu = truth * rng.choice([-1., 1.], d.m) * math.sqrt(2 * ra * math.log(d.m))
    delta = truth * rng.choice([-1., 1.], d.m) * math.sqrt(rc * math.log(d.m) / (d.n - 1))
    za = mu + np.exp(delta) * rng.standard_normal(d.m)
    Q = np.exp(2 * delta) * rng.chisquare(d.n - 1, d.m)
    zc = sb.chi_normal_score(Q, d.n - 1)
    zt = sb.t_normal_score(za / np.sqrt(Q / (d.n - 1)), d.n - 1)
    return np.c_[za, zc], zt, truth


def boundary_replicate(d, rep):
    pair, zt, truth = boundary_statistics(d, rep)
    rows = []
    for q in QS:
        for method in ('GS', 'BH', 'Union'):
            if method == 'Union':
                lam = normal_bh_penalties(d.m, q / 2)
                selected = (slope_prox(zt, lam) != 0) | (slope_prox(pair[:, 1], lam) != 0)
            else:
                selected = select(pair, q, method)
            result = core.metrics(selected, truth)
            result['FNR'] = 1 - result['power']
            result['risk'] = result['FDP'] + result['FNR']
            rows.append(dict(cell=d.cell_id, rep=rep, q=q, calibration='analytic', method=method, **result))
    return rows


def run_batch(task):
    d, start, stop = task
    tic = time.perf_counter()
    rows = []
    for rep in range(start, stop):
        rows.extend(boundary_replicate(d, rep))
    return d.cell_id, start, stop, rows, time.perf_counter() - tic


def summarise(out, cells):
    import pandas as pd
    data = pd.concat([pd.read_csv(p) for p in sorted((out / 'batches').glob('*.csv'))], ignore_index=True)
    keys = ['cell', 'calibration', 'method', 'q']
    assert not data.duplicated(keys + ['rep']).any()
    summary = core.summarise_rows(data.to_dict('records'), keys)
    metadata = {d.cell_id: asdict(d) for d in cells}
    for r in summary:
        r.update({k: v for k, v in metadata[r['cell']].items() if k != 'cell_id'})
        assert r['n_replicates'] == r['reps'], r
    core.write_csv(out / 'summary.csv', summary)
    core.write_json(out / 'completion.json', dict(complete=True, cells=len(cells), replications=sum(d.reps for d in cells),
                                                  rows=len(data)))


def manifest(cells, smoke=False):
    return dict(experiment='boundary', seed_entropy=core.SEED_ENTROPY, streams=list(STREAMS), qs=list(QS),
                cells=[asdict(d) for d in cells], smoke=smoke, python=platform.python_version(),
                packages={p: importlib.metadata.version(p) for p in ('numpy', 'scipy', 'pandas')})


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--output', default='simulations/results/boundary_experiment')
    ap.add_argument('--smoke', action='store_true', help='two repetitions of the first cell')
    args = ap.parse_args()
    cells = designs()
    if args.smoke:
        cells = [replace(cells[0], reps=2)]
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    record, path = manifest(cells, args.smoke), out / 'manifest.json'
    if path.exists():
        stored = json.loads(path.read_text())
        same = lambda m: {k: v for k, v in m.items() if k not in ('python', 'packages')}
        assert same(stored) == same(json.loads(json.dumps(record))), 'The manifest of this folder is of another run.'
    else:
        core.write_json(path, record)
    tasks = []
    for d in cells:
        for start in range(0, d.reps, BATCH):
            stop = min(start + BATCH, d.reps)
            if not (out / 'batches' / f'{d.cell_id}_{start:04d}_{stop:04d}.csv').exists():
                tasks.append((d, start, stop))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_batch, t) for t in tasks]
        for i, f in enumerate(as_completed(futures), 1):
            cell, start, stop, rows, seconds = f.result()
            p = out / 'batches' / f'{cell}_{start:04d}_{stop:04d}.csv'
            core.write_csv(p.with_suffix('.partial'), rows)
            p.with_suffix('.partial').replace(p)
            print(f'{cell} {start}-{stop}: {seconds:.1f}s ({i}/{len(tasks)})', flush=True)
    summarise(out, cells)
    print('Complete', sum(d.reps for d in cells), flush=True)


if __name__ == '__main__':
    main()
