"""Plain tables of the main simulation study from the summaries of ``main_study_finalise`` (what is done so far).

For every cell, at q = 0.05 with group SLOPE: the mean false discovery proportion and the power of each arm, with
Monte Carlo standard errors for the two-stage arm, and the number of repetitions.  Written to <output>/tables_q05.txt
and <output>/tables_q05.csv; cells whose two-stage arm (TS) is above 5% are listed at the end.

    python -m simulations.main_study_tables --output simulations/results/main_study [--q 0.05] [--method GS]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from simulations import main_study as runner

ARMS = ("analytic", "NS", "NS2", "PL0", "PL", "TS0", "TS8", "TS", "TSq", "oracle")


def table(out, q=0.05, method="GS"):
    frames = []
    for experiment in runner.EXPERIMENTS:
        path = out / experiment / "summary.csv"
        if not path.exists():
            continue
        s = pd.read_csv(path)
        s = s[(s.q.round(4) == round(q, 4)) & (s.method == method)]
        order = {d.cell_id: k for k, d in enumerate(runner.cells(experiment))}
        for cell, block in sorted(s.groupby("cell"), key=lambda kv: order.get(kv[0], 1e9)):
            block = block.set_index("calibration")
            row = {"experiment": experiment, "cell": cell, "reps": int(block.n_replicates.max()),
                   "planned": int(block.planned_replicates.max())}
            for arm in ARMS:
                if arm in block.index:
                    row[f"FDR_{arm}"] = 100 * block.FDP_mean[arm]
                    row[f"power_{arm}"] = 100 * block.power_mean[arm]
            for arm in ("TS", "TSq", "TS8"):
                if arm in block.index:
                    row[f"FDR_{arm}_se"] = 100 * block.FDP_mcse[arm]
            if "power_level_mean" in block.columns:
                for arm in ("TS0", "TS"):
                    row[f"power_level_{arm}"] = 100 * block.power_level_mean[arm]
                    row[f"power_volatility_{arm}"] = 100 * block.power_volatility_mean[arm]
            for key in ("ref_s_a_mean", "ref_s_c_mean", "stage2_integrated_a_mean", "stage2_integrated_c_mean"):
                if key in block.columns and "TS" in block.index:
                    row[key[:-5]] = block[key]["TS"]
            frames.append(row)
    return pd.DataFrame(frames)


def render(t):
    lines = []
    fmt = lambda v, w=6, d=1: f"{v:{w}.{d}f}" if pd.notna(v) else " " * (w - 1) + "-"
    for experiment, block in t.groupby("experiment", sort=False):
        lines.append(f"\nExperiment {experiment}:  FDR (%) by arm, then power (%)")
        lines.append(f"{'cell':34s}{'reps':>10s} |" + "".join(f"{a[:8]:>9s}" for a in ARMS) + " | TS se |"
                     + "".join(f"{a[:8]:>9s}" for a in ("NS", "TS0", "TS", "oracle")))
        for _, r in block.iterrows():
            lines.append(f"{r.cell:34s}{int(r.reps):>5d}/{int(r.planned):<4d} |" + "".join(fmt(r.get(f"FDR_{a}"), 9) for a in ARMS)
                         + " |" + fmt(r.get("FDR_TS_se"), 6, 2) + " |" + "".join(fmt(r.get(f"power_{a}"), 9) for a in ("NS", "TS0", "TS", "oracle")))
    for arm, label in (("TS", "two-stage, 0.9 q"), ("TSq", "two-stage, q"), ("TS8", "two-stage, 0.8 q")):
        if f"FDR_{arm}" in t.columns:
            over = t[t[f"FDR_{arm}"] > 5.0]
            lines.append(f"\n{label}: {len(over)} of {len(t)} cells above 5%" + ("" if over.empty else ": "
                         + ", ".join(f"{r.cell} {r[f'FDR_{arm}']:.2f} (se {r[f'FDR_{arm}_se']:.2f}, {int(r.reps)} reps)" for _, r in over.iterrows())))
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default="simulations/results/main_study")
    ap.add_argument("--q", type=float, default=0.05)
    ap.add_argument("--method", default="GS", choices=("GS", "BH"))
    a = ap.parse_args()
    out = Path(a.output)
    t = table(out, a.q, a.method)
    if t.empty:
        print("no summaries yet; run simulations.main_study_finalise first")
        return
    text = render(t)
    tag = f"q{int(round(100 * a.q)):02d}" + ("" if a.method == "GS" else "_BH")
    (out / f"tables_{tag}.txt").write_text(text)
    t.to_csv(out / f"tables_{tag}.csv", index=False)
    print(text)


if __name__ == "__main__":
    main()
