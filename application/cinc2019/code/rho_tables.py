"""Precompute the median-unbiased AR(1) tables (stage1_reference._rho_table, deterministic per length) for every CinC
series length, so that the workers of matched_sim.py load them instead of recomputing them.
    python3 -I rho_tables.py <matched folder>"""
import sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "simulations" / "second_stage_parts"))
sys.path.insert(0, str(HERE))
import stage1_reference as s1  # noqa: E402

def one(n):
    return int(n), s1._rho_table(int(n))

if __name__ == "__main__":
    folder = Path(sys.argv[1])
    lengths = np.unique(np.load(folder / "lengths.npy"))[::-1]
    with Pool(2) as pool:
        tables = dict(pool.imap_unordered(one, lengths.tolist()))
    np.savez(folder / "rho_tables.npz", **{str(n): t for n, t in tables.items()})
    print(len(tables), "tables written")
