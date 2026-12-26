"""Shared tools of the simulations: random streams, the BH procedure, error measures, summaries and file writing.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import special

SEED_ENTROPY = 20261107


class SeedWords(tuple):
    """Four 32-bit words that name a family of random streams."""


def _seed_words(value):
    if isinstance(value, SeedWords):
        return [int(w) for w in value]
    if isinstance(value, (int, np.integer)) and int(value) >= 0:
        v = int(value)
        return [v & 0xffffffff, (v >> 32) & 0xffffffff]
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return np.frombuffer(digest[:16], dtype="<u4").tolist()


def stable_rng(family, cell, rep, role):
    """Independent, stable streams; never use Python's process-randomised hash."""
    words = [SEED_ENTROPY]
    for item in (family, cell, rep, role):
        words.extend(_seed_words(item))
    return np.random.default_rng(np.random.SeedSequence(words))


def signed_t_to_normal(t, df):
    """Phi^{-1}(F_t(t)) via the small tail, without subtracting a CDF from one.

An asymptotic incomplete-beta evaluation is used only when a finite Student
tail underflows; at that threshold its omitted terms are below float precision.
"""
    t, df = np.broadcast_arrays(np.asarray(t, dtype=float), np.asarray(df, dtype=float))
    x = np.abs(t)
    tail = special.stdtr(df, -x)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        log_tail = np.asarray(np.log(tail)).copy()
        lost = (tail == 0) & np.isfinite(x) & (x > 0) & (df > 0)
        if np.any(lost):
            # I_z(a,b) ~ z**a / (a B(a,b)), z=nu/(nu+t**2).
            nu = df[lost]
            log_z = np.log(nu) - np.logaddexp(np.log(nu), 2*np.log(x[lost]))
            log_tail[lost] = -np.log(2.) + .5*nu*log_z - np.log(.5*nu) - special.betaln(.5*nu, .5)
        out = -np.sign(t) * special.ndtri_exp(log_tail)
    return np.where(t == 0, 0., out)


@lru_cache(maxsize=64)
def harmonic(n):
    return float(np.sum(1./np.arange(1, n+1, dtype=float)))


def adjust(p, q, method="BH"):
    """Benjamini--Hochberg or Benjamini--Yekutieli step-up decisions."""
    p = np.asarray(p, dtype=float)
    if p.ndim != 1:
        raise ValueError("Supply a declared, flat hypothesis family")
    if not 0 < q < 1 or not np.all(np.isfinite(p) & (p >= 0) & (p <= 1)):
        raise ValueError("Invalid q or p-values")
    m = p.size
    if m == 0:
        return np.zeros(0, dtype=bool)
    method = method.upper()
    if method not in ("BH", "BY"):
        raise ValueError("method must be BH or BY")
    denom = harmonic(m) if method == "BY" else 1.
    thresholds = q*np.arange(1, m+1)/(m*denom)
    passing = np.flatnonzero(np.sort(p) <= thresholds)
    if not passing.size:
        return np.zeros(m, dtype=bool)
    return p <= thresholds[passing[-1]]


def metrics(selected, nonnull):
    selected = np.asarray(selected, dtype=bool)
    nonnull = np.asarray(nonnull, dtype=bool)
    if selected.shape != nonnull.shape:
        raise ValueError("Discovery and truth arrays must align")
    r = int(selected.sum())
    v = int((selected & ~nonnull).sum())
    nalt = int(nonnull.sum())
    return {"FDP": v/max(r, 1), "power": float((selected & nonnull).sum()/nalt) if nalt else float("nan"),
            "R": r, "V": v, "any_false": int(v > 0), "empty": int(r == 0),
            "failed": 0, "true_alternatives": nalt}


def summarise_rows(rows, group_keys):
    """Summarise independent repetition-level metrics; omit undefined power.

This is not the clustered analysis needed for reused neural fits.  That arm
must average within each independent training repetition before calling here.
"""
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in group_keys)].append(row)
    output = []
    for key, block in sorted(groups.items(), key=lambda x: repr(x[0])):
        result = dict(zip(group_keys, key))
        result["n_replicates"] = len(block)
        numeric = sorted({k for row in block for k, v in row.items()
                          if k not in group_keys and k not in ("rep", "replicate", "seed")
                          and isinstance(v, (int, float, bool, np.number))})
        for name in numeric:
            values = np.asarray([r.get(name, float("nan")) for r in block], dtype=float)
            values = values[np.isfinite(values)]
            if not values.size:
                for suffix in ("mean", "mcse", "lo", "hi"):
                    result[f"{name}_{suffix}"] = float("nan")
                result[f"{name}_n"] = 0
                continue
            mean = float(values.mean())
            mcse = float(values.std(ddof=1)/np.sqrt(values.size)) if values.size > 1 else float("nan")
            lo, hi = mean-1.96*mcse, mean+1.96*mcse
            if name in ("FDP", "power", "any_false", "empty", "failed", "at_rstar", "FDP_exceeds_q") or name.startswith("power_"):
                lo, hi = max(0., lo), min(1., hi)
            result.update({f"{name}_mean": mean, f"{name}_mcse": mcse,
                           f"{name}_lo": lo, f"{name}_hi": hi, f"{name}_n": int(values.size)})
        if all(r.get("V", 1) == 0 for r in block):
            result["zero_false_any_event_upper95"] = -math.expm1(math.log(.05)/len(block))
        else:
            result["zero_false_any_event_upper95"] = None
        output.append(result)
    return output


def _serialisable(value):
    if isinstance(value, dict):
        return {str(k): _serialisable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_serialisable(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_serialisable(value), indent=2, sort_keys=True, allow_nan=False)+"\n")


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    if not rows:
        path.write_text("")
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(_serialisable(row) for row in rows)
