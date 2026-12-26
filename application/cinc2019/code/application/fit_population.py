"""Step 2 of the application workflow: fit the population mean and log-SD networks.

For each split, the two networks of the paper are fitted to the training
patients only and then evaluated for every patient of the split.  The
architecture and the optimisation settings are those of the simulation study
(fit_silu of the simulation code): two 64-unit SiLU hidden layers
per network; predictors standardised with the fitting patients; a tenth of the
training patients reserved, as whole patients, for early stopping; Adam with
learning rate 0.001, weight decay 0.0001 and batches of 1024; at most 200
epochs, stopping after 15 epochs without an improvement of the validation loss.
The second network is fitted to log{(y - mean)^2 + 1e-8}; its prediction plus
1.2703628454614782, halved, is the fitted log standard deviation, clipped to
[-5, 5].

Calibration and test patients never enter fitting or stopping.

Input: cohort.csv from prepare_cohort.py and the same settings file.
Output, in --out:

    extract.csv     split, role, patient_id, epoch, y, mu_hat, log_sd_hat[, subgroup]
                    (the input of run_application.py)
    fit_log.json    per split: patients used, epochs run, validation losses and
                    held-out summaries of the standardised residuals

    python application/fit_population.py --cohort work/cohort.csv --config config_run.json --out work
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

LOG_CHI2_OFFSET = 1.2703628454614782     # -E log chi^2_1
SETTINGS = dict(hidden=64, learning_rate=0.001, weight_decay=0.0001, batch=1024, max_epochs=200,
                patience=15, min_improvement=1e-4, validation_fraction=0.1, log_sd_clip=5.0)


def fit_networks(x, y, patient, seed, settings=SETTINGS, threads=1):
    """Fit both networks to the training rows; return a predictor and a log.

    ``x`` holds the covariates (rows by covariates), ``y`` the response and
    ``patient`` the patient label of each training row.
    """
    import torch
    torch.set_num_threads(threads)
    torch.manual_seed(int(seed))
    rng = np.random.default_rng(int(seed))
    labels = np.unique(patient)
    order = rng.permutation(labels)
    n_val = max(1, math.ceil(settings["validation_fraction"] * len(labels)))
    if n_val >= len(labels):
        raise ValueError("too few training patients to reserve a validation set")
    in_val = np.isin(patient, order[:n_val])
    centre, spread = x[~in_val].mean(0), x[~in_val].std(0)
    if np.any(spread == 0):
        raise ValueError("a covariate is constant over the fitting patients")
    as_tensor = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32)
    xt, xv = as_tensor((x[~in_val] - centre) / spread), as_tensor((x[in_val] - centre) / spread)
    yt, yv = as_tensor(y[~in_val]), as_tensor(y[in_val])

    def fit(target, target_val):
        h = settings["hidden"]
        net = torch.nn.Sequential(torch.nn.Linear(x.shape[1], h), torch.nn.SiLU(),
                                  torch.nn.Linear(h, h), torch.nn.SiLU(), torch.nn.Linear(h, 1))
        opt = torch.optim.Adam(net.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"])
        best, state, stale, epoch = math.inf, None, 0, 0
        for epoch in range(settings["max_epochs"]):
            net.train()
            for chunk in torch.randperm(len(xt)).split(settings["batch"]):
                opt.zero_grad(set_to_none=True)
                loss = (net(xt[chunk]).ravel() - target[chunk]).square().mean()
                loss.backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                val = float((net(xv).ravel() - target_val).square().mean())
            if val < best - settings["min_improvement"] * max(1.0, best if math.isfinite(best) else 1.0):
                best, state, stale = val, copy.deepcopy(net.state_dict()), 0
            else:
                stale += 1
            if stale >= settings["patience"]:
                break
        if state is None:
            raise RuntimeError("the validation loss was never finite; check the response and covariates")
        net.load_state_dict(state)
        return net.eval(), epoch + 1, best

    mean, mean_epochs, mean_val = fit(yt, yv)
    with torch.no_grad():
        zt = torch.log((yt - mean(xt).ravel()).square() + 1e-8)
        zv = torch.log((yv - mean(xv).ravel()).square() + 1e-8)
    scale, scale_epochs, scale_val = fit(zt, zv)

    def predict(x_new):
        with torch.no_grad():
            t = as_tensor((np.asarray(x_new) - centre) / spread)
            mu = mean(t).numpy().ravel().astype(float)
            log_sd = 0.5 * (scale(t).numpy().ravel().astype(float) + LOG_CHI2_OFFSET)
        return mu, np.clip(log_sd, -settings["log_sd_clip"], settings["log_sd_clip"])

    log = dict(n_fit_patients=int(len(labels) - n_val), n_validation_patients=int(n_val),
               mean_epochs=int(mean_epochs), scale_epochs=int(scale_epochs),
               mean_validation_loss=float(mean_val), scale_validation_loss=float(scale_val),
               covariate_centre=[float(v) for v in centre], covariate_spread=[float(v) for v in spread])
    return predict, log


def held_out_summary(part):
    """Summaries of the standardised residuals of one role; near 0 and 1 if the fit transfers."""
    r = (part.y - part.mu_hat) / np.exp(part.log_sd_hat)
    return {"rows": int(len(part)), "rmse_mean": float(np.sqrt(np.mean((part.y - part.mu_hat) ** 2))),
            "standardised_residual_mean": float(r.mean()), "standardised_residual_sd": float(r.std()),
            "standardised_residual_mad": float(1.4826 * np.median(np.abs(r - np.median(r))))}


def fit_all(cohort, covariates, seed, settings=SETTINGS, threads=1, verbose=True):
    parts, logs = [], []
    for split, d in cohort.groupby("split", sort=True):
        d = d.copy()
        train = d[d.role == "train"]
        if train.empty:
            raise ValueError(f"split {split} has no training rows")
        predict, log = fit_networks(train[covariates].to_numpy(float), train.y.to_numpy(float),
                                    train.patient_id.to_numpy(), seed=int(seed) + 1000 * int(split),
                                    settings=settings, threads=threads)
        d["mu_hat"], d["log_sd_hat"] = predict(d[covariates].to_numpy(float))
        log.update(split=int(split), held_out={role: held_out_summary(d[d.role == role])
                                               for role in ("train", "calibration", "test") if (d.role == role).any()})
        if verbose:
            cal = log["held_out"].get("calibration", {})
            print(f"split {split}: {log['mean_epochs']} and {log['scale_epochs']} epochs; calibration patients: "
                  f"residual mean {cal.get('standardised_residual_mean', float('nan')):.3f}, "
                  f"SD {cal.get('standardised_residual_sd', float('nan')):.3f}", flush=True)
        parts.append(d)
        logs.append(log)
    out = pd.concat(parts, ignore_index=True)
    columns = ["split", "role", "patient_id", "epoch", "y", "mu_hat", "log_sd_hat"]
    if "subgroup" in out.columns:
        columns.append("subgroup")
    return out[columns], logs


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cohort", required=True, help="cohort.csv from prepare_cohort.py")
    ap.add_argument("--config", required=True, help="JSON settings file (covariates and seed are read from it)")
    ap.add_argument("--out", required=True, help="working folder")
    ap.add_argument("--threads", type=int, default=1, help="torch threads; 1 keeps runs reproducible across machines")
    a = ap.parse_args()
    import torch
    cfg = json.loads(Path(a.config).read_text())
    cohort = pd.read_parquet(a.cohort) if a.cohort.endswith(".parquet") else pd.read_csv(a.cohort)
    extract, logs = fit_all(cohort, list(cfg["covariates"]), cfg["seed"], threads=a.threads)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    extract.to_csv(out / "extract.csv", index=False)
    (out / "fit_log.json").write_text(json.dumps(
        {"settings": SETTINGS, "seed": cfg["seed"], "covariates": cfg["covariates"],
         "torch": torch.__version__, "numpy": np.__version__, "splits": logs}, indent=2))
    print("wrote", out / "extract.csv")


if __name__ == "__main__":
    main()
