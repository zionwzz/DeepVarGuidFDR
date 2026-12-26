"""The reference routine in the form in which the second stage calls it.

    fit_reference(scores, clusters=None)   ->   dict with applied, mu, s, lo, hi, v_mu, v_log_s, df, n_window, updates
    apply_reference(scores, fit)           ->   the scores referred to the fit with the Student law

Every fit is `simulations.two_stage.reference_fit` and every transform `simulations.two_stage.refer`; this module
computes nothing of its own.  Import it only after the folder that holds `simulations` has been put on `sys.path`.
"""
import math

import numpy as np

from simulations import two_stage as _two_stage


def fit_reference(scores, clusters=None):
    """`reference_fit` with the keys the second stage reads.

    `applied` is true in exactly the case in which `refer` uses the Student law: the coordinate was fitted and its
    two sandwich variances are usable.  Otherwise the second stage treats the coordinate as not fitted.  The result
    of `reference_fit` is kept under `window_fit`.
    """
    fit = _two_stage.reference_fit(scores, clusters)
    usable = (not fit.get("skipped") and fit["var_logs"] > 0 and math.isfinite(fit["var_logs"])
              and math.isfinite(fit["var_mu"]))
    out = {"applied": bool(usable), "n_reference": int(np.size(scores)), "n_window": int(fit["n_window"]),
           "updates": int(fit.get("updates", 0)), "lo": float(fit["lo"]), "hi": float(fit["hi"]),
           "mu": float("nan"), "s": float("nan"), "v_mu": float("nan"), "v_log_s": float("nan"), "df": float("nan"),
           "window_fit": fit}
    if usable:
        out.update(mu=float(fit["mu"]), s=float(fit["s"]), v_mu=float(fit["var_mu"]), v_log_s=float(fit["var_logs"]),
                   df=1.0 / (2.0 * float(fit["var_logs"])))
    return out


def apply_reference(scores, fit):
    """`refer`, applied to the fit it came from."""
    return _two_stage.refer(scores, fit["window_fit"])
