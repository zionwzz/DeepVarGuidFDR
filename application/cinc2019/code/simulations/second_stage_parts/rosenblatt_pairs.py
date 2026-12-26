"""The second calibration stage: Rosenblatt transform of the first-stage pivots (Section 2.5, Supplementary Section S4.1).

The first-stage pair of a patient is a pivot for the patient's two offsets: with the level offset a and the
log-SD offset c removed from the patient's residuals, the pair (Z_a(a, c), Z_c(c)) is standard bivariate normal
at the true offsets.  The second stage refers the patient to the law G of the offsets of typical patients:

    U_c = integral  Phi{ Z_c(c) }  dG_c(c),                                                     (volatility)
    U_a = integral integral  Phi{ Z_a(a, c) }  dG_{a|c}(a)  dPi(c),                             (level given volatility)

Pi being the patient's posterior law of c (prior G_c, likelihood from the volatility pivot).  For a patient drawn
from G the two are independent and uniform (Rosenblatt's transformation).

How G is estimated and used:

  R1  Spread of the log SD.  The spread of the linear volatility scores is s_c^2 = tau_c^2 + v_c, v_c being the mean
      noise variance of the score over the reference patients inside the fitted window (v_c = 1 only if all patients
      have the same slope), so that tau_c^2 = s_c^2 - v_c.
  R2  Evidence for a spread.  A law is given a spread only if its fitted scale exceeds the noise scale by more than
      GATE standard errors of the log scale (one-sided 5%): the volatility coordinate is integrated over G_c, and the
      level law has tau_a > 0, only then.  Without that evidence the first-stage score is kept.
  R3  Level given volatility.  The posterior Pi that refers a patient's level to the patient's own volatility uses
      the upper confidence limit of the spread of the log SD, tau_mix^2 = s_c^2 exp(2 Z_UPPER se) - v_c, whether or
      not the gate of R2 is passed: the level is protected to the extent that the data cannot exclude differences in
      volatility between typical patients.
  R4  Dependence.  If the linear level score depends on the linear volatility score among typical patients (slope of
      the truncated regression beyond GATE standard errors), the level law is the conditional one,
      G_{a|c} = N(mu_a + gamma (c - mu_c), tau_a^2 (1 - r^2)), r = cov / (tau_a tau_mix), |r| <= R_MAX.  The final
      standardisation removes the linear term that is left (step 6).
  R5  (predictive_reference.py)  The final standardisation uses the exact null law of the standardised score for
      the size of the reference set.

Procedure (`rosenblatt_pairs`, then `predictive_reference.final_pairs_predictive`):

  1. Roots and slopes of the two pivots for every reference patient (calibration units, then screening patients).
  2. Volatility law: the reference routine on the linear volatility scores gives mu_c, s_c; R1, R2.
  3. Posterior Pi of each patient's log SD on NODES points, prior N(mu_c, tau_mix^2) (R3) times the density of the
     volatility pivot.
  4. Level law: the routine on the linear level scores gives mu_a, s_a; tau_a^2 = s_a^2 - v_a (mean noise
     variance E_Pi[(conversion / slope at c)^2] over reference patients inside both windows); R2; R4.
  5. Level coordinate: Phi^{-1}(U_a) with the level pivot formed at each node of Pi.
  6. Final standardisation (equation (9) of the paper) for the volatility coordinate and, after a linear term in
     the volatility coordinate has been removed, for the level coordinate; R5.

Series of different lengths.  G is the law of the effects themselves: the log-SD offset c, and the level
offset in units of the patient's fitted SD.  The level root d of a patient is in units of its own sampling error
(d = level offset x norm of the patient's level direction), so with n_i epochs it grows as sqrt(n_i) for one and the
same effect.  `unit` (one value per reference patient, calibration units first) converts roots to a common unit,
unit_i = sqrt(n_ref / n_i); the linear level score is rho_a * unit_i * d_i, its noise variance about unit_i^2, and
steps 4 and 5 use the patient's own conversion.  With equal lengths unit = 1.

The options `spread_rule`, `gate`, `mix`, `joint`, `override` and `nodes` exist for checks; the defaults are the procedure.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import special

import integrated_stage as ist
import reference_regression as rr

NODES = np.linspace(-4.0, 4.0, 9)      # nodes of the posterior of the log SD, in posterior SDs
NODE_STEP = 0.25                       # finite-difference half-step for the density of the volatility pivot (score units)
GAUSS_L, GAUSS_STEP = 10.0, 0.5        # grid in standard units of G; the pivot's transition is resolved by the local grid
LOCAL_L, LOCAL_STEP = 9.0, 0.2         # grid around the root of the pivot, in units of its transition width (as integrated_stage)
TINY = np.finfo(float).tiny
R_MAX = 0.95                           # bound on the correlation of the two effects in the conditional level law
GATE = 1.645                           # standard errors by which a fitted scale (or slope) must exceed its null value
Z_UPPER = 1.645                        # upper confidence limit of the spread of the log SD used for the posterior Pi


class Pivot(ist.Pivot):
    """integrated_stage.Pivot with a level root at a given shrink."""

    def level_root_at(self, X0, Wbar, shrink):
        m = X0.shape[0]
        aw = np.abs(Wbar)
        wmin = np.min(np.where(aw > 1e-9, aw, np.inf), axis=1)
        span = np.max(np.abs(X0), axis=1) + max(abs(self.lo), abs(self.hi)) / np.minimum(shrink, 1.0)
        hi = span / wmin + 1.0
        lo = -hi
        for _ in range(ist.BISECTIONS):
            mid = 0.5 * (lo + hi)
            above = self.level(X0, Wbar, mid[:, None], shrink)[:, 0] > 0.0
            lo, hi = np.where(above, mid, lo), np.where(above, hi, mid)
        return 0.5 * (lo + hi)


def two_tail(lower, upper):
    return np.clip(np.where(lower <= upper, special.ndtri(np.maximum(lower, TINY)), -special.ndtri(np.maximum(upper, TINY))),
                   -ist.Z_CAP, ist.Z_CAP)


def integrate_tails(pivot, root, slope, mu, tau):
    """(lower, upper) = integral of Phi{Z} and of Phi{-Z} over N(mu, tau^2); the grid is that of integrated_stage.integrate."""
    m = root.size
    mu = np.broadcast_to(np.asarray(mu, float), (m,))
    if not tau > 0:
        z = pivot(mu[:, None])[:, 0]
        return special.ndtr(z), special.ndtr(-z)
    zg = np.arange(-GAUSS_L, GAUSS_L + 1e-9, GAUSS_STEP)
    tl = np.arange(-LOCAL_L, LOCAL_L + 1e-9, LOCAL_STEP)
    zstar = (root - mu) / tau
    width = 1.0 / (np.maximum(slope, 1e-3) * tau)
    local = np.clip(zstar[:, None] + width[:, None] * tl[None, :], -GAUSS_L, GAUSS_L)
    edges = np.sort(np.concatenate([np.tile(zg, (m, 1)), local], axis=1), axis=1)
    left, right = edges[:, :-1], edges[:, 1:]
    mass = ist._mass(left, right)
    density_drop = (np.exp(-0.5 * left**2) - np.exp(-0.5 * right**2)) / math.sqrt(2.0 * math.pi)
    centre = np.where(mass > 0, density_drop / np.where(mass > 0, mass, 1.0), 0.5 * (left + right))
    centre = np.clip(centre, left, right)
    ends = np.c_[np.full(m, -GAUSS_L), np.full(m, GAUSS_L)]
    Z = pivot(mu[:, None] + tau * np.concatenate([centre, ends], axis=1))
    weight = np.concatenate([mass, np.full((m, 2), special.ndtr(-GAUSS_L))], axis=1)
    return np.sum(special.ndtr(Z) * weight, axis=1), np.sum(special.ndtr(-Z) * weight, axis=1)


def rosenblatt_pairs(Vc, Wc, Vt, Wt, ns, fit_reference, exact_pairs, pv=None, z_anchor=ist.Z_ANCHOR, details=False,
                     spread_rule="noise", gate=GATE, override=None, nodes=None, mix="upper", z_upper=Z_UPPER, joint=True,
                     unit=None):
    """Steps 1 to 5.  Returns (calibration pairs, screening pairs, info); hand both to predictive_reference.final_pairs_predictive."""
    Vc, Wc = np.atleast_2d(np.asarray(Vc, float)), np.atleast_2d(np.asarray(Wc, float))
    Vt, Wt = np.atleast_2d(np.asarray(Vt, float)), np.atleast_2d(np.asarray(Wt, float))
    n_cal = len(Vc)
    V, W = np.vstack([Vc, Vt]), np.vstack([Wc, Wt])
    pv = pv or Pivot(ns, V.shape[1])
    X0, Wbar = ist.patient_arrays(V, W, ns)
    norm_w = np.linalg.norm(W, axis=1)
    m = len(V)
    unit = np.ones(m) if unit is None else np.asarray(unit, float)       # level roots to a common unit (series of different lengths)
    assert unit.shape == (m,) and np.all(unit > 0)
    level, scale, _ = exact_pairs(ns.transform(V), W)
    # ---- step 1: roots and slopes ----
    d = pv.level_root(X0, Wbar)
    slope_d = pv.level_slope(X0, Wbar, d)
    rho_a = float(np.median(slope_d[np.isfinite(slope_d) & (slope_d > 0)]))
    # first-stage volatility score, used only if the volatility coordinate is not integrated: for a patient whose
    # level score is beyond z_anchor it is formed after the level has been pulled back to the anchor
    far = np.abs(level) > z_anchor
    d_star = np.zeros(m)
    scale = scale.copy()
    if far.any():
        d_star[far] = pv.level_root(X0[far], Wbar[far], target=np.sign(level[far]) * z_anchor)
        a_star = d_star[far] * ns.sigma / norm_w[far]
        scale[far] = exact_pairs(ns.transform(V[far] - a_star[:, None] * W[far]), W[far])[1]
    # volatility pivot: the patient's residuals about the patient's own level root, rescaled, and no level put
    # back.  The level root is location-equivariant, so this statistic depends on the log-SD offset only, as the
    # Rosenblatt transform requires; with a level put back it would also depend on the level when the innovation
    # law is skewed.
    E0 = X0 - d[:, None] * Wbar
    c = pv.vol_root(E0, Wbar)
    slope_c = pv.vol_slope(E0, Wbar, c)
    k_c = float(np.median(slope_c[np.isfinite(slope_c) & (slope_c > 0)]))
    linear = np.c_[rho_a * unit * d, k_c * c]
    vol_pivot = lambda DELTA: pv.volatility(E0, Wbar, DELTA / k_c)
    # ---- step 2: volatility law and coordinate ----
    NODES_ = NODES if nodes is None else np.asarray(nodes, float)
    override = override or {}
    fit_c = fit_reference(linear[:, 1])
    ok_c = np.isfinite(slope_c) & (slope_c > 1e-3 * k_c)
    noise_c_all = (k_c / np.where(ok_c, slope_c, k_c)) ** 2
    v_c = 1.0
    if spread_rule == "noise" and fit_c["applied"]:
        inside_c = (linear[:, 1] >= fit_c["lo"]) & (linear[:, 1] <= fit_c["hi"])
        v_c = float(np.mean(noise_c_all[inside_c])) if inside_c.any() else 1.0
    se_c = math.sqrt(fit_c["v_log_s"]) if fit_c["applied"] else float("nan")
    tau_hat = math.sqrt(max(fit_c["s"] ** 2 - v_c, 0.0)) if fit_c["applied"] else 0.0
    vol_int = bool(fit_c["applied"] and tau_hat > 0)
    if vol_int and gate > 0:
        vol_int = bool(math.log(fit_c["s"]) - 0.5 * math.log(v_c) > gate * se_c)
    # spread of the log SD used for the posterior Pi (level coordinate)
    if mix == "same":
        tau_mix = tau_hat if vol_int else 0.0
    elif mix == "hat":
        tau_mix = tau_hat
    elif mix == "upper":
        tau_mix = math.sqrt(max(fit_c["s"] ** 2 * math.exp(2.0 * z_upper * se_c) - v_c, 0.0)) if fit_c["applied"] else 0.0
    else:
        raise ValueError(mix)
    if "c" in override:
        vol_int = override["c"][1] > 0
        tau_hat = tau_mix = override["c"][1] * k_c
    out = np.c_[level, scale]
    mu_c = override["c"][0] if "c" in override else (fit_c["mu"] if fit_c["applied"] else 0.0)
    prelim = {"c": {"applied": bool(fit_c["applied"]), "mu": fit_c["mu"], "s": fit_c["s"], "integrated": vol_int, "tau": tau_hat if vol_int else 0.0,
                    "noise": v_c, "tau_mix": tau_mix}}
    if vol_int:
        lower, upper = integrate_tails(vol_pivot, linear[:, 1], slope_c / k_c, mu_c, tau_hat)
        out[:, 1] = two_tail(lower, upper)
    mix_active = tau_mix > 0
    if mix_active:
        # ---- step 3: posterior of the log SD ----
        tau_c = tau_mix
        sd_lik = k_c / np.where(np.isfinite(slope_c) & (slope_c > 1e-3 * k_c), slope_c, k_c)       # of the linear score, score units
        w = tau_c**2 / (tau_c**2 + sd_lik**2)
        centre = mu_c + w * (linear[:, 1] - mu_c)
        delta = centre[:, None] + (np.sqrt(w) * sd_lik)[:, None] * NODES_[None, :]                 # patients by nodes
        z0 = vol_pivot(delta)
        dz = (vol_pivot(delta - NODE_STEP) - vol_pivot(delta + NODE_STEP)) / (2.0 * NODE_STEP)
        logw = -0.5 * ((delta - mu_c) / tau_c) ** 2 - 0.5 * z0**2 + np.log(np.maximum(dz, 0.0) + 1e-300)
        logw -= logw.max(axis=1, keepdims=True)
        post_w = np.exp(logw)
        post_w /= post_w.sum(axis=1, keepdims=True)
        shrink = np.exp(-delta / k_c)                                                             # exp(-c) at the nodes
    else:
        post_w, shrink = np.ones((m, 1)), np.ones((m, 1))
    # ---- step 4: level law ----
    fit_a = fit_reference(linear[:, 0])
    ok_slope = np.isfinite(slope_d) & (slope_d > 1e-3 * rho_a)
    unit_slope = np.where(ok_slope, slope_d, rho_a) / (rho_a * unit)     # slope of the level pivot in the linear score
    noise = (post_w / (unit_slope[:, None] * shrink) ** 2).sum(axis=1)       # E_Pi of the noise variance of the linear level score
    prelim["a"] = {"applied": bool(fit_a["applied"]), "mu": fit_a["mu"], "s": fit_a["s"], "integrated": False, "tau": 0.0, "noise": float("nan")}
    tau_a = 0.0
    if fit_a["applied"]:
        inside = (linear[:, 0] >= fit_a["lo"]) & (linear[:, 0] <= fit_a["hi"]) & np.isfinite(noise)
        if mix_active:                                                 # typical patients: inside both fitted windows
            inside &= (linear[:, 1] >= fit_c["lo"]) & (linear[:, 1] <= fit_c["hi"])
        v = float(np.mean(noise[inside])) if inside.any() else 1.0
        prelim["a"]["noise"] = v
        tau_a = math.sqrt(max(fit_a["s"] ** 2 - v, 0.0))
        if tau_a > 0 and gate > 0 and not (math.log(fit_a["s"]) - 0.5 * math.log(v) > gate * math.sqrt(fit_a["v_log_s"])):
            tau_a = 0.0
        prelim["a"].update(tau=tau_a, integrated=tau_a > 0)
    if "a" in override:
        tau_a = override["a"][1] * rho_a
        fit_a = dict(fit_a, mu=override["a"][0])
        prelim["a"].update(tau=tau_a, integrated=tau_a > 0)
    # ---- step 5: level coordinate ----
    # ---- dependence between the level and the log SD of typical patients (conditional level law) ----
    r_ac, gamma = 0.0, 0.0
    if joint and mix_active and tau_a > 0 and fit_c["applied"] and fit_a["applied"]:
        dep = rr.fit_reference_regression(linear[:, 0], linear[:, 1], fit_c)
        if dep["applied"] and dep["beta"] ** 2 > gate**2 * float(dep["covariance"][1, 1]):
            r_ac = float(np.clip(dep["beta"] * fit_c["s"] / (tau_a * tau_mix), -R_MAX, R_MAX))
            gamma = r_ac * tau_a / tau_mix
    tau_cond = tau_a * math.sqrt(1.0 - r_ac**2)
    prelim["a"].update(r=r_ac, gamma=gamma)
    if tau_a > 0 or mix_active:
        mu_a = fit_a["mu"] if tau_a > 0 else 0.0
        lower, upper = np.zeros(m), np.zeros(m)
        if mix_active:
            centre_shrink = (post_w * shrink).sum(axis=1)
            d_own = pv.level_root_at(X0, Wbar, centre_shrink)
        else:
            d_own = d
        for j in range(shrink.shape[1]):
            sj = shrink[:, j]
            pivot = lambda DELTA, sj=sj: pv.level(X0, Wbar, DELTA / (rho_a * unit[:, None]), sj)
            mu_j = mu_a + gamma * (delta[:, j] - mu_c) if gamma != 0.0 else mu_a
            lo_j, up_j = integrate_tails(pivot, rho_a * unit * d_own, unit_slope * sj, mu_j, tau_cond)
            lower += post_w[:, j] * lo_j
            upper += post_w[:, j] * up_j
        out[:, 0] = two_tail(lower, upper)
    info = {"prelim": prelim, "rho_a": rho_a, "k_c": k_c}
    if details:
        info.update(linear=linear, first=np.c_[level, scale], d=d, c=c, n_cal=n_cal, slope_d=slope_d, slope_c=slope_c,
                    post_w=post_w, shrink=shrink, noise=noise)
    return out[:n_cal], out[n_cal:], info
