"""Tail calibration of patient-studentised Hotelling scores on (v, |v|^p) (Supplementary Section S4).
Prints actual/nominal tail ratios for chi-square(2) and F(2, n-2) calibration; the output is stored in
simulations/results/studentized_tails.txt."""
import numpy as np
from scipy import stats, special
rng = np.random.default_rng(1)
def kap(p, law):
    if law == "gauss": return 2**(p/2)*special.gamma((p+1)/2)/np.sqrt(np.pi)
    x = rng.standard_t(5, 4_000_000)*np.sqrt(3/5); return np.mean(np.abs(x)**p)
# Gaussian efficiency of |eta|^p scale estimator
for p in (2, 1, 2/3, 0.5):
    m1 = kap(p, "gauss"); m2 = kap(2*p, "gauss")
    eff = 0.5/((m2 - m1**2)/(p**2*m1**2)); print(f"p={p:.3f} Gaussian scale efficiency {eff:.3f}")
def hot(v, p, k):
    X = np.stack([v, np.abs(v)**p - k], -1)           # (B, n, 2)
    xb = X.mean(1); Xc = X - xb[:, None, :]
    S = np.einsum('bni,bnj->bij', Xc, Xc)/X.shape[1]
    Si = np.linalg.inv(S)
    return X.shape[1]*np.einsum('bi,bij,bj->b', xb, Si, xb)
levels = np.array([1e-2, 1e-3, 1e-4])
for law in ("gauss", "t5"):
    for p in (1, 2/3):
        k = kap(p, law)
        for n in (50, 100, 200, 500):
            B = int(4e7//n); T2 = np.concatenate([hot(
                (rng.standard_normal((min(B,200000), n)) if law=="gauss" else rng.standard_t(5,(min(B,200000), n))*np.sqrt(3/5)), p, k)
                for _ in range(max(1, B//200000))])
            chi = [np.mean(T2 > -2*np.log(u))/u for u in levels]
            Fq = [np.mean(T2*(n-2)/(2*(n-1)) > stats.f.isf(u, 2, n-2))/u for u in levels]
            print(f"{law:5s} p={p:.2f} n={n:4d} B={T2.size:8d} chi2 ratio@{levels} {np.round(chi,2)}  F ratio {np.round(Fq,2)}", flush=True)
