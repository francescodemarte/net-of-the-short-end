"""Identification by exclusion on a 4x4 covariance (equity, bond, f2, f3).

Triads of the one-factor model, purged block, Frisch set for beta*, and the
Imbens-Manski interval on log|beta*|.
"""
import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.optimize import brentq

B = 2000
SEED = 20261203
CELLS = [("NFP", "neg"), ("CPI", "neg"), ("FOMC", "neg"),
         ("CPI", "pos"), ("FOMC", "pos"), ("NFP", "pos")]
COLS = ["r_e", "r_b", "df2", "df"]
ESTIMATOR = "con"   # "unc": symmetrised mean of the triads; "con": restricted to rank one


def moments(S, estimator=None):
    """
    Purged block and Frisch set from a 4x4 covariance in the order (e, b, f2, f3).

    Args:
        S: covariance matrix
        estimator: "unc" (symmetrised) or "con" (restricted); default ESTIMATOR

    Returns:
        dict with k, Re, Rb, eta_s, lo, hi, ok, c_hat, sig_eb, scale
    """
    estimator = estimator or ESTIMATOR
    e, b, f2, f3 = 0, 1, 2, 3
    pe2 = S[e, f2] * S[e, f3] / S[f2, f3]
    pb2 = S[b, f2] * S[b, f3] / S[f2, f3]
    pepb = (S[e, f2] * S[b, f3] + S[e, f3] * S[b, f2]) / (2 * S[f2, f3])
    c_hat = pepb / np.sqrt(abs(pe2 * pb2)) if pe2 * pb2 != 0 else np.nan
    if estimator == "con":
        pepb = np.sign(pepb) * np.sqrt(pe2 * pb2) if pe2 * pb2 > 0 else np.nan
    Re, Rb, k = S[e, e] - pe2, S[b, b] - pb2, S[e, b] - pepb
    ok = (Re > 0) and (Rb > 0) and (k != 0)
    eta_s = k / np.sqrt(Re * Rb) if (Re > 0 and Rb > 0) else np.nan
    ok = ok and abs(eta_s) <= 1
    lo = abs(k) / Rb if ok else np.nan
    hi = Re / abs(k) if ok else np.nan
    if np.isnan(pepb):
        ok = False
    return dict(k=k, Re=Re, Rb=Rb, eta_s=eta_s, lo=lo, hi=hi, ok=ok, c_hat=c_hat,
                sig_eb=S[e, b], scale=np.sqrt(Re / Rb) if (Re > 0 and Rb > 0) else np.nan)


def cov(x):
    """Sample covariance with n - 1 in the denominator."""
    return np.cov(x, rowvar=False, ddof=1)


def im_interval(lo, hi, se_lo, se_hi, alpha=0.05):
    """
    Imbens-Manski interval on log|beta*|.

    Args:
        lo, hi: estimated endpoints of |beta*|
        se_lo, se_hi: standard errors of their logarithms
        alpha: level

    Returns:
        (lower, upper) on the original scale
    """
    L, U = np.log(lo), np.log(hi)
    D = U - L
    s = max(se_lo, se_hi)
    f = lambda c: norm.cdf(c + D / s) - norm.cdf(-c) - (1 - alpha)
    c = brentq(f, 0.0, 10.0)
    return np.exp(L - c * se_lo), np.exp(U + c * se_hi)


ZLB = [(pd.Timestamp("2008-12-16"), pd.Timestamp("2015-12-16")),
       (pd.Timestamp("2020-03-16"), pd.Timestamp("2022-03-16"))]


def is_zlb(ts):
    """True if the release falls in the years of the zero lower bound."""
    d = pd.Timestamp(ts.date())
    return any(a <= d <= b for a, b in ZLB)
