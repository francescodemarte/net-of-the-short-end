"""Shares of variance attributed to the rate-active source and the tetrad test, with the
bootstrap that resamples announcements (estimates.py also resamples calendar years).
"""
import numpy as np
from scipy import stats

from . import core as C

SEED, B = C.SEED, C.B


def tet_stats(S):
    """
    Tetrad of the cross block of a 4x4 covariance in the order (e, b, f2, f3).

    Returns:
        (ratio of the symmetrised to the restricted product, tetrad, squared second singular
        value of the 2x2 cross block, cross block)
    """
    e, b, f2, f3 = 0, 1, 2, 3
    tau = S[e, f2] * S[b, f3] - S[e, f3] * S[b, f2]
    M = S[np.ix_([e, b], [f2, f3])]
    s = np.linalg.svd(M, compute_uv=False)
    pe2 = S[e, f2] * S[e, f3] / S[f2, f3]
    pb2 = S[b, f2] * S[b, f3] / S[f2, f3]
    pepb = (S[e, f2] * S[b, f3] + S[e, f3] * S[b, f2]) / (2 * S[f2, f3])
    chi = pepb / np.sqrt(abs(pe2 * pb2)) if pe2 * pb2 != 0 else np.nan
    return chi, tau, s[1] ** 2, M


def tetrad_test(X, seed=SEED):
    """
    t statistic of the tetrad and recentred bootstrap p value of rank one.

    Args:
        X: event windows, columns (e, b, f2, f3)
        seed: seed of the bootstrap that resamples announcements

    Returns:
        dict with chi, tau, t_tau, p_norm, p_boot
    """
    S = C.cov(X)
    chi, tau, stat, M = tet_stats(S)
    u, s, vt = np.linalg.svd(M)
    M1 = s[0] * np.outer(u[:, 0], vt[0])
    rng = np.random.default_rng(seed)
    n = len(X)
    taus, recs = [], []
    for _ in range(B):
        Sb = C.cov(X[rng.integers(0, n, n)])
        taus.append(tet_stats(Sb)[1])
        Mb = Sb[np.ix_([0, 1], [2, 3])] - M + M1
        recs.append(np.linalg.svd(Mb, compute_uv=False)[1] ** 2)
    se = np.std(taus, ddof=1)
    return dict(chi=chi, tau=tau, t_tau=tau / se, p_norm=2 * stats.norm.sf(abs(tau / se)),
                p_boot=float(np.mean(np.array(recs) >= stat)))


def shares(X, seed=SEED):
    """
    Shares of variance attributed to the rate-active source, without the sign constraint.

    Args:
        X: event windows, columns (e, b, f2, f3)
        seed: seed of the bootstrap that resamples announcements

    Returns:
        dict with the two shares and their percentile intervals, k over the raw covariance,
        t statistics of the four cross moments, share of draws with a non-positive triad
    """
    def f(S):
        e, b, f2, f3 = 0, 1, 2, 3
        pe2 = S[e, f2] * S[e, f3] / S[f2, f3]
        pb2 = S[b, f2] * S[b, f3] / S[f2, f3]
        k = C.moments(S, "unc")["k"]
        return np.array([pe2 / S[e, e], pb2 / S[b, b], k / S[e, b],
                         S[e, f2], S[e, f3], S[b, f2], S[b, f3], pe2])
    pt = f(C.cov(X))
    rng = np.random.default_rng(seed)
    n = len(X)
    bs = np.array([f(C.cov(X[rng.integers(0, n, n)])) for _ in range(B)])
    ci = lambda j: tuple(np.nanpercentile(bs[:, j], [2.5, 97.5]))
    sd = np.nanstd(bs, axis=0, ddof=1)
    return dict(share_e=pt[0], share_e_ci=ci(0), share_b=pt[1], share_b_ci=ci(1), k_over_sigeb=pt[2],
                t_ef2=pt[3] / sd[3], t_ef3=pt[4] / sd[4], t_bf2=pt[5] / sd[5], t_bf3=pt[6] / sd[6],
                draws_pe2_nonpos=float(np.mean(bs[:, 7] <= 0)))
