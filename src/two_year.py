"""Baseline and extension of the excluded block.

Baseline (A): F = {f2, f3}. Extension (B): F = {f2, f3, z}, with z the two-year note future
taken with the opposite sign. Pooled ratio-of-sums estimator on standardised contracts,
year-block bootstrap with common draws, Wald test of the rank-one restriction, Holm adjustment.
"""
import numpy as np
import pandas as pd
from scipy import stats

from . import core as C

SEED, B = C.SEED, C.B
CELLS = C.CELLS
COLS4 = ["r_e", "r_b", "df2", "df"]
COLS5 = COLS4 + ["z"]


def mom(S, F):
    """
    Pooled ratio-of-sums estimator over the pairs of standardised contracts in F.

    Args:
        S: 5x5 covariance in the order (e, b, f2, f3, z)
        F: indices of the contracts, [2, 3] for the baseline or [2, 3, 4] for the extension

    Returns:
        dict with k (symmetrised), k_con (restricted), eta, eta_unc, lo, hi, ok, the sum of
        the correlations between contracts and the standardised tetrads
    """
    e, b = 0, 1
    sd = np.sqrt(np.diag(S))
    s = lambda y, j: S[y, j] / sd[j]
    rho = lambda j, l: S[j, l] / (sd[j] * sd[l])
    pairs = [(F[i], F[m]) for i in range(len(F)) for m in range(i + 1, len(F))]
    den = sum(rho(j, l) for j, l in pairs)
    pe2 = sum(s(e, j) * s(e, l) for j, l in pairs) / den
    pb2 = sum(s(b, j) * s(b, l) for j, l in pairs) / den
    unc = sum(s(e, j) * s(b, l) + s(e, l) * s(b, j) for j, l in pairs) / (2 * den)
    con = np.sign(unc) * np.sqrt(pe2 * pb2) if pe2 * pb2 > 0 else np.nan
    Re, Rb = S[e, e] - pe2, S[b, b] - pb2
    k_unc, k_con = S[e, b] - unc, S[e, b] - con
    ok = bool(Re > 0 and Rb > 0 and np.isfinite(k_con) and k_con != 0)
    eta = k_con / np.sqrt(Re * Rb) if (Re > 0 and Rb > 0) else np.nan
    ok = ok and abs(eta) <= 1
    tau = lambda j, l: s(e, j) * s(b, l) - s(e, l) * s(b, j)
    out = dict(k=k_unc, k_con=k_con, eta=eta, eta_unc=k_unc / np.sqrt(Re * Rb) if (Re > 0 and Rb > 0) else np.nan,
               lo=abs(k_con) / Rb if ok else np.nan, hi=Re / abs(k_con) if ok else np.nan, ok=ok,
               sumrho=den, rho23=rho(2, 3), tau23=tau(2, 3))
    if 4 in F:
        out.update(rho2z=rho(2, 4), rho3z=rho(3, 4), tau2z=tau(2, 4), tau3z=tau(3, 4))
    return out


def cell(p, t, r, zlb=None):
    """
    Events of a cell with all five series.

    Args:
        p: sample from estimates.load_sample
        t, r: class of announcement and regime
        zlb: True, False or None for the whole cell

    Returns:
        (ids, rows by event id, calendar year by event id)
    """
    ev = p[(p.type == t) & (p.regime == r) & p.event & p[COLS5].notna().all(axis=1)]
    if zlb is not None:
        ev = ev[ev.center.map(C.is_zlb) == zlb]
    ids = np.array(sorted(ev.eid.unique()))
    X = {i: ev.loc[ev.eid == i, COLS5].values for i in ids}
    yrs = {i: ev.loc[ev.eid == i, "center"].iloc[0].year for i in ids}
    return ids, X, yrs


def boot_ab(ids, X, yrs):
    """Year-block bootstrap with the same draws for baseline and extension."""
    rng = np.random.default_rng(SEED)
    yy = np.array([yrs[i] for i in ids])
    uy = np.unique(yy)
    by = {y: ids[yy == y] for y in uy}
    rows = []
    for _ in range(B):
        draw = rng.choice(uy, len(uy), replace=True)
        s = np.concatenate([by[y] for y in draw])
        try:
            S = C.cov(np.vstack([X[i] for i in s]))
            a, b = mom(S, [2, 3]), mom(S, [2, 3, 4])
        except Exception:
            rows.append({})
            continue
        row = {}
        for tag, m in (("A", a), ("B", b)):
            row[f"k_{tag}"] = m["k"]
            row[f"loglo_{tag}"] = np.log(m["lo"]) if m["ok"] else np.nan
            row[f"loghi_{tag}"] = np.log(m["hi"]) if m["ok"] else np.nan
            row[f"sumrho_{tag}"] = m["sumrho"]
        row.update(rho23=b["rho23"], rho2z=b["rho2z"], rho3z=b["rho3z"],
                   tau2z=b["tau2z"], tau3z=b["tau3z"], d=b["k"] - a["k"])
        rows.append(row)
    return pd.DataFrame(rows), len(uy)


def ci(x):
    """Percentile interval at 95%."""
    x = pd.Series(x).dropna()
    return (float(x.quantile(0.025)), float(x.quantile(0.975))) if len(x) else (np.nan, np.nan)


def summarize(ids, X, yrs):
    """
    Point estimates and year-block bootstrap for one cell, baseline and extension.

    Args:
        ids, X, yrs: output of cell

    Returns:
        dict with, for each version, k, t, robust t, p values, the set, and for the pair the
        paired difference d and the Wald statistic of the two tetrads that involve z
    """
    S = C.cov(np.vstack([X[i] for i in ids]))
    pt = {"A": mom(S, [2, 3]), "B": mom(S, [2, 3, 4])}
    bs, G = boot_ab(ids, X, yrs)
    rec = dict(N=len(ids), G=G)
    for tag in ["A", "B"]:
        m, kb = pt[tag], bs[f"k_{tag}"].dropna()
        se = kb.std(ddof=1)
        se_r = (kb.quantile(0.75) - kb.quantile(0.25)) / 1.349
        tt = m["k"] / se
        rec.update({f"k_{tag}": m["k"], f"t_{tag}": tt, f"t_rob_{tag}": m["k"] / se_r,
                    f"p_tG1_{tag}": 2 * stats.t.sf(abs(tt), G - 1),
                    f"p_norm_{tag}": 2 * stats.norm.sf(abs(tt)),
                    f"eta_{tag}": m["eta"], f"admissible_{tag}": m["ok"],
                    f"discarded_{tag}": int(bs[f"loglo_{tag}"].isna().sum())})
        lo_ci = ci(bs[f"sumrho_{tag}"])
        rec[f"sumrho_{tag}"] = m["sumrho"]
        rec[f"sumrho_ci_{tag}"] = lo_ci
        rec[f"weak_{tag}"] = bool(lo_ci[0] <= 0 <= lo_ci[1])
        if m["ok"]:
            sg = np.sign(m["k_con"])
            rec[f"set_{tag}"] = tuple(sorted([sg * m["lo"], sg * m["hi"]]))
            sl, sh = bs[f"loglo_{tag}"].std(ddof=1), bs[f"loghi_{tag}"].std(ddof=1)
            if np.isfinite(sl) and np.isfinite(sh) and sl > 0 and sh > 0:
                a_, b_ = C.im_interval(m["lo"], m["hi"], sl, sh)
                rec[f"ci_{tag}"] = (min(sg * a_, sg * b_), max(sg * a_, sg * b_))
    b = pt["B"]
    for key in ["rho23", "rho2z", "rho3z"]:
        rec[key] = b[key]
        rec[key + "_ci"] = ci(bs[key])
    tau = np.array([b["tau2z"], b["tau3z"]])
    V = bs[["tau2z", "tau3z"]].dropna().cov().values
    W = float(tau @ np.linalg.solve(V, tau))
    rec.update(tau2z=b["tau2z"], tau3z=b["tau3z"], tau23=b["tau23"], W=W,
               p_W_F=float(stats.f.sf((G - 2) / (2 * (G - 1)) * W, 2, G - 2)) if G >= 3 else np.nan,
               p_W_chi2=float(stats.chi2.sf(W, 2)))
    d = b["k"] - pt["A"]["k"]
    rec.update(d=d, t_d=d / bs["d"].dropna().std(ddof=1))
    return rec


def holm(p):
    """Holm-adjusted p values, in the order of the input."""
    p = np.asarray(p, float)
    o = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    rm = 0.0
    for rank, i in enumerate(o):
        rm = max(rm, (m - rank) * p[i])
        adj[i] = min(1.0, rm)
    return adj
