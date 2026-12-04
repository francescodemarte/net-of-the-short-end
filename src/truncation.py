"""What a rate component built from the short end captures (Table B2 of the paper).

b_e: heteroskedasticity estimate of the response of equity to the third federal funds
contract, event against control windows. coef: OLS slope, in the event windows, of the
truncated rate component of equity on the same contract.
"""
import numpy as np
import pandas as pd

from . import paths
from . import two_year as AB

DP_BAR, NH = -3.85, 100
RHO = 1.0 / (1.0 + np.exp(DP_BAR))
SEED, B = 20260911, 1000


def truncated_component(df1, df2, df3):
    """
    Rate component of the equity log price truncated at the observed contracts.

    Args:
        df1, df2, df3: changes in the implied rates of the first three contracts (df1 may be missing)

    Returns:
        minus the discounted sum of the observed changes
    """
    v = np.array([df1, df2, df3]) if np.isfinite(df1) else np.array([df2, df3])
    full = np.zeros(NH)
    full[:len(v)] = v
    return float(-np.dot(RHO ** np.arange(NH, dtype=float), full))


def load_ff1():
    """One-minute prices of the first federal funds contract."""
    d = pd.read_csv(paths.RAW / "FFc1_1min.csv", usecols=["Datetime_UTC", "PX_LAST"])
    return pd.Series(d.PX_LAST.values, index=pd.to_datetime(d.Datetime_UTC, utc=True)).sort_index()


def rate_change(prices, t):
    """Change in the implied rate over the window centred at t, in percentage points."""
    lo, hi = t - pd.Timedelta(minutes=15), t + pd.Timedelta(minutes=15)
    w = prices.loc[lo:hi]
    pre, post = w.loc[lo:lo + pd.Timedelta(minutes=5)], w.loc[hi - pd.Timedelta(minutes=5):hi]
    if len(pre) < 2 or len(post) < 2:
        return np.nan
    return -(float(post.median()) - float(pre.median()))


def rigobon(y_ev, x_ev, y_ct, x_ct):
    """Heteroskedasticity estimator of the slope of y on x, event against control windows."""
    dvar = np.var(x_ev, ddof=1) - np.var(x_ct, ddof=1)
    return (np.cov(y_ev, x_ev)[0, 1] - np.cov(y_ct, x_ct)[0, 1]) / dvar if dvar else np.nan


def _b_e(sub):
    ev, ct = sub[sub.event], sub[~sub.event]
    return rigobon(ev.r_e.values, ev.df3.values, ct.r_e.values, ct.df3.values)


def _boot_b_e(sub, rng):
    eids = sub.eid.unique()
    idx = {e: np.flatnonzero((sub.eid == e).values) for e in eids}
    draws = []
    for _ in range(B):
        d = rng.choice(eids, size=len(eids), replace=True)
        s2 = sub.iloc[np.concatenate([idx[e] for e in d])]
        if s2.event.sum() < 20 or (~s2.event).sum() < 20:
            continue
        draws.append(_b_e(s2))
    return np.round(np.nanpercentile(np.array(draws, dtype=float), [2.5, 97.5]), 3).tolist()


def table(p):
    """
    Response of equity and truncated component by class of announcement.

    Args:
        p: sample from estimates.load_sample

    Returns:
        DataFrame indexed by class with b_e, its interval (events resampled with their
        controls), the slope of the truncated component and their ratio where b_e differs from zero
    """
    keep = p[p.event & p[AB.COLS5].notna().all(axis=1)][["type", "eid"]].drop_duplicates()
    q = p.merge(keep, on=["type", "eid"]).copy()
    ff1 = load_ff1()
    q["df1"] = [rate_change(ff1, t) for t in q.center]
    q["trunc"] = [truncated_component(a, b, c) if np.isfinite(b) and np.isfinite(c) else np.nan
                  for a, b, c in zip(q.df1, q.df2, q.df)]
    q = q.rename(columns={"df": "df3"})
    rng = np.random.default_rng(SEED)
    rows = {}
    for t in ["FOMC", "CPI", "NFP"]:
        sub = q[q.type == t].dropna(subset=["r_e", "r_b", "df3"])
        ev = sub[sub.event]
        b_e, lo_hi = _b_e(sub), _boot_b_e(sub, rng)
        coef = np.cov(ev.trunc.values, ev.df3.values)[0, 1] / np.var(ev.df3.values, ddof=1)
        defined = not (lo_hi[0] <= 0 <= lo_hi[1])
        rows[t] = dict(N_events=int(sub.event.sum()), N_controls=int((~sub.event).sum()), b_e=b_e,
                       b_e_ci=tuple(lo_hi), coef_trunc=coef, share=coef / b_e if defined else np.nan,
                       events_with_FF1=int(ev.df1.notna().sum()))
    return pd.DataFrame(rows).T.rename_axis("type").reset_index()
