"""Event and control windows from one-minute prices and the public calendars.

Windows: fifteen minutes on each side of the release, medians of the first and last five
minutes. Controls: same time of day in the preceding sessions. Regime: sign of the rolling
correlation of daily equity and bond returns, lagged one session.
"""
import numpy as np
import pandas as pd

from . import paths
from . import windows as win

HALF_MIN, EDGE_MIN = win.HALF_MIN, win.EDGE_MIN
ET = "America/New_York"
COLS = ["r_e", "r_b", "df2", "df"]


def is_jobless_thursday(center):
    loc = center.tz_convert(ET)
    return loc.weekday() == 3 and loc.hour == 8 and loc.minute == 30


def build_calendar_reject(event_centers, contaminant_centers=None):
    ev, cont = set(event_centers), set(contaminant_centers or [])
    return lambda c: (c in ev) or (c in cont) or is_jobless_thursday(c)


def load_prices(fname):
    """One-minute prices from data/raw."""
    df = pd.read_csv(paths.RAW / fname, usecols=["Datetime_UTC", "PX_LAST"])
    return pd.Series(df["PX_LAST"].values, index=pd.to_datetime(df["Datetime_UTC"], utc=True)).sort_index()


def window_medians(prices, t):
    lo, hi = t - pd.Timedelta(minutes=HALF_MIN), t + pd.Timedelta(minutes=HALF_MIN)
    w = prices.loc[lo:hi]
    pre = w.loc[lo: lo + pd.Timedelta(minutes=EDGE_MIN)]
    post = w.loc[hi - pd.Timedelta(minutes=EDGE_MIN): hi]
    if len(pre) < 2 or len(post) < 2:
        return np.nan, np.nan
    return float(pre.median()), float(post.median())


def logret_pct(prices, t):
    r = win.extract_window(prices, t, half_min=HALF_MIN, edge_min=EDGE_MIN)
    return np.nan if r is None else 100.0 * float(r)


def dff_pp(prices, t):
    pre, post = window_medians(prices, t)
    return -(post - pre) if np.isfinite(pre) and np.isfinite(post) else np.nan


def build_panel(ev, px, reject):
    """
    Windows of every event and of its controls.

    Args:
        ev: events with type, event_utc, regime
        px: dict of price series (ES, TY, FF2, FF3)
        reject: function that says whether a candidate control centre is excluded

    Returns:
        DataFrame with eid, type, regime, center, event, r_e, r_b, df2, df
    """
    rows = []
    for i, e in ev.iterrows():
        centers = [(e.event_utc, True)]
        ctr = win.control_window_centers(e.event_utc, ET, reject=reject)
        centers += [(pd.Timestamp(c), False) for c in ctr]
        for c, is_event in centers:
            rows.append({"eid": i, "type": e.type, "regime": e.regime, "center": c, "event": is_event,
                         "r_e": logret_pct(px["ES"], c), "r_b": logret_pct(px["TY"], c),
                         "df2": dff_pp(px["FF2"], c), "df": dff_pp(px["FF3"], c)})
    p = pd.DataFrame(rows)
    return p.dropna(subset=["r_e", "r_b", "df", "df2"]).reset_index(drop=True)


def calendar():
    """FOMC statements and press conferences, CPI and employment releases, in New York time."""
    f = pd.read_csv(paths.CALENDAR / "fomc_calendar.csv")
    out = [{"type": "FOMC", "sub": s, "et": pd.Timestamp(t, tz=ET)} for s, t in zip(f["sub"], f["time_et"])]
    for typ, fname in (("NFP", "nfp_release_dates.csv"), ("CPI", "cpi_release_dates.csv")):
        for d in pd.read_csv(paths.CALENDAR / fname)["date"]:
            out.append({"type": typ, "sub": "release", "et": pd.Timestamp(f"{d} 08:30", tz=ET)})
    m = pd.DataFrame(out)
    m["event_utc"] = m.et.dt.tz_convert("UTC")
    return m


def assign(ev, day_lab, rs_full, rs_clean):
    """
    Regime of each event: the stored label where one exists, otherwise recomputed.

    A day without a stored label is left out if the regime is not defined or if it changes
    when days with anomalous daily returns are removed from the rolling correlation.

    Args:
        ev: calendar with et and event_utc
        day_lab: dict from date to stored label
        rs_full, rs_clean: regime series with and without the anomalous days

    Returns:
        calendar with regime, regime_source, no_regime, not_robust
    """
    ev = ev.copy()
    ev["day"] = ev.et.dt.date
    full = win.assign_regime(ev.event_utc, rs_full)
    clean = win.assign_regime(ev.event_utc, rs_clean)
    ev["regime_source"] = ["stored" if d in day_lab else "recomputed" for d in ev.day]
    ev["regime"] = [day_lab.get(d, lf) for d, lf in zip(ev.day, full)]
    new = ev.regime_source.values == "recomputed"
    ev["no_regime"] = new & pd.isna(full)
    ev["not_robust"] = new & ~pd.isna(full) & (pd.Series(full).fillna("x").values != pd.Series(clean).fillna("x").values)
    return ev


def build():
    """
    Build data/processed/panel.csv and the list of window centres for the two-year future.

    Returns:
        dict with the flow of the sample by class
    """
    px = {"ES": load_prices("ESc1_1min.csv"), "TY": load_prices("TYc1_1min.csv"),
          "FF2": load_prices("FFc2_1min.csv"), "FF3": load_prices("FFc3_1min.csv")}
    contam = list(pd.to_datetime(pd.read_csv(paths.CALENDAR / "other_scheduled_events.csv")["center_utc"], utc=True))
    lab = pd.read_csv(paths.CALENDAR / "regime_labels.csv")
    day_lab = dict(zip(pd.to_datetime(lab["day"]).dt.date, lab["regime"]))

    re = win.daily_log_returns(px["ES"]).rename("eq")
    rb = win.daily_log_returns(px["TY"]).rename("bond")
    daily = pd.concat([re, rb], axis=1).dropna()
    anom = daily[(daily["bond"].abs() > 0.025) | (daily["eq"].abs() > 0.08)].index
    rs_full = win.rolling_sign_regime(daily, "eq", "bond")
    rs_clean = win.rolling_sign_regime(daily.drop(anom), "eq", "bond")

    cal = assign(calendar(), day_lab, rs_full, rs_clean)
    ok = cal[~cal.no_regime & ~cal.not_robust].dropna(subset=["regime"]).reset_index(drop=True)
    p = build_panel(ok[["type", "event_utc", "regime"]], px, build_calendar_reject(ok.event_utc, contam))
    paths.PROCESSED.mkdir(parents=True, exist_ok=True)
    p.to_csv(paths.PROCESSED / "panel.csv", index=False)

    g = p.groupby("center")
    cen = pd.DataFrame({"center_utc": g.r_b.first().index.strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "is_event": g.event.max().values, "r_b": g.r_b.first().values})
    cen.to_csv(paths.PROCESSED / "centres.csv", index=False, float_format="%.17g")

    flow, pe = {}, p[p.event]
    for t in ("FOMC", "CPI", "NFP"):
        c, k = cal[cal.type == t], ok[ok.type == t]
        n = int((pe.type == t).sum())
        flow[t] = dict(calendar=int(len(c)), no_regime=int(c.no_regime.sum()), not_robust=int(c.not_robust.sum()),
                       missing_price=int(len(k) - n), four_series=n,
                       controls=int(((p.type == t) & ~p.event).sum()))
    return flow
