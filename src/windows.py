"""Event windows, control windows and the regime of the equity-bond correlation.

Window: log return between the medians of the first and of the last `edge_min` minutes of
the interval of `half_min` minutes on each side of the centre. Controls: same local time
in the preceding weekdays. Regime: sign of the rolling correlation of daily returns,
lagged one session so that it uses information available before the release.
"""
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

HALF_MIN, EDGE_MIN = 15, 5
K_TARGET, K_MIN, K_MAX, LOOKBACK = 5, 3, 10, 10
REGIME_WINDOW, REGIME_LAG = 63, 1
_UTC = ZoneInfo("UTC")


def extract_window(prices, t_center, half_min=HALF_MIN, edge_min=EDGE_MIN):
    """
    Log return over the window centred at t_center.

    Args:
        prices: one-minute prices indexed by UTC timestamp
        t_center: centre of the window
        half_min: minutes on each side
        edge_min: minutes used for the two medians

    Returns:
        log(post / pre), or None if an edge is empty or a price is not positive
    """
    t0 = t_center - pd.Timedelta(minutes=half_min)
    t1 = t_center + pd.Timedelta(minutes=half_min)
    w = prices.loc[t0:t1].dropna()
    if w.empty:
        return None
    pre_w = w.loc[t0:t0 + pd.Timedelta(minutes=edge_min)]
    post_w = w.loc[t1 - pd.Timedelta(minutes=edge_min):t1]
    if pre_w.empty or post_w.empty:
        return None
    pre, post = float(pre_w.median()), float(post_w.median())
    if not (pre > 0 and post > 0) or np.isnan(pre) or np.isnan(post):
        return None
    return float(np.log(post / pre))


def _same_local_time_utc(d, local_t, tz_name):
    aware = datetime.combine(d, local_t).replace(tzinfo=ZoneInfo(tz_name))
    return pd.Timestamp(aware.astimezone(_UTC))


def _preceding_weekdays(d, n):
    out, cur = [], pd.Timestamp(d)
    while len(out) < n:
        cur = cur - pd.Timedelta(days=1)
        if cur.dayofweek < 5:
            out.append(cur.date())
    return out


def control_window_centers(event_utc, tz_name, reject=None, k_target=K_TARGET, k_min=K_MIN,
                           k_max=K_MAX, lookback=LOOKBACK):
    """
    Centres of the control windows of one event.

    The k_target preceding weekdays at the same local time, without the centres that
    `reject` excludes. If fewer than k_min survive, the lookback is extended one day at a
    time up to `lookback` weekdays, until k_target centres are found.

    Args:
        event_utc: centre of the event window
        tz_name: time zone of the market
        reject: function of a centre that returns True if it must be left out

    Returns:
        list of UTC timestamps, most recent first
    """
    if reject is None:
        reject = lambda _t: False
    ev_local = event_utc.tz_convert(tz_name)
    local_t, ev_date = ev_local.time(), ev_local.date()
    collected = []
    for d in _preceding_weekdays(ev_date, k_target):
        c = _same_local_time_utc(d, local_t, tz_name)
        if not reject(c):
            collected.append(c)
    if len(collected) >= k_min:
        return collected[:k_max]
    for d in _preceding_weekdays(ev_date, lookback)[k_target:]:
        if len(collected) >= k_target or len(collected) >= k_max:
            break
        c = _same_local_time_utc(d, local_t, tz_name)
        if not reject(c):
            collected.append(c)
    return collected[:k_max]


def daily_log_returns(prices):
    """Daily log returns from the last price of each UTC date."""
    s = prices.sort_index()
    dates = s.index.tz_convert("UTC").tz_localize(None).normalize()
    close = s.groupby(dates).last()
    close.index.name = "date"
    return np.log(close / close.shift(1))


def rolling_sign_regime(daily, eq_col, bond_col, window=REGIME_WINDOW, lag=REGIME_LAG):
    """
    Regime by the sign of the rolling correlation of daily returns, lagged `lag` sessions.

    Args:
        daily: DataFrame of daily returns
        eq_col, bond_col: names of the two columns

    Returns:
        Series of "pos", "neg" or None, indexed by date
    """
    daily = daily.sort_index()
    corr_lag = daily[eq_col].rolling(window).corr(daily[bond_col]).shift(lag)
    return corr_lag.map(lambda x: None if pd.isna(x) else ("pos" if x > 0 else "neg"))


def assign_regime(event_times, regime):
    """
    Regime of each event: the last label dated on or before the day of the event.

    Args:
        event_times: UTC timestamps of the events
        regime: Series from rolling_sign_regime

    Returns:
        array of labels in the order of event_times
    """
    rs = regime.copy()
    rs.index = pd.to_datetime(rs.index).normalize()
    rs = rs.sort_index()
    rs = rs[~rs.index.duplicated(keep="last")]
    ev = pd.to_datetime(pd.Index(event_times))
    if ev.tz is not None:
        ev = ev.tz_convert("UTC").tz_localize(None)
    ev = ev.normalize()
    full = rs.reindex(rs.index.union(pd.Index(ev.unique()))).ffill()
    return full.loc[ev].values
