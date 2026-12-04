"""Windows of the two-year (ZT) and ten-year (ZN) Treasury note futures from Databento
GLBX.MDP3 BBO-1m quotes, at the centres written by panel.build.

Data extraction only; no estimate is computed here.

Rules:
  - contracts: outright ZT and ZN only (no calendar spreads);
  - contract of the day, chosen after all files have been read, whatever the split of the
    batch: by product and New York date, the outright with the highest median of
    (bid_sz_00 + ask_sz_00) between 07:00 and 17:00 New York time;
  - price: mid = (bid_px_00 + ask_px_00) / 2, kept only if bid > 0, ask > bid and
    ask - bid <= MAX_SPREAD;
  - window: windows.extract_window, the same used for the other series;
  - clock alignment: the shift k* of the Databento timestamps (in minutes, between -2
    and +2) is the one that maximises the correlation of the one-minute changes of the ZN
    mid with the ten-year future used in the sample, on the days of the centres; k* is
    applied to both ZT and ZN;
  - gate: the ten-year windows recomputed here from TYc1_1min.csv must coincide with
    r_b in the centres file (|difference| <= 1e-12). If the gate fails the script stops
    without writing zt_windows.csv.

Usage:
  python -m src.zt_windows --zip data/raw/databento/<batch>.zip
"""
import argparse
import io
import json
import re
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import zstandard
except ImportError:
    sys.exit("The zstandard package is missing: pip install zstandard")

from . import paths
from .windows import extract_window

ET = "America/New_York"
SEL_START, SEL_END = "07:00", "17:00"
OUTRIGHT = re.compile(r"^(ZT|ZN)[FGHJKMNQUVXZ]\d{1,2}$")
MAX_SPREAD = {"ZT": 0.125, "ZN": 0.25}
SHIFTS = [-2, -1, 0, 1, 2]
FFILL_LIMIT = 30
COLS = ["ts_recv", "bid_px_00", "ask_px_00", "bid_sz_00", "ask_sz_00", "symbol"]
GATE_TOL = 1e-12
CHUNK = 2_000_000


def ret_pct(prices, t):
    """Window return in percentage points, NaN if missing."""
    r = extract_window(prices, t)
    return np.nan if r is None else 100.0 * r


def parse_ts(s):
    """Databento timestamps (ISO 8601 or integers in ns) as a UTC DatetimeIndex."""
    if pd.api.types.is_numeric_dtype(s):
        return pd.to_datetime(s.astype("int64"), unit="ns", utc=True)
    try:
        return pd.to_datetime(s, utc=True, format="ISO8601")
    except (TypeError, ValueError):
        return pd.to_datetime(s, utc=True)


def iter_members(zip_path):
    """Generator of (name, DataFrame chunk) over the CSV files of the Databento batch."""
    zf = zipfile.ZipFile(zip_path)
    names = sorted(n for n in zf.namelist() if n.endswith(".csv.zst") or n.endswith(".csv"))
    if not names:
        sys.exit("No .csv.zst or .csv file in the zip. Content: %s" % zf.namelist()[:20])
    for n in names:
        raw = zf.open(n)
        if n.endswith(".zst"):
            stream = zstandard.ZstdDecompressor().stream_reader(raw)
        else:
            stream = raw
        text = io.TextIOWrapper(stream, encoding="utf-8")
        header = text.readline().strip().split(",")
        missing = [c for c in COLS if c not in header]
        if missing:
            sys.exit("Missing columns in %s: %s. Header: %s" % (n, missing, header))
        reader = pd.read_csv(text, names=header, usecols=COLS, chunksize=CHUNK,
                             dtype={"symbol": str}, low_memory=False)
        for ch in reader:
            yield n, ch
        text.close()
    zf.close()


def clean_chunk(ch, dates_utc):
    """Keep outrights, the dates of the centres, 07:00-17:00 New York time and valid quotes."""
    ch = ch[ch["symbol"].astype(str).str.match(OUTRIGHT)]
    if ch.empty:
        return None
    ts_raw = ch["ts_recv"]
    if not pd.api.types.is_numeric_dtype(ts_raw):
        ch = ch[ts_raw.str[:10].isin(dates_utc)]
        if ch.empty:
            return None
    ts = parse_ts(ch["ts_recv"])
    ch = ch.assign(ts=ts)
    ch = ch[ch["ts"].dt.strftime("%Y-%m-%d").isin(dates_utc)]
    if ch.empty:
        return None
    et = ch["ts"].dt.tz_convert(ET)
    hm = et.dt.strftime("%H:%M")
    ch = ch[(hm >= SEL_START) & (hm <= SEL_END)].copy()
    if ch.empty:
        return None
    ch["date_et"] = et.loc[ch.index].dt.strftime("%Y-%m-%d").values
    for c in ["bid_px_00", "ask_px_00", "bid_sz_00", "ask_sz_00"]:
        ch[c] = pd.to_numeric(ch[c], errors="coerce")
    med = ch["bid_px_00"].median()
    if med > 1e5:  # integer prices in units of 1e-9 (pretty_px off)
        ch["bid_px_00"] = ch["bid_px_00"] / 1e9
        ch["ask_px_00"] = ch["ask_px_00"] / 1e9
    ch["prod"] = ch["symbol"].str[:2]
    ch["depth"] = ch["bid_sz_00"] + ch["ask_sz_00"]
    return ch[["ts", "date_et", "prod", "symbol", "bid_px_00", "ask_px_00", "depth"]]


def front_series(day):
    """
    Contract of the day and its one-minute mid for one product and date.

    Args:
        day: rows of one product and one New York date

    Returns:
        (symbol, mid indexed by UTC minute, number of valid rows)
    """
    sym = day.groupby("symbol")["depth"].median().idxmax()
    d = day[day["symbol"] == sym]
    prod = sym[:2]
    ok = (d["bid_px_00"] > 0) & (d["ask_px_00"] > d["bid_px_00"]) & \
         ((d["ask_px_00"] - d["bid_px_00"]) <= MAX_SPREAD[prod])
    d = d[ok]
    mid = (d["bid_px_00"] + d["ask_px_00"]) / 2.0
    idx = pd.DatetimeIndex(d["ts"]).floor("min")
    s = pd.Series(mid.values, index=idx)
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return sym, s, int(ok.sum())


def load_fronts(zip_path, dates_utc, log):
    """
    Read the batch.

    Rows are accumulated by (product, date, symbol) over all files and the contract is
    chosen only at the end, so the result does not depend on how the batch is split.

    Args:
        zip_path: Databento batch
        dates_utc: UTC dates of the centres
        log: function that records a line

    Returns:
        {(product, New York date): (symbol, mid series, number of valid rows)}
    """
    store = {}
    n_rows, n_files, cur_month = 0, 0, None
    seen = set()
    for name, ch in iter_members(zip_path):
        if name not in seen:
            seen.add(name)
            n_files += 1
            m = re.search(r"(\d{6})\d{2}", name)
            month = m.group(1) if m else name
            if month != cur_month:
                cur_month = month
                log("  month %s (files read so far: %d)" % (month, n_files))
        n_rows += len(ch)
        c = clean_chunk(ch, dates_utc)
        if c is None:
            continue
        for (prod, date, sym), g in c.groupby(["prod", "date_et", "symbol"]):
            store.setdefault((prod, date), {}).setdefault(sym, []).append(
                g[["ts", "bid_px_00", "ask_px_00", "depth"]])
    fronts = {}
    for key, bysym in store.items():
        day = pd.concat([pd.concat(v, ignore_index=True).assign(symbol=sym)
                         for sym, v in bysym.items()], ignore_index=True)
        fronts[key] = front_series(day)
    log("  files: %d; rows read: %d; (product, date) pairs: %d"
        % (n_files, n_rows, len(fronts)))
    return fronts


def shift(s, k):
    """Shift the index by k minutes."""
    return pd.Series(s.values, index=s.index + pd.Timedelta(minutes=k))


def alignment(fronts, ty, dates):
    """Correlation of one-minute log changes of the ZN mid with TYc1, by shift k."""
    out = {}
    for k in SHIFTS:
        xs, ys = [], []
        for d in dates:
            if ("ZN", d) not in fronts:
                continue
            z = shift(fronts[("ZN", d)][1], k)
            if z.empty:
                continue
            lo, hi = z.index.min(), z.index.max()
            grid = pd.date_range(lo, hi, freq="min")
            dz = np.log(z.reindex(grid)).diff()
            dt = np.log(ty.loc[lo:hi].reindex(grid)).diff()
            m = dz.notna() & dt.notna()
            xs.append(dz[m].values)
            ys.append(dt[m].values)
        x, y = np.concatenate(xs), np.concatenate(ys)
        out[k] = {"corr": float(np.corrcoef(x, y)[0, 1]), "n": int(len(x))}
    return out


def window_set(fronts, prod, centers, k, ffill):
    """Window returns of one product, with shift k and optional forward fill."""
    rets, syms = [], []
    for t in centers:
        d = t.tz_convert(ET).strftime("%Y-%m-%d")
        if (prod, d) not in fronts:
            rets.append(np.nan)
            syms.append("")
            continue
        sym, s, _ = fronts[(prod, d)]
        if s.empty:
            rets.append(np.nan)
            syms.append(sym)
            continue
        s = shift(s, k)
        if ffill and len(s):
            grid = pd.date_range(s.index.min(), s.index.max(), freq="min")
            s = s.reindex(grid).ffill(limit=FFILL_LIMIT)
        rets.append(ret_pct(s, t))
        syms.append(sym)
    return np.array(rets), syms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True, help="Databento batch (zip of .csv.zst files)")
    ap.add_argument("--px-dir", default=str(paths.RAW))
    ap.add_argument("--centres", default=str(paths.PROCESSED / "centres.csv"))
    ap.add_argument("--out", default=str(paths.PROCESSED))
    a = ap.parse_args()
    zip_path = Path(a.zip).expanduser()
    px_dir = Path(a.px_dir).expanduser()
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "zt_log.txt", "w")

    def log(msg):
        print(msg)
        logf.write(msg + "\n")
        logf.flush()

    t_start = time.time()
    diag = {"zip": zip_path.name, "zip_bytes": zip_path.stat().st_size}

    cen = pd.read_csv(a.centres)
    centers = pd.to_datetime(cen["center_utc"], utc=True)
    dates_utc = set(centers.dt.strftime("%Y-%m-%d"))
    dates_et = sorted(set(centers.dt.tz_convert(ET).dt.strftime("%Y-%m-%d")))
    log("centres: %d (events %d), dates: %d" % (len(cen), int(cen["is_event"].sum()), len(dates_et)))

    # 1. Gate: the window function reproduces the ten-year windows of the sample
    ty_path = px_dir / "TYc1_1min.csv"
    tyd = pd.read_csv(ty_path, usecols=["Datetime_UTC", "PX_LAST"])
    ty = pd.Series(tyd["PX_LAST"].values,
                   index=pd.to_datetime(tyd["Datetime_UTC"], utc=True)).sort_index()
    ty_re = np.array([ret_pct(ty, t) for t in centers])
    rb = cen["r_b"].values
    both_nan = np.isnan(ty_re) & np.isnan(rb)
    close = np.abs(ty_re - rb) <= GATE_TOL
    gate_bad = int((~(both_nan | close)).sum())
    diag["gate_ty"] = {"n": len(rb), "mismatch": gate_bad,
                       "max_abs_diff": float(np.nanmax(np.abs(ty_re - rb)))}
    log("ten-year gate: %d mismatches out of %d" % (gate_bad, len(rb)))
    if gate_bad:
        json.dump(diag, open(out / "zt_diagnostics.json", "w"), indent=2)
        sys.exit("Ten-year gate failed: stopped. See zt_diagnostics.json")

    # 2. Databento batch
    log("reading %s" % zip_path.name)
    fronts = load_fronts(zip_path, dates_utc, log)

    # 3. Clock alignment
    al = alignment(fronts, ty, dates_et)
    k_star = max(al, key=lambda k: al[k]["corr"])
    diag["alignment"] = {"per_shift": {str(k): v for k, v in al.items()}, "k_star": int(k_star)}
    log("alignment: " + ", ".join("k=%+d corr=%.4f" % (k, al[k]["corr"]) for k in SHIFTS)
        + " -> k*=%+d" % k_star)

    # 4. Windows
    res = pd.DataFrame({"center_utc": cen["center_utc"], "is_event": cen["is_event"]})
    for prod in ["ZT", "ZN"]:
        r, syms = window_set(fronts, prod, centers, k_star, ffill=False)
        rf, _ = window_set(fronts, prod, centers, k_star, ffill=True)
        res[prod.lower() + "_ret"] = r
        res[prod.lower() + "_ret_ffill"] = rf
        res[prod.lower() + "_contract"] = syms

    # 5. Checks
    zn, rbv = res["zn_ret"].values, rb
    m = np.isfinite(zn) & np.isfinite(rbv)
    rbm, znm = rbv[m], zn[m]
    diag["zn_vs_rb"] = {
        "n": int(m.sum()),
        "corr": float(np.corrcoef(znm, rbm)[0, 1]),
        "slope_ols": float(np.polyfit(rbm, znm, 1)[0]),
        "share_absdiff_lt_0.02pp": float(np.mean(np.abs(znm - rbm) < 0.02)),
        "rb_zero_zn_nonzero": int(np.sum((rbm == 0) & (znm != 0))),
    }
    yr = pd.to_datetime(res["center_utc"], utc=True).dt.year
    cov = {}
    for y in sorted(yr.unique()):
        s = res[yr == y]
        cov[int(y)] = {"n": int(len(s)), "zt": int(s["zt_ret"].notna().sum()),
                       "zt_ffill": int(s["zt_ret_ffill"].notna().sum()),
                       "zn": int(s["zn_ret"].notna().sum())}
    diag["coverage_by_year"] = cov
    ev = res[res["is_event"]]
    diag["coverage_events"] = {"n": int(len(ev)), "zt": int(ev["zt_ret"].notna().sum()),
                                "zt_ffill": int(ev["zt_ret_ffill"].notna().sum()),
                                "zn": int(ev["zn_ret"].notna().sum())}
    diag["diff_strict_ffill_zt_max"] = float(np.nanmax(np.abs(res["zt_ret"] - res["zt_ret_ffill"])))
    zt_days = sorted((d, v[0]) for (p, d), v in fronts.items() if p == "ZT")
    rolls = [(d, s) for i, (d, s) in enumerate(zt_days) if i and s != zt_days[i - 1][1]]
    diag["zt_contract_changes"] = len(rolls)
    diag["zt_contracts"] = sorted(set(s for _, s in zt_days))
    valid = {}
    for prod in ["ZT", "ZN"]:
        n = np.array([v[2] for (p, d), v in fronts.items() if p == prod])
        valid[prod] = {"days": int(len(n)), "min": int(n.min()), "median": float(np.median(n)),
                       "days_below_300": int((n < 300).sum())}
    diag["valid_rows_chosen_contract"] = valid
    diag["seconds"] = round(time.time() - t_start, 1)

    res.to_csv(out / "zt_windows.csv", index=False, float_format="%.17g")
    json.dump(diag, open(out / "zt_diagnostics.json", "w"), indent=2)
    log("written %s and zt_diagnostics.json (%.0f s)" % (out / "zt_windows.csv", diag["seconds"]))


if __name__ == "__main__":
    main()
