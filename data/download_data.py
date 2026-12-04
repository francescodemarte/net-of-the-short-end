"""Prepare the inputs of the repository.

Public inputs: the release dates of the Employment Situation and of the Consumer Price
Index are rebuilt from the lists published by ALFRED (Federal Reserve Bank of St. Louis,
release ids 50 and 10), saved in data/calendar as downloaded on 4 December 2026. ALFRED
also lists dates on which only revisions were published, so one date per month is kept:
the first for the employment report, the last for the CPI.

Licensed inputs: the one-minute prices (Refinitiv Tick History) and the Databento quotes cannot
be redistributed and are not downloaded here. This script reports which files are missing
from data/raw.

Usage: python data/download_data.py
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CALENDAR, RAW = ROOT / "data" / "calendar", ROOT / "data" / "raw"
RAW_FILES = ["ESc1_1min.csv", "TYc1_1min.csv", "FFc1_1min.csv", "FFc2_1min.csv", "FFc3_1min.csv"]
RELEASES = {"nfp": ("alfred_empsit_rid50.txt", "first"), "cpi": ("alfred_cpi_rid10.txt", "last")}


def release_dates(raw_file, keep):
    """
    One release date per month from a raw ALFRED list.

    Args:
        raw_file: text file with the dates of the release, separated by white space
        keep: "first" or "last" date of each month

    Returns:
        DataFrame with one column, date
    """
    d = pd.to_datetime(pd.Series((CALENDAR / raw_file).read_text().split())).sort_values()
    d = d[(d >= "2010-01-01") & (d < "2026-01-01")]
    out = d.groupby(d.dt.to_period("M")).agg(keep)
    return pd.DataFrame({"date": out.dt.strftime("%Y-%m-%d").values})


def build_calendars():
    """
    Write the cleaned release dates and compare them with the files in the repository.

    Returns:
        dict with the number of dates of each release and whether the file was unchanged
    """
    report = {}
    for name, (raw_file, keep) in RELEASES.items():
        new, path = release_dates(raw_file, keep), CALENDAR / f"{name}_release_dates.csv"
        same = path.exists() and pd.read_csv(path)["date"].tolist() == new["date"].tolist()
        new.to_csv(path, index=False)
        report[name] = dict(dates=len(new), unchanged=bool(same))
    return report


def missing_raw():
    """Licensed files that are not in data/raw."""
    return [f for f in RAW_FILES if not (RAW / f).exists()]


if __name__ == "__main__":
    RAW.mkdir(parents=True, exist_ok=True)
    for name, rep in build_calendars().items():
        print(f"{name}: {rep['dates']} release dates, {'unchanged' if rep['unchanged'] else 'rewritten'}")
    miss = missing_raw()
    print("data/raw is complete" if not miss else "missing from data/raw (licensed, see README): " + ", ".join(miss))
