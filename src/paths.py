"""Repository-relative paths. No absolute path lives in src/."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"                # licensed intraday prices, not in the repository
PROCESSED = ROOT / "data" / "processed"    # event and control windows built from RAW, not in the repository
CALENDAR = ROOT / "data" / "calendar"      # public calendars
RESULTS = ROOT / "results"
