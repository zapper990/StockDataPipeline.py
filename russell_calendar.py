import pandas as pd
import os
from datetime import datetime, date, timedelta


# russell_calendar.py
DEFAULT_RUSSELL_FILE = "Test Russel List.xlsx"

def load_membership_long(file_name: str) -> pd.DataFrame:
    """
    Read the Russell Excel file into long format:
    one row per (ticker, period_header, period_start, period_end).
    Skips future periods. Small file -> pandas is fine.
    """
    path = os.path.join("data", file_name)
    df = pd.read_excel(path)
    df.columns = df.columns.map(str)

    rows = []
    for header in df.columns:
        start, end = header_to_date(header)   # reuse your existing static method
        if start is None:                      # period hasn't started yet
            continue
        tickers = (df[header].dropna().astype(str)
                   .str.strip().str.upper().unique())
        for t in tickers:
            rows.append((t, header, start, end))

    return pd.DataFrame(rows, columns=["ticker", "period", "period_start", "period_end"])

def load_membership_year(file_name: str) -> dict[str, pd.DataFrame]:
    path = os.path.join("data", file_name)
    df = pd.read_excel(path)
    df.columns = df.columns.map(str)

    period_members_d = {}
    for header in df.columns:
        start, end = header_to_date(header)
        if start is None:
            continue
        tickers = (df[header].dropna().astype(str)
                   .str.strip().str.upper().unique())
        period_members_d[header] = pd.DataFrame(
            [(t, header, start, end) for t in tickers],
            columns=["ticker", "period", "period_start", "period_end"])

    return period_members_d

def parse_russell_header(header: str):
    parts = header.split("-")
    y_start = int(parts[0])
    y_end = int(parts[1])
    return y_start, y_end

def header_to_date(item: str):
    start, end = item.split("-")
    start = start + "-07-01"
    end = end + "-06-30"
    start_date = datetime.strptime(start, "%Y-%m-%d").date()
    end_date = datetime.strptime(end, "%Y-%m-%d").date()
    today = date.today()
    if start_date >= today: return None, None
    if end_date >= today: end_date = today - timedelta(days=1)
    return start_date.isoformat(), end_date.isoformat()