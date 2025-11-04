#!/usr/bin/env python3
"""
Standalone BTC cache builder for QuantSim.
Fetches 5 years of 1d and 1h bars from Binance via CCXT and saves to outputs/data/.
Does NOT require modifying core/data.py or main.py.
"""

import os
import time
from datetime import datetime
from typing import Optional
import pandas as pd

# Try to import CCXT
try:
    import ccxt
except ImportError:
    raise SystemExit("Please install ccxt first: pip install ccxt pyarrow")

# ---------------- CONFIG -----------------
SYMBOL = "BTC/USDT"
EXCHANGE_NAME = "binance"
START_DATE = "2020-11-01"
END_DATE   = "2025-11-01"
TIMEFRAMES = ["1d", "1h"]
CACHE_DIR = os.path.join("outputs", "data")
WRITE_CSV = True
PER_CALL_LIMIT = 1000
# -----------------------------------------

def ts_utc(x) -> pd.Timestamp:
    ts = pd.Timestamp(x)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")

TF_MS = {
    "1m": 60_000, "5m": 5*60_000, "15m": 15*60_000,
    "1h": 60*60_000, "4h": 4*60*60_000, "1d": 24*60*60_000,
}

def fetch_ccxt_paginated(exchange, symbol: str, timeframe: str,
                         start: str, end: str, limit: int = 1000) -> pd.DataFrame:
    """Fetch full OHLCV history by paginating through CCXT."""
    since_ms = int(ts_utc(start).timestamp() * 1000)
    end_ms   = int(ts_utc(end).timestamp() * 1000)
    tf_ms    = TF_MS[timeframe]
    all_rows = []
    delay = getattr(exchange, "rateLimit", 250) / 1000.0
    loops = 0

    while True:
        loops += 1
        rows = exchange.fetch_ohlcv(symbol, timeframe=timeframe, since=since_ms, limit=limit)
        if not rows:
            break
        all_rows.extend(rows)

        last_ts = rows[-1][0]
        next_since = last_ts + tf_ms
        if next_since >= end_ms or len(rows) < limit:
            break
        since_ms = next_since
        time.sleep(delay)
        if loops > 1_000_000:
            raise RuntimeError("Pagination runaway")

    if not all_rows:
        raise ValueError(f"No data returned for {symbol} {timeframe}")

    df = pd.DataFrame(all_rows, columns=["ts","open","high","low","close","volume"])
    df["time"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
    df = df.set_index("time")[["open","high","low","close","volume"]]
    df = df[~df.index.duplicated(keep="first")].sort_index()
    return df

def save_cache(df: pd.DataFrame, symbol_key: str, timeframe: str, out_dir: str, write_csv=True):
    os.makedirs(out_dir, exist_ok=True)
    p_path = os.path.join(out_dir, f"{symbol_key}_{timeframe}.parquet")
    c_path = os.path.join(out_dir, f"{symbol_key}_{timeframe}.csv")
    df.to_parquet(p_path)
    if write_csv:
        df.to_csv(c_path)
    print(f"✅ Saved {timeframe} cache to {p_path} ({len(df):,} bars)")

def main():
    ex_class = getattr(ccxt, EXCHANGE_NAME)
    ex = ex_class()
    ex.load_markets()

    for tf in TIMEFRAMES:
        print(f"\n=== Fetching {SYMBOL} {tf} from {START_DATE} → {END_DATE} ===")
        try:
            df = fetch_ccxt_paginated(ex, SYMBOL, tf, START_DATE, END_DATE, limit=PER_CALL_LIMIT)
            save_cache(df, "BTCUSDT", tf, CACHE_DIR, write_csv=WRITE_CSV)
            print(f"{tf}: {df.index.min()} → {df.index.max()} | {len(df):,} bars")
        except Exception as e:
            print(f"❌ Error fetching {tf}: {e}")

    print("\nAll done! Cached files are in", CACHE_DIR)

if __name__ == "__main__":
    main()
